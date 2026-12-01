"""CPU-only tests for run_benchmark_matrix.py. Run: python -m unittest test_matrix_refinements -v."""
import csv
import io
import json
import os
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import pipeline_common as pipeline
import retrieval_common as retrieval
import run_benchmark_matrix as matrix


def write_benchmark(path: Path, domain: str) -> None:
    metadata = {"domain": domain, "complete": True, "evidence_schema": pipeline.EVIDENCE_SCHEMAS[domain]}
    pipeline.write_envelope(path, "benchmark", metadata, retrieval.synthetic_examples(domain))


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.inputs = []
        for domain in ("broker", "edgar"):
            path = self.root / f"{domain}.json"
            write_benchmark(path, domain)
            self.inputs.append(str(path))

    def run_main(self, *flags):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = matrix.main(list(flags))
        return code, out.getvalue(), err.getvalue()

    def base(self, sweep, *extra):
        return ["--models", "org/model-a", "--inputs", *self.inputs, "--sweep-dir", str(sweep), *extra]

    def test_dry_run_plan_shape_and_unique_dirs(self):
        sweep = self.root / "dry"
        code, out, _ = self.run_main(*self.base(sweep, "--dry-run", "--temperatures", "0", "0.6", "--repeats", "3"))
        self.assertEqual(code, 0)
        manifest = json.loads((sweep / "manifest.json").read_text())
        cells = manifest["cells"]
        # T=0: 1 replicate; T=0.6: 3 replicates; x 2 domains x 4 methods
        self.assertEqual(len(cells), (1 + 3) * 2 * 4)
        self.assertEqual(len({cell["run_dir"] for cell in cells}), len(cells))
        greedy = [cell for cell in cells if cell["temperature"] == 0]
        self.assertTrue(all(cell["replicate"] == 0 for cell in greedy))
        self.assertEqual(sorted({cell["decoder_seed"] for cell in cells if cell["temperature"] == 0.6}), [42, 43, 44])
        for cell in cells:
            self.assertEqual(cell["command"][0], sys.executable)
            self.assertTrue(Path(cell["command"][1]).is_absolute())
            self.assertIn("--model", cell["command"])
        self.assertFalse(any((Path(cell["run_dir"]) / "journal.jsonl").exists() for cell in cells))
        self.assertIn("cells; manifest", out)

    def test_rag_flags_only_reach_rag(self):
        sweep = self.root / "route"
        code, _, _ = self.run_main(*self.base(sweep, "--dry-run", "--temperatures", "0", "--top-k=5"))
        self.assertEqual(code, 0)
        for cell in json.loads((sweep / "manifest.json").read_text())["cells"]:
            self.assertEqual("--top-k=5" in cell["command"], cell["method"] == "rag")
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(self.root / "bad", "--dry-run", "--methods", "llm", "--top-k=5"))
        with self.assertRaises(SystemExit):
            self.run_main(*self.base(self.root / "bad2", "--dry-run", "--resume"))

    def test_model_resolution(self):
        registry = {"small": "Org/Small", "big": "Org/Big"}
        self.assertEqual(matrix.resolve_models(["all"], registry), [("small", "Org/Small"), ("big", "Org/Big")])
        self.assertEqual(matrix.resolve_models(["Org/Big", "big"], registry), [("big", "Org/Big")])
        self.assertEqual(matrix.resolve_models(["x/y"], registry), [("x_y", "x/y")])
        with self.assertRaises(SystemExit):
            matrix.resolve_models(["all"], {})

    def test_changed_plan_is_refused(self):
        sweep = self.root / "plan"
        self.assertEqual(self.run_main(*self.base(sweep, "--dry-run", "--temperatures", "0"))[0], 0)
        self.assertEqual(self.run_main(*self.base(sweep, "--dry-run", "--temperatures", "0", "1"))[0], 1)

    def test_sampled_sweep_without_split_seed_support_refuses_to_run(self):
        sweep = self.root / "sampled"
        with mock.patch.object(matrix, "runner_flags", return_value={"--top-k"}):
            code, _, err = self.run_main(*self.base(sweep, "--backend", "fake", "--methods", "llm", "--temperatures",
                                                    "1", "--repeats", "2", "--per-level", "1"))
        self.assertEqual(code, 1)
        self.assertIn("split-seed", err)

    def test_fake_end_to_end_resume_and_summary(self):
        sweep = self.root / "fake"
        flags = self.base(sweep, "--backend", "fake", "--methods", "llm", "mcp", "--temperatures", "0", "0.8",
                          "--repeats", "2", "--split", "test", "--batch-size", "4", "--bootstrap-samples", "200",
                          "--input-cost-per-million", "1.0")
        code, _, _ = self.run_main(*flags)
        self.assertEqual(code, 0)
        manifest = json.loads((sweep / "manifest.json").read_text())
        self.assertEqual(len(manifest["cells"]), 3 * 2 * 2)
        for cell in manifest["cells"]:
            self.assertEqual(matrix.cell_state(Path(cell["run_dir"])), "complete")
        summary = json.loads((sweep / "sweep_summary.json").read_text())
        table = summary["table"]
        self.assertEqual(len(table), 2 * 2 * 2 * 2)  # temps x domains x methods x 2 conditions
        for row in table:
            self.assertEqual(row["replicates"], 1 if row["greedy"] else 2)
            self.assertEqual(row["clusters"], 9)  # 10 bases, one has only an input_error
            for metric in matrix.METRICS:
                self.assertLessEqual(row[f"{metric}_ci_low"], row[metric] + 1e-12)
                self.assertGreaterEqual(row[f"{metric}_ci_high"], row[metric] - 1e-12)
            self.assertIsNotNone(row["estimated_cost"])
        with (sweep / "sweep_summary.csv").open() as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), len(table))
        # Second invocation skips every complete cell and launches nothing.
        with mock.patch.object(matrix.subprocess, "run", wraps=matrix.subprocess.run) as spy:
            self.assertEqual(self.run_main(*flags)[0], 0)
            launched = [call for call in spy.call_args_list if "--help" not in call.args[0]]
            self.assertEqual(launched, [])

    def test_cluster_bootstrap_is_cluster_level(self):
        rows = lambda value, n: [{metric: value for metric in matrix.METRICS} for _ in range(n)]
        # Many repeated rows in one cluster must not shrink the interval below cluster variability.
        intervals = matrix.cluster_bootstrap([rows(1.0, 50), rows(0.0, 50)], 500, 0)
        low, high = intervals["accuracy"]
        self.assertLess(low, 0.2)
        self.assertGreater(high, 0.8)
        self.assertEqual(matrix.cluster_bootstrap([rows(1.0, 3)], 10, 0)["f1"], (None, None))

    def test_relative_sweep_dir_resolved_before_plan(self):
        previous = Path.cwd()
        os.chdir(self.root)
        try:
            code, _, _ = self.run_main("--models", "org/model-a", "--inputs", *self.inputs, "--sweep-dir", "rel",
                                       "--dry-run", "--temperatures", "0", "--methods", "llm")
        finally:
            os.chdir(previous)
        self.assertEqual(code, 0)
        manifest = json.loads((self.root / "rel" / "manifest.json").read_text())
        self.assertTrue(Path(manifest["sweep_dir"]).is_absolute())
        for cell in manifest["cells"]:
            self.assertTrue(Path(cell["run_dir"]).is_absolute())
            run_dir = cell["command"][cell["command"].index("--run-dir") + 1]
            self.assertTrue(Path(run_dir).is_absolute())
            self.assertTrue(Path(run_dir).is_relative_to((self.root / "rel").resolve()))

    def test_summarize_only_needs_only_sweep_dir_and_timing_fields(self):
        sweep = self.root / "sum"
        flags = self.base(sweep, "--backend", "fake", "--methods", "llm", "--temperatures", "0", "--split", "test",
                          "--batch-size", "4", "--bootstrap-samples", "50", "--compute-cost-per-hour", "3600")
        self.assertEqual(self.run_main(*flags)[0], 0)
        manifest = json.loads((sweep / "manifest.json").read_text())
        broker = next(Path(c["run_dir"]) for c in manifest["cells"] if c["domain"] == "broker")
        edgar = next(Path(c["run_dir"]) for c in manifest["cells"] if c["domain"] == "edgar")
        # Simulate an older run without whole-session timing.
        metadata = json.loads((broker / "run_metadata.json").read_text())
        metadata.pop("session_wall_seconds", None)
        (broker / "run_metadata.json").write_text(json.dumps(metadata))
        # broker: RAG timing file + no session wall -> generation_only, embedding added once
        generation = matrix.run_timing(broker)["generation"]
        (broker / "rag_timing.json").write_text(json.dumps({"sessions": [{"models": {"m": {
            "load_seconds": 2.0, "document_encode_seconds": 3.0, "query_encode_seconds": 1.0,
            "audit_write_seconds": 5.0}}}]}))
        # edgar: session wall in metadata -> preferred, nothing added
        metadata = json.loads((edgar / "run_metadata.json").read_text())
        metadata["session_wall_seconds"] = 100.0
        (edgar / "run_metadata.json").write_text(json.dumps(metadata))
        sweep_rel = sweep.relative_to(self.root)
        previous = Path.cwd()
        os.chdir(self.root)
        try:
            code, out, _ = self.run_main("--summarize-only", "--sweep-dir", str(sweep_rel), "--bootstrap-samples", "50")
        finally:
            os.chdir(previous)
        self.assertEqual(code, 0, out)
        table = json.loads((sweep / "sweep_summary.json").read_text())["table"]
        conditions = len({row["condition"] for row in table if row["domain"] == "broker"})
        for row in table:
            self.assertEqual(row["status"], "complete")
            self.assertIn("latency_mean_seconds", row)
            self.assertIn("latency_p95_seconds", row)
            if row["domain"] == "broker":
                self.assertEqual(row["timing_source"], "generation_only")
                self.assertIsNone(row["session_wall_seconds"])
                self.assertAlmostEqual(row["rag_embedding_audit_write_seconds"], 5.0 / conditions)
                self.assertAlmostEqual(row["compute_seconds"], (generation + 6.0) / conditions)
            else:
                self.assertEqual(row["timing_source"], "session_wall")
                self.assertIsNone(row["rag_embedding_load_seconds"])
                self.assertAlmostEqual(row["compute_seconds"], 100.0 / conditions)
                self.assertAlmostEqual(row["estimated_cost"], 100.0 / conditions)  # 3600 $/h, no token prices

    def test_partial_runs_excluded_unless_requested(self):
        sweep = self.root / "partial"
        flags = self.base(sweep, "--backend", "fake", "--methods", "llm", "--temperatures", "0", "--split", "test",
                          "--batch-size", "4", "--bootstrap-samples", "50")
        self.assertEqual(self.run_main(*flags)[0], 0)
        manifest = json.loads((sweep / "manifest.json").read_text())
        run_dir = Path(next(c["run_dir"] for c in manifest["cells"] if c["domain"] == "broker"))
        metadata = json.loads((run_dir / "run_metadata.json").read_text())
        metadata["status"] = "interrupted"
        (run_dir / "run_metadata.json").write_text(json.dumps(metadata))
        self.assertEqual(self.run_main("--summarize-only", "--sweep-dir", str(sweep))[0], 0)
        table = json.loads((sweep / "sweep_summary.json").read_text())["table"]
        self.assertFalse(any(row["domain"] == "broker" for row in table))
        self.assertTrue(all(row["status"] == "complete" for row in table))
        self.assertEqual(self.run_main("--summarize-only", "--sweep-dir", str(sweep), "--include-partial")[0], 0)
        summary = json.loads((sweep / "sweep_summary.json").read_text())
        broker = [row for row in summary["table"] if row["domain"] == "broker"]
        self.assertTrue(broker and all(row["status"] == "partial" and row["incomplete_runs"] == 1 for row in broker))
        self.assertTrue(summary["include_partial"])
        self.assertEqual(self.run_main("--summarize-only", "--sweep-dir", str(self.root / "missing"))[0], 1)

    def test_usage_example_alias_is_registered(self):
        self.assertIn("Qwen3.5 (4B)", matrix.official_models())
        self.assertIn('"Qwen3.5 (4B)"', matrix.__doc__)
        self.assertNotIn("qwen3.5-4b", matrix.__doc__)


if __name__ == "__main__":
    unittest.main()

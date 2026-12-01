"""CPU-only tests for the RAG refinements. Run: python -m unittest test_rag_refinements -v."""
import argparse
import copy
import csv
import json
import logging
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import pipeline_common as pipeline
import retrieval_common as retrieval
import run_rag_benchmark as rag

LOGGER = logging.getLogger("test_rag")


def parse(*flags):
    parser = argparse.ArgumentParser()
    retrieval.add_benchmark_arguments(parser)
    rag.add_arguments(parser)
    args = parser.parse_args(list(flags))
    rag.validate_rag_args(parser, args)
    return args


def edgar_example(gold_count: int, size: int = 8, variant: int = 0) -> dict:
    example = copy.deepcopy(retrieval.synthetic_examples("edgar")[0])
    rows = []
    for index in range(size):
        row = dict(example["evidence_list"][0])
        row.update(val=1000 + index + 100 * variant, accn=f"0000000001-21-{index:06d}", filed=f"2021-0{1 + index % 9}-1{variant}")
        row["evidence_id"] = "e_" + pipeline.stable_hash({k: v for k, v in row.items() if k != "evidence_id"})[:12]
        rows.append(row)
    gold = sorted(row["evidence_id"] for row in rows[:gold_count])
    example.update(example_id=f"x{gold_count}_{size}_{variant}", base_id=f"x{gold_count}_{variant}", context_size=size,
                   gold_count=gold_count, gold_fraction=gold_count / size, evidence_list=rows, golden_evidence_ids=gold,
                   distractor_ids=sorted(row["evidence_id"] for row in rows[gold_count:]),
                   question=f"Revenues filed 2021? Return only a JSON list of evidence_id values. v{variant}")
    return example


def make_context(examples, conditions, run_dir: Path, **overrides):
    args = parse("--backend", "fake", "--conditions", *conditions)
    run_dir.mkdir(parents=True, exist_ok=True)
    args.__dict__.update(dict(run_dir=run_dir, resume=False, input=run_dir / "in.json"), **overrides)
    method = rag.make_method(tuple(conditions))
    benchmark = SimpleNamespace(examples=examples, schema=pipeline.EVIDENCE_SCHEMAS["edgar"], domain="edgar")
    context = retrieval.RunContext(args=args, method=method, benchmark=benchmark,
                                   journal=SimpleNamespace(results={}), logger=LOGGER)
    rag.setup(context)
    return context


def read_audit(run_dir: Path):
    with (run_dir / "dense_audit.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class RagRefinementTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_defaults_and_cli_compatibility(self):
        args = parse()
        self.assertEqual(args.conditions, ["bm25", "tfidf", "minilm", "bge_m3"])
        self.assertIsNone(args.top_k)
        self.assertEqual(rag.DENSE_MODELS["minilm"], "sentence-transformers/all-MiniLM-L6-v2")
        self.assertEqual(rag.DENSE_MODELS["bge_m3"], "BAAI/bge-m3")
        self.assertEqual(parse("--conditions", "bm25", "dense", "--embedding-model", "x/y").embedding_model, "x/y")
        self.assertEqual(parse("--conditions", "tfidf", "hybrid").conditions, ["tfidf", "hybrid"])
        with self.assertRaises(SystemExit):
            parse("--conditions", "bm25", "bm25")

    def test_dynamic_k_from_gold_count(self):
        for gold_count in (2, 4):
            example = edgar_example(gold_count)
            context = make_context([example], ["bm25", "minilm"], self.root / str(gold_count))
            rag.prepare_dense(context)
            for condition in ("bm25", "minilm"):
                payload, info, diagnostics = rag.retrieve(context, example, condition)
                self.assertEqual(info["k_rule"], "gold_count")
                self.assertEqual(info["top_k"], gold_count)
                self.assertEqual(len(payload["evidence_list"]), gold_count)
                self.assertEqual(info["retrieved_ids"], [entry["evidence_id"] for entry in info["ranking"][:gold_count]])
        bad = edgar_example(2)
        bad["gold_count"] = 3
        with self.assertRaises(pipeline.PipelineError):
            rag.validate_gold_count(bad)

    def test_appendix_clipping_and_denominators(self):
        example = edgar_example(4, size=8)
        context = make_context([example], ["bm25"], self.root)
        payload, info, diagnostics = rag.retrieve(context, example, "bm25")
        self.assertEqual(len(payload["evidence_list"]), 4)  # reader unchanged by the appendix
        k3, k5 = diagnostics["appendix"]["k+3"], diagnostics["appendix"]["k+5"]
        self.assertEqual((k3["cutoff_requested"], k3["cutoff_effective"], k3["clipped"]), (7, 7, False))
        self.assertEqual((k5["cutoff_requested"], k5["cutoff_effective"], k5["clipped"]), (9, 8, True))
        self.assertEqual(k5["hits"], 4)
        self.assertAlmostEqual(k5["precision"], 4 / 8)
        self.assertAlmostEqual(k5["recall"], 1.0)
        ranked = [entry["evidence_id"] for entry in info["ranking"]]
        gold = set(example["golden_evidence_ids"])
        self.assertEqual(k3["hits"], len(gold & set(ranked[:7])))
        self.assertAlmostEqual(k3["precision"], k3["hits"] / 7)
        self.assertAlmostEqual(k3["recall"], k3["hits"] / 4)
        self.assertEqual(rag.at_cutoff([], set(), 3)["precision"], None)
        summary = rag.retrieval_summary([{"condition": "bm25", "context_size": 8, "difficulty": 1,
                                          "metrics": {"exact_match": True},
                                          "artifacts": {"retrieval": info, "retrieval_diagnostics": diagnostics}}], ["bm25"])
        self.assertEqual({row["cutoff"] for row in summary["appendix"]}, {"k+3", "k+5"})
        self.assertNotIn("k+3", summary["table"][0])

    def test_full_ranking_and_score_kinds(self):
        example = edgar_example(2)
        context = make_context([example], ["bm25", "tfidf", "minilm", "bge_m3", "hybrid"], self.root)
        rag.prepare_dense(context)
        ids = {row["evidence_id"] for row in example["evidence_list"]}
        for condition in ("bm25", "tfidf", "minilm", "bge_m3", "hybrid"):
            _, info, _ = rag.retrieve(context, example, condition)
            ranking = info["ranking"]
            self.assertEqual({entry["evidence_id"] for entry in ranking}, ids)
            self.assertEqual([entry["rank"] for entry in ranking], list(range(1, len(ids) + 1)))
            natives = [entry["native_score"] for entry in ranking]
            if condition != "hybrid":
                self.assertEqual(natives, sorted(natives, reverse=True))
            if condition == "bm25":
                self.assertFalse(info["cosine_available"])
                self.assertTrue(all(entry["cosine"] is None for entry in ranking))
            else:
                self.assertTrue(all(-1.0001 <= entry["cosine"] <= 1.0001 for entry in ranking))
            if condition in ("tfidf", "minilm", "bge_m3"):
                self.assertTrue(all(entry["cosine"] == entry["native_score"] for entry in ranking))
            if condition in ("minilm", "bge_m3"):
                self.assertTrue(info["embedding_id"].startswith("FAKE-"))
                self.assertTrue(info["embedding_is_fake"])
            text = rag.llm_output_text(info, pipeline.retriever_payload(example, context.schema), context.schema)
            self.assertEqual(len(text.splitlines()), len(ids) + 1)
        minilm = rag.retrieve(context, example, "minilm")[1]["ranking"]
        bge = rag.retrieve(context, example, "bge_m3")[1]["ranking"]
        self.assertNotEqual([e["cosine"] for e in minilm], [e["cosine"] for e in bge])  # distinct (fake) models

    def test_no_gold_label_leakage(self):
        example = edgar_example(2)
        swapped = copy.deepcopy(example)
        others = [row["evidence_id"] for row in example["evidence_list"][-2:]]
        swapped.update(golden_evidence_ids=sorted(others),
                       distractor_ids=sorted(set(row["evidence_id"] for row in example["evidence_list"]) - set(others)))
        for condition in ("bm25", "tfidf", "minilm", "bge_m3", "hybrid"):
            results = []
            for index, current in enumerate((example, swapped)):
                context = make_context([current], [condition], self.root / f"{condition}{index}")
                rag.prepare_dense(context)
                payload, info, _ = rag.retrieve(context, current, condition)
                messages = rag.reader_messages(payload, info["context_size"], context.schema)
                results.append((info["ranking"], messages))
            self.assertEqual(results[0], results[1], condition)
            self.assertNotIn("golden", json.dumps(results[0][1]))

    def test_audit_complete_for_both_models_without_duplicates(self):
        examples = [edgar_example(2, size=5, variant=0), edgar_example(4, size=7, variant=1)]
        conditions = ["bm25", "minilm", "bge_m3", "dense"]  # dense aliases BAAI/bge-m3: no extra audit rows
        context = make_context(examples, conditions, self.root)
        rag.prepare_dense(context)
        rows = read_audit(self.root)
        self.assertEqual(len(rows), 2 * (5 + 7))
        keys = [(row["example_id"], row["embedding_id"], row["evidence_id"]) for row in rows]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual({row["embedding_model"] for row in rows}, set(rag.DENSE_MODELS.values()))
        self.assertTrue(all(row["embedding_is_fake"] == "True" and row["embedding_id"].startswith("FAKE-") for row in rows))
        for example in examples:
            gold = set(example["golden_evidence_ids"])
            for model in rag.DENSE_MODELS.values():
                subset = [row for row in rows if row["example_id"] == example["example_id"] and row["embedding_model"] == model]
                self.assertEqual({row["evidence_id"] for row in subset}, {r["evidence_id"] for r in example["evidence_list"]})
                self.assertEqual({row["evidence_id"] for row in subset if row["is_gold"] == "True"}, gold)
                self.assertEqual(sorted(int(row["dense_rank"]) for row in subset), list(range(1, len(subset) + 1)))
                self.assertEqual(sorted(int(row["gold_rank"]) for row in subset if row["gold_rank"]), list(range(1, len(gold) + 1)))
                self.assertTrue(all(row["question"] == example["question"] and row["evidence_text"] for row in subset))
                ranking = rag.retrieve(context, example, "minilm" if "MiniLM" in model else "bge_m3")[1]["ranking"]
                cosines = {row["evidence_id"]: float(row["cosine"]) for row in subset}
                for entry in ranking:
                    self.assertAlmostEqual(entry["cosine"], cosines[entry["evidence_id"]], places=5)
        timing = json.loads((self.root / "rag_timing.json").read_text())["sessions"][-1]["models"]
        self.assertEqual(len(timing), 2)
        self.assertTrue(all("audit_write_seconds" in entry and "load_seconds" in entry for entry in timing.values()))

        # Resume: complete keys kept, a torn example is dropped and rewritten once.
        kept = [row for row in rows if not (row["example_id"] == examples[1]["example_id"]
                                            and "MiniLM" in row["embedding_model"])]
        torn = [row for row in rows if row["example_id"] == examples[1]["example_id"] and "MiniLM" in row["embedding_model"]][:3]
        with (self.root / "dense_audit.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rag.AUDIT_COLUMNS)
            writer.writeheader()
            writer.writerows(kept + torn)
        resumed = make_context(examples, conditions, self.root, resume=True)
        resumed.journal.results.update({retrieval.result_key(e, c): {} for e in examples for c in conditions})
        rag.prepare_dense(resumed)
        again = read_audit(self.root)
        self.assertEqual(len(again), len(rows))
        keys = [(row["example_id"], row["embedding_id"], row["evidence_id"]) for row in again]
        self.assertEqual(len(keys), len(set(keys)))
        entries = json.loads((self.root / "rag_timing.json").read_text())["sessions"][-1]["models"]
        self.assertEqual(sorted(entry["examples"] for entry in entries.values()), [0, 1])  # only the torn one redone

    def test_minilm_max_length_capped_without_download(self):
        self.assertEqual(rag.effective_max_length(1024, 256, 512), 256)
        self.assertEqual(rag.effective_max_length(128, 256, 512), 128)
        self.assertEqual(rag.effective_max_length(None, 256, int(1e30)), 256)  # unbounded tokenizer ignored
        self.assertEqual(rag.effective_max_length(1024, 8192, int(1e30)), 1024)

        class FakeST:
            def __init__(self, name, **kwargs):
                self.max_seq_length = 512  # e.g. a config claiming more than MiniLM's native 256
                self.tokenizer = SimpleNamespace(model_max_length=512)
                self.name = name

            def get_sentence_embedding_dimension(self):
                return 384

        st_module = ModuleType("sentence_transformers")
        st_module.SentenceTransformer = FakeST
        torch_module = ModuleType("torch")
        torch_module.cuda = SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
        with mock.patch.dict(sys.modules, {"sentence_transformers": st_module, "torch": torch_module}):
            args = SimpleNamespace(embedding_device="cpu", embedding_max_length=1024, embedding_batch_size=4)
            embedder = rag.SentenceTransformerEmbedder(args, rag.DENSE_MODELS["minilm"], None)
            self.assertEqual(embedder.model.max_seq_length, 256)
            self.assertEqual(embedder.length_info["max_length_requested"], 1024)
            self.assertEqual(embedder.length_info["max_length_effective"], 256)
            args.embedding_max_length = None
            self.assertEqual(rag.SentenceTransformerEmbedder(args, rag.DENSE_MODELS["minilm"], None).model.max_seq_length, 256)
        with self.assertRaises(SystemExit):
            parse("--embedding-max-length", "0")
        example = edgar_example(2)
        context = make_context([example], ["minilm"], self.root, embedding_max_length=1024)
        self.assertEqual(context.fingerprint_extra["rag"]["embeddings"][context.state["condition_spec"]["minilm"]]
                         ["max_length_effective"], 256)
        rag.prepare_dense(context)
        info = rag.retrieve(context, example, "minilm")[1]
        self.assertEqual((info["max_length_requested"], info["max_length_effective"]), (1024, 256))
        self.assertTrue(all(row["max_length_effective"] in ("256", "1024") for row in read_audit(self.root)))
        minilm_rows = [row for row in read_audit(self.root) if "MiniLM" in row["embedding_model"]]
        self.assertTrue(all(row["max_length_effective"] == "256" for row in minilm_rows))
        timing = json.loads((self.root / "rag_timing.json").read_text())["sessions"][-1]["models"]
        self.assertTrue(any(entry.get("max_length_effective") == 256 for entry in timing.values()))

    def test_torn_and_invalid_audit_rows_recovered(self):
        examples = [edgar_example(2, size=5, variant=0), edgar_example(3, size=6, variant=1)]
        context = make_context(examples, ["minilm"], self.root)
        rag.prepare_dense(context)
        path = self.root / "dense_audit.csv"
        rows = read_audit(self.root)
        first, second = examples[0]["example_id"], examples[1]["example_id"]
        # Corrupt: example 0 / bge has a bad cosine; example 0 / MiniLM has a wrong evidence ID (count still right);
        # example 1 / bge torn mid-line at the end of the file.
        bad = [dict(row) for row in rows]
        for row in bad:
            if row["example_id"] == first and "bge" in row["embedding_model"] and row["candidate_position"] == "1":
                row["cosine"] = "nan?"
            if row["example_id"] == first and "MiniLM" in row["embedding_model"] and row["candidate_position"] == "0":
                row["evidence_id"] = "e_wrong"
        tail = [row for row in bad if row["example_id"] == second and "bge" in row["embedding_model"]]
        body = [row for row in bad if row not in tail]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rag.AUDIT_COLUMNS)
            writer.writeheader()
            writer.writerows(body + tail)
        text = path.read_text(encoding="utf-8")
        path.write_text(text[:len(text) - 25], encoding="utf-8")  # torn final record, no trailing newline
        expected = {e["example_id"]: [r["evidence_id"] for r in e["evidence_list"]] for e in examples}
        writer = rag.AuditWriter(path, resume=True, expected=expected)
        writer.close()
        self.assertEqual({key[0] for key in writer.done}, {second})
        self.assertEqual(len(writer.done), 1)
        self.assertTrue(path.read_text(encoding="utf-8").endswith("\n"))
        resumed = make_context(examples, ["minilm"], self.root, resume=True)
        resumed.journal.results.update({retrieval.result_key(e, "minilm"): {} for e in examples})
        rag.prepare_dense(resumed)
        again = read_audit(self.root)
        self.assertEqual(len(again), 2 * (5 + 6))
        keys = [(row["example_id"], row["embedding_id"], row["evidence_id"]) for row in again]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(rag.AuditWriter._row_valid(row) for row in again))
        self.assertEqual(sorted((r["example_id"], r["embedding_id"], r["evidence_id"]) for r in again),
                         sorted((r["example_id"], r["embedding_id"], r["evidence_id"]) for r in rows))

    def test_four_rankers_cross_model_cosines(self):
        example = edgar_example(2)
        context = make_context([example], list(rag.DEFAULT_CONDITIONS), self.root)
        rag.prepare_dense(context)
        embedding_ids = {spec["embedding_id"] for spec in context.state["specs"].values()}
        self.assertEqual(len(embedding_ids), 2)
        dense = {c: {e["evidence_id"]: e["cosine"] for e in rag.retrieve(context, example, c)[1]["ranking"]}
                 for c in ("minilm", "bge_m3")}
        for condition in rag.DEFAULT_CONDITIONS:
            _, info, _ = rag.retrieve(context, example, condition)
            self.assertEqual(set(info["model_cosine_ids"]), embedding_ids)
            for entry in info["ranking"]:
                self.assertEqual(set(entry["model_cosines"]), embedding_ids)
                for name, value in entry["model_cosines"].items():
                    model = "minilm" if "MiniLM" in name else "bge_m3"
                    self.assertEqual(value, dense[model][entry["evidence_id"]])
            if condition == "bm25":
                self.assertTrue(all(entry["cosine"] is None for entry in info["ranking"]))  # no fictitious cosine
                natives = [e["native_score"] for e in info["ranking"]]
                self.assertEqual(natives, sorted(natives, reverse=True))
            text = rag.llm_output_text(info, pipeline.retriever_payload(example, context.schema), context.schema)
            body = text.splitlines()[1:]
            self.assertEqual(len(body), len(example["evidence_list"]))
            self.assertTrue(all(line.count("cosine[") == 2 for line in body))
            if condition == "bm25":
                self.assertTrue(all(" cosine=n/a " in line for line in body))

    def test_summary_and_appendix_csv_export(self):
        examples = [edgar_example(2, variant=0), edgar_example(4, variant=1)]
        path = self.root / "edgar.json"
        pipeline.write_envelope(path, "benchmark", {"domain": "edgar", "complete": True,
                                                    "evidence_schema": pipeline.EVIDENCE_SCHEMAS["edgar"]}, examples)
        conditions = list(rag.DEFAULT_CONDITIONS)
        args = parse("--backend", "fake", "--conditions", *conditions, "--split", "test")
        args.__dict__.update(input=path, run_dir=self.root / "run", self_test=False, smoke_test=False, resume=False,
                             per_level=None, batch_size=1)
        self.assertEqual(rag.run_benchmark(rag.make_method(tuple(conditions)), args, LOGGER), 0)
        rag.write_retrieval_summary(args.run_dir, conditions, LOGGER)
        summary = json.loads((args.run_dir / "retrieval_summary.json").read_text())
        for name, columns, key in (("retrieval_summary.csv", rag.SUMMARY_COLUMNS, "table"),
                                   ("retrieval_appendix.csv", rag.APPENDIX_COLUMNS, "appendix")):
            with (args.run_dir / name).open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(reader.fieldnames, columns)
                rows = list(reader)
            self.assertEqual(len(rows), len(summary[key]))
            for row, source in zip(rows, summary[key]):
                for column in columns:
                    self.assertEqual(row[column], "" if source[column] is None else str(source[column]))
            overall = [row for row in rows if row["group_by"] == "overall"]
            self.assertEqual({row["condition"] for row in overall}, set(conditions))
            self.assertTrue(all(row["model"] and row["temperature"] != "" and row["seed"] != "" and
                                row["k_rule"] == "gold_count" for row in overall))
        appendix = [row for row in summary["appendix"] if row["group_by"] == "overall"]
        self.assertEqual({(row["condition"], row["cutoff"]) for row in appendix},
                         {(c, f"k+{o}") for c in conditions for o in (3, 5)})
        self.assertTrue(all("k+3" not in row and "precision" not in row for row in summary["table"]))

    def test_end_to_end_fake_run_and_resume(self):
        examples = [edgar_example(2, variant=0), edgar_example(4, variant=1)]
        path = self.root / "edgar.json"
        pipeline.write_envelope(path, "benchmark", {"domain": "edgar", "complete": True,
                                                    "evidence_schema": pipeline.EVIDENCE_SCHEMAS["edgar"]}, examples)
        args = parse("--backend", "fake", "--conditions", "minilm", "bge_m3", "--split", "test")
        args.__dict__.update(input=path, run_dir=self.root / "run", self_test=False, smoke_test=False, resume=False,
                             per_level=None, batch_size=1)
        method = rag.make_method(("minilm", "bge_m3"))
        self.assertEqual(rag.run_benchmark(method, args, LOGGER), 0)
        _, results = pipeline.read_envelope(args.run_dir / "results.json", "retrieval_results")
        self.assertEqual(len(results), 4)
        for row in results:
            self.assertIn("llm_output_text", row["artifacts"])
            self.assertIn("cosine=", row["artifacts"]["llm_output_text"])
            self.assertEqual(row["artifacts"]["retrieval"]["top_k"], len(row["golden_evidence_ids"]))
        audit = read_audit(args.run_dir)
        self.assertEqual(len(audit), 2 * 2 * 8)
        args.resume = True
        self.assertEqual(rag.run_benchmark(method, args, LOGGER), 0)
        self.assertEqual(len(read_audit(args.run_dir)), 2 * 2 * 8)


if __name__ == "__main__":
    unittest.main()

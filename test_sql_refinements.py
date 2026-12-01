"""CPU-only tests for SQL outcome taxonomy, sandbox security and semantic YAML.
Run: python -m unittest test_sql_refinements -v."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml

import pipeline_common as pipeline
import retrieval_common as retrieval
import run_knowledge_graph_benchmark_v3 as kg
import run_mcp_benchmark as mcp

ROOT = Path(__file__).parent
def _args():
    parser = argparse.ArgumentParser()
    retrieval.add_benchmark_arguments(parser)
    args = parser.parse_args([])
    args.__dict__.update(sql_timeout=0.5, max_result_rows=50, thinking=False, query_timeout=0.5)
    return args


ARGS = _args()
SLOW = ("SELECT CAST(SUM(LENGTH(t0.evidence_id || t13.evidence_id)) AS TEXT) AS evidence_id FROM " + ", ".join(f"{{T}} t{i}" for i in range(14)))


def example(domain):
    return retrieval.synthetic_examples(domain)[2]  # level 2, valid


def context(domain, method):
    return SimpleNamespace(schema=pipeline.EVIDENCE_SCHEMAS[domain], args=ARGS, benchmark=SimpleNamespace(domain=domain),
                           method=method, state={"prompts": {c: "p" for c in mcp.CONDITIONS}})


def stage(raw=None, status="ok"):
    return {"status": status, "invoked": True, "raw_output": raw, "input_tokens": 1, "output_tokens": 1,
            "finish_reason": "length" if status == "truncated" else "stop", "engine_latency_seconds": 0.0,
            "error": {"type": "X", "message": "boom"} if status == "generation_error" else None}


class MCPExecutionTests(unittest.TestCase):
    def setUp(self):
        self.example = example("edgar")
        self.rows, self.schema = self.example["evidence_list"], pipeline.EVIDENCE_SCHEMAS["edgar"]

    def outcome(self, sql):
        with self.assertRaises(mcp.SQLFailure) as caught:
            mcp.execute_sql(sql, self.rows, self.schema, ARGS)
        return caught.exception

    def test_invalid_code(self):
        for sql in ("SELEC evidence_id FROM evidence", "SELECT evidence_id FROM nope", "SELECT nope FROM evidence",
                    "SELECT foo(evidence_id) AS evidence_id FROM evidence", "SELECT evidence_id FROM evidence WHERE",
                    "SELECT evidence_id FROM evidence QUALIFY ROW_NUMBER() OVER () = 1"):
            with self.subTest(sql=sql):
                failure = self.outcome(sql)
                self.assertEqual(failure.outcome, "invalid_code")
                self.assertIsNotNone(failure.diagnostics["sql_seconds"])

    def test_policy_rejected_attack_vectors(self):
        for sql in ("SELECT name AS evidence_id FROM sqlite_master", "SELECT evidence_id FROM evidence; DELETE FROM evidence",
                    "SELECT load_extension('x') AS evidence_id", "SELECT printf('%s', evidence_id) AS evidence_id FROM evidence",
                    "SELECT readfile('/etc/passwd') AS evidence_id", "SELECT * FROM pragma_table_info('evidence')",
                    "DELETE FROM evidence", "ATTACH DATABASE '/tmp/x.db' AS x", "PRAGMA query_only=OFF"):
            with self.subTest(sql=sql):
                failure = self.outcome(sql)
                self.assertIn(failure.outcome, ("policy_rejected", "invalid_code"))
                if not sql.startswith(("SELECT readfile", "SELECT load_extension")):  # unknown functions do not compile
                    self.assertEqual(failure.outcome, "policy_rejected")

    def test_timeout_is_execution_error_with_timing(self):
        failure = self.outcome(SLOW.replace("{T}", "evidence"))
        self.assertEqual((failure.outcome, failure.kind), ("execution_error", "QueryTimeout"))
        self.assertGreaterEqual(failure.diagnostics["sql_seconds"], ARGS.sql_timeout)

    def test_invalid_result_shape(self):
        for sql in ("SELECT evidence_id, val FROM evidence", "SELECT val AS evidence_id FROM evidence",
                    "SELECT NULL AS evidence_id", "SELECT e.evidence_id FROM evidence e, evidence a, evidence b"):
            with self.subTest(sql=sql):
                self.assertEqual(self.outcome(sql).outcome, "invalid_result_shape")

    def test_outcome_artifacts(self):
        self.assertEqual(mcp.sql_outcome_artifacts("invalid_code"),
                         {"sql_outcome": "invalid_code", "sql_invalid_code": True, "sql_executed": False, "sql_attempted": True})
        for outcome in ("invalid_result_shape", "valid_correct", "valid_incorrect"):
            self.assertTrue(mcp.sql_outcome_artifacts(outcome)["sql_executed"])
        for outcome in ("policy_rejected", "execution_error"):
            self.assertFalse(mcp.sql_outcome_artifacts(outcome)["sql_executed"])
        self.assertFalse(mcp.sql_outcome_artifacts(None)["sql_attempted"])
        with self.assertRaises(ValueError):
            mcp.sql_outcome_artifacts("ok")
        self.assertEqual(mcp.executed_outcome(["a", "a"], ["a"]), "valid_correct")
        self.assertEqual(mcp.executed_outcome(["a"], ["a", "b"]), "valid_incorrect")


class ProcessTests(unittest.TestCase):
    def run_cases(self, module, domain, cases):
        ex = example(domain)
        gold = ex["golden_evidence_ids"]
        table = "evidence" if module is mcp else "Evidence"
        gold_sql = f"SELECT evidence_id FROM {table} WHERE evidence_id IN ({', '.join(repr(i) for i in gold)})"
        ctx, condition = context(domain, module.METHOD), module.CONDITIONS[-1]
        key = retrieval.result_key(ex, condition)
        rows = {}
        for name, (raw, status) in cases.items():
            raw = raw.replace("{GOLD}", gold_sql).replace("{T}", table) if raw else raw
            with mock.patch.object(module, "run_stage", return_value={key: stage(raw, status)}):
                [rows[name]] = module.process(ctx, [(ex, condition)])
        return rows

    CASES = {"correct": ("{GOLD}", "ok"),
             "duplicate": ("{GOLD} UNION ALL {GOLD}", "ok"),
             "incorrect": ("SELECT evidence_id FROM {T}", "ok"),
             "syntax": ("SELECT evidence_id FROM {T} WHERE", "ok"),
             "column": ("SELECT nope AS evidence_id FROM {T}", "ok"),
             "policy": ("SELECT evidence_id FROM {T}; DELETE FROM {T}", "ok"),
             "timeout": (SLOW, "ok"),
             "shape": ("SELECT 1 AS other", "ok"),
             "unfinished": ("<think>still thinking", "ok"),
             "truncated": ("SELECT evidence_id FR", "truncated"),
             "generation": (None, "generation_error")}
    EXPECTED = {"correct": ("ok", "valid_correct"), "duplicate": ("ok", "valid_correct"),
                "incorrect": ("ok", "valid_incorrect"), "syntax": ("execution_error", "invalid_code"),
                "column": ("execution_error", "invalid_code"),
                "policy": ("execution_error", "policy_rejected"), "timeout": ("execution_error", "execution_error"),
                "shape": ("execution_error", "invalid_result_shape"), "unfinished": ("invalid_output", "invalid_code"),
                "truncated": ("truncated", "invalid_code"), "generation": ("generation_error", None)}

    def check(self, module, domain):
        rows = self.run_cases(module, domain, self.CASES)
        self.assertFalse({row["status"] for row in rows.values()} & {"input_error"})
        for name, (status, outcome) in self.EXPECTED.items():
            with self.subTest(module=module.__name__, case=name):
                row = rows[name]
                self.assertEqual(row["status"], status)
                self.assertEqual(row["artifacts"]["sql_outcome"], outcome)
                self.assertEqual(row["artifacts"]["sql_invalid_code"], outcome == "invalid_code")
                self.assertEqual(row["artifacts"]["sql_executed"], outcome in ("valid_correct", "valid_incorrect", "invalid_result_shape"))
                self.assertEqual(row["artifacts"]["sql_attempted"], outcome is not None)
        self.assertTrue(rows["correct"]["metrics"]["strict_match"])
        self.assertTrue(rows["duplicate"]["metrics"]["exact_match"])
        self.assertFalse(rows["duplicate"]["metrics"]["strict_match"])  # strict metric unchanged
        self.assertFalse(rows["incorrect"]["metrics"]["exact_match"])
        return rows

    def test_mcp_process(self):
        rows = self.check(mcp, "edgar")
        self.assertIsNotNone(rows["timeout"]["artifacts"]["sql_seconds"])
        rows = self.run_cases(mcp, "broker", {"delete": ("DELETE FROM evidence", "ok"), "prose": ("Here is SQL", "ok")})
        self.assertEqual((rows["delete"]["status"], rows["delete"]["artifacts"]["sql_outcome"]), ("invalid_output", "policy_rejected"))
        self.assertEqual((rows["prose"]["status"], rows["prose"]["artifacts"]["sql_outcome"]), ("invalid_output", "invalid_code"))

    def test_kg_process(self):
        for domain in ("edgar", "broker"):
            rows = self.check(kg, domain)
            self.assertGreaterEqual(rows["timeout"]["artifacts"]["execution"]["execution_seconds"], ARGS.query_timeout)
        rows = self.run_cases(kg, "edgar", {"delete": ("DELETE FROM Evidence", "ok"), "empty": ("```sql\n```", "ok")})
        self.assertEqual((rows["delete"]["status"], rows["delete"]["artifacts"]["sql_outcome"]), ("execution_error", "policy_rejected"))
        self.assertEqual((rows["empty"]["status"], rows["empty"]["artifacts"]["sql_outcome"]), ("invalid_output", "invalid_code"))

    def test_kg_method_and_docstring(self):
        self.assertEqual(kg.METHOD.name, "knowledge_graph_v3")
        self.assertIn("run_knowledge_graph_benchmark_v3.py --self-test", kg.__doc__)
        self.assertIn("knowledge_graph_v3/<split>", kg.__doc__)


class SemanticModelTests(unittest.TestCase):
    def test_models_match_schema_contract_and_hide_answers(self):
        for domain in ("broker", "edgar"):
            with self.subTest(domain=domain):
                path = ROOT / "semantic_models" / f"{domain}.yaml"
                text = mcp.load_semantic_model(path, domain)
                model, schema = yaml.safe_load(text), pipeline.EVIDENCE_SCHEMAS[domain]
                self.assertEqual(model["evidence_schema"], schema["name"])
                self.assertEqual(set(model["columns"]), set(pipeline.evidence_fields(schema)))
                for field in schema["fields"]:
                    column = model["columns"][field["name"]]
                    self.assertEqual(set(column) - {"positive"}, {"data_type", "nullable", "description"})
                    self.assertEqual(column["data_type"], mcp.SQL_TYPES[field["type"]])
                    self.assertEqual(column["nullable"], field["nullable"])
                key = "version_history_key" if domain == "edgar" else "history_key"
                self.assertEqual(model["grain"][key], schema["history_key"])
                self.assertLess(len(text.splitlines()), 90)
                for row in retrieval.synthetic_examples(domain):
                    self.assertNotIn(row["example_id"], text)
                    for identity in row["golden_evidence_ids"]:
                        self.assertNotIn(identity, text)
                self.assertNotIn("template_id", text)

    def test_conditions_differ_only_by_yaml(self):
        schema = pipeline.EVIDENCE_SCHEMAS["broker"]
        text = (ROOT / "semantic_models/broker.yaml").read_text(encoding="utf-8")
        baseline, semantic = mcp.system_prompt(schema, None), mcp.system_prompt(schema, text)
        self.assertEqual(semantic, baseline + mcp.SEMANTIC_SUFFIX + text)

    def test_key_rules_present(self):
        broker = yaml.safe_load((ROOT / "semantic_models/broker.yaml").read_text())
        edgar = yaml.safe_load((ROOT / "semantic_models/edgar.yaml").read_text())
        for section in ("cutoff", "prevailing", "boundary", "window", "ties"):
            self.assertIn(section, broker["temporal_rules"])
        for section in ("revision_pct", "material_raise", "material_cut", "between_reports", "disagreement", "precision"):
            self.assertIn(section, broker["arithmetic_rules"])
        for section in ("cutoff", "ordering", "consecutive", "boundary", "annual_vintage", "ties"):
            self.assertIn(section, edgar["temporal_rules"])
        for section in ("revision_threshold", "change", "yoy_growth", "precision"):
            self.assertIn(section, edgar["arithmetic_rules"])


class RepresentativeGoldSQLTests(unittest.TestCase):
    """SQL written from the YAML rules reproduces Python-computed gold on synthetic evidence."""

    def test_edgar_consecutive_revisions(self):
        rows, schema = example("edgar")["evidence_list"], pipeline.EVIDENCE_SCHEMAS["edgar"]
        sql = '''WITH h AS (SELECT evidence_id, val, filed, LAG(evidence_id) OVER w AS prev_id, LAG(val) OVER w AS prev_val
                 FROM evidence WHERE cik = '0000000001' AND concept = 'Revenues' AND unit = 'USD'
                   AND "start" = '2020-01-01' AND "end" = '2020-12-31' AND filed <= '2021-12-31'
                 WINDOW w AS (PARTITION BY cik, taxonomy, concept, unit, "start", "end" ORDER BY filed)),
               q AS (SELECT * FROM h WHERE prev_id IS NOT NULL AND prev_val <> 0 AND filed >= '2021-04-01'
                       AND 100.0 * ABS(val - prev_val) >= 0.05 * ABS(prev_val))
               SELECT evidence_id FROM q UNION SELECT prev_id FROM q'''
        ids, _, _ = mcp.execute_sql(sql, rows, schema, ARGS)
        ordered = sorted(rows, key=lambda row: row["filed"])
        expected = set()
        for earlier, later in zip(ordered, ordered[1:]):
            if later["filed"] >= "2021-04-01":
                expected |= {earlier["evidence_id"], later["evidence_id"]}
        self.assertEqual(set(ids), expected)
        self.assertEqual(len(ids), len(set(ids)))

    def test_broker_boundary_endpoints(self):
        rows, schema = example("broker")["evidence_list"], pipeline.EVIDENCE_SCHEMAS["broker"]
        boundary, cutoff = "2021-03-15", "2021-12-31"
        sql = f'''SELECT evidence_id FROM (SELECT evidence_id FROM evidence WHERE ticker = 'TST' AND firm = 'Firm0'
                    AND date < '{boundary}' ORDER BY date DESC LIMIT 1)
                  UNION SELECT evidence_id FROM (SELECT evidence_id FROM evidence WHERE ticker = 'TST' AND firm = 'Firm0'
                    AND date >= '{boundary}' AND date <= '{cutoff}' ORDER BY date ASC LIMIT 1)'''
        ids, _, _ = mcp.execute_sql(sql, rows, schema, ARGS)
        firm = sorted((row for row in rows if row["firm"] == "Firm0"), key=lambda row: row["date"])
        before = [row for row in firm if row["date"] < boundary][-1]
        after = [row for row in firm if boundary <= row["date"] <= cutoff][0]
        self.assertEqual(set(ids), {before["evidence_id"], after["evidence_id"]})


if __name__ == "__main__":
    unittest.main()

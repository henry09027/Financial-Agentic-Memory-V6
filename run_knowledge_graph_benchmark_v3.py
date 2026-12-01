#!/usr/bin/env python3
"""Step 3a (v3): knowledge-graph retrieval benchmark (rule-built graph -> model-written SQL -> executor).

    python run_knowledge_graph_benchmark_v3.py --smoke-test  # 20 examples, two conditions
    python run_knowledge_graph_benchmark_v3.py --input artifacts/benchmarks/edgar.filtered.parquet
    python run_knowledge_graph_benchmark_v3.py --input artifacts/benchmarks/edgar.filtered.parquet --resume
    python run_knowledge_graph_benchmark_v3.py --self-test          # CPU, fake model, both domains

Conditions (paired on identical examples): traditional, temporal.
Per (example, condition):
  1. graph    : Python builds a property graph from the evidence list with fixed rules (no model) and
                loads it into an in-memory SQLite database: one table per node label, one per edge type
  2. query    : question + graph schema only (no graph data)  -> one SQLite SELECT statement
                (the model only writes SQL; it never builds or edits the graph)
  3. executor : Python runs the statement read-only on the graph -> list of evidence_id
                 (every returned row counts, so duplicate rows fail strict_match exactly as a
                 duplicated ID in a JSON answer does)
Statuses: an unfinished reasoning block or an empty query -> invalid_output; a query that fails,
is rejected (not read-only), times out or returns no usable evidence_id column -> execution_error.
Artifacts additionally record sql_outcome (run_mcp_benchmark.SQL_OUTCOMES: invalid_code, policy_rejected,
execution_error, invalid_result_shape, valid_correct, valid_incorrect), sql_invalid_code, sql_executed
and sql_attempted, so code that cannot compile is separated from SQL that ran but retrieved wrongly.
The two conditions differ only in the temporal edges: traditional = evidence linked to its entities
and its history; temporal = the same graph plus NEXT and SAME_DATE edges ordering every history by
its date field. Python builds the graph, executes and scores but never repairs model output or
chooses evidence. Prompts are domain-neutral; the benchmark's evidence_schema (fields, notes,
history key) defines the graph, so EDGAR and broker benchmarks run through the same code.

Shared with run_mcp_benchmark.py (retrieval_common.py): CLI, balanced selection, vLLM
backend, journal + fingerprinted --resume, statuses, scoring, results.json / results.csv /
summary.json / summary.csv under artifacts/results/<benchmark>/knowledge_graph_v3/<split>/
(method knowledge_graph_v3, so v1/v2 knowledge_graph outputs are never reused or overwritten).
Exit codes: 0 complete, 1 error, 130 interrupted (resume).
Requirements: pip install -r requirements-gpu.txt (no extra packages for --self-test; sqlite3 is stdlib).
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import time

# vLLM's FlashInfer top-k/top-p sampler JIT-compiles CUDA code at engine start and fails with an older
# system nvcc ("Unknown option '--compress-mode=size'"). Runs are greedy (temperature 0), so vLLM's
# built-in PyTorch sampler gives the same tokens. Set before vLLM is imported; export
# VLLM_USE_FLASHINFER_SAMPLER=1 to override.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from pipeline_common import get_logger, run_main, setup_logging, stable_hash
from retrieval_common import (Method, RunContext, add_benchmark_arguments, final_answer_text, input_error_result,
                              make_result, result_key, run_benchmark, run_stage, stage_failure,
                              validate_benchmark_args, validate_example)
from run_mcp_benchmark import (classify_sqlite_error, executed_outcome, sql_outcome_artifacts,
                               stage_sql_outcome)

LOG = get_logger("knowledge_graph")

# ---------------------------------------------------------------------------
# Graph rules (no model). Entity nodes are keyed by ALL their field values, so no information is
# merged or lost; every evidence record is one Evidence node carrying every evidence field.
# ---------------------------------------------------------------------------
GRAPH_VERSION = "fam-kg-rules-v1"
ENTITY_SPECS = {
    "edgar": [
        {"label": "Company", "edge": "OF_COMPANY", "fields": ["cik", "ticker", "entity_name"],
         "description": "Reporting company."},
        {"label": "Concept", "edge": "OF_CONCEPT", "fields": ["taxonomy", "concept", "label", "item"],
         "description": "XBRL concept and its metric family."},
        {"label": "Period", "edge": "FOR_PERIOD", "fields": ["start", "end"], "description": "Measured period."},
        {"label": "Filing", "edge": "IN_FILING", "fields": ["cik", "accn", "form", "filed", "source_url"],
         "description": "SEC filing (accession) that reported the value."},
    ],
    "broker": [
        {"label": "Stock", "edge": "ON_STOCK", "fields": ["ticker"], "description": "Covered stock."},
        {"label": "Firm", "edge": "BY_FIRM", "fields": ["firm"], "description": "Broker or research firm."},
    ],
}
HISTORY_LABEL, HISTORY_EDGE = "History", "IN_HISTORY"
SQL_TYPES = {"string": "TEXT", "date": "TEXT", "number": "REAL", "integer": "INTEGER"}
CONDITIONS = ("traditional", "temporal")


def entity_specs(schema: dict) -> list[dict]:
    """Domain entities plus the History entity (one per distinct history_key value)."""
    names = {field["name"] for field in schema["fields"]}
    specs = ENTITY_SPECS.get(schema["domain"], []) + [
        {"label": HISTORY_LABEL, "edge": HISTORY_EDGE, "fields": list(schema["history_key"]),
         "description": "All versions of one tracked quantity: evidence records sharing "
                        + ", ".join(schema["history_key"]) + "."}]
    for spec in specs:
        missing = set(spec["fields"]) - names
        if missing:
            raise ValueError(f"Graph entity {spec['label']} uses fields missing from evidence_schema: {sorted(missing)}")
    return specs


def build_graph(evidence: list[dict], schema: dict, condition: str) -> dict:
    """Deterministic property graph in the {nodes, edges} shape: same input, same graph."""
    id_field, date_field = schema["id_field"], schema["date_field"]
    fields = [field["name"] for field in schema["fields"]]
    rows = sorted(evidence, key=lambda row: row[id_field])
    nodes = [{"id": row[id_field], "label": "Evidence", "properties": {name: row[name] for name in fields}} for row in rows]
    edges, entities = [], {}
    for spec in entity_specs(schema):
        for row in rows:
            values = [row[name] for name in spec["fields"]]
            node_id = f"{spec['label'].lower()}_{stable_hash([spec['label'], values])[:12]}"
            if node_id not in entities:
                entities[node_id] = {"id": node_id, "label": spec["label"], "properties": dict(zip(spec["fields"], values))}
            edges.append({"source": row[id_field], "target": node_id, "type": spec["edge"], "properties": {}})
    nodes += sorted(entities.values(), key=lambda node: (node["label"], node["id"]))
    if condition == "temporal":
        histories: dict[str, dict[str, list[str]]] = {}
        for row in rows:
            history = stable_hash([row[name] for name in schema["history_key"]])
            histories.setdefault(history, {}).setdefault(row[date_field], []).append(row[id_field])
        for by_date in histories.values():
            dates = sorted(by_date)
            for earlier, later in zip(dates, dates[1:]):  # every record of one date -> every record of the next date
                edges += [{"source": a, "target": b, "type": "NEXT", "properties": {}} for a in by_date[earlier] for b in by_date[later]]
            for ids in by_date.values():  # same-date ties, both directions
                edges += [{"source": a, "target": b, "type": "SAME_DATE", "properties": {}} for a in ids for b in ids if a != b]
    elif condition != "traditional":
        raise ValueError(f"Unknown condition {condition!r}")
    return {"nodes": nodes, "edges": edges}


def graph_summary(graph: dict) -> dict:
    return {"version": GRAPH_VERSION, "nodes": len(graph["nodes"]), "edges": len(graph["edges"]),
            "node_labels": dict(sorted(Counter(node["label"] for node in graph["nodes"]).items())),
            "edge_types": dict(sorted(Counter(edge["type"] for edge in graph["edges"]).items())),
            "sha256": stable_hash(graph)}


# ---------------------------------------------------------------------------
# SQLite encoding of the graph and its schema (the only graph information the model sees)
# ---------------------------------------------------------------------------
def table_layout(schema: dict, condition: str) -> tuple[list[dict], list[dict]]:
    types = {field["name"]: field for field in schema["fields"]}
    column = lambda name: {"name": name, "type": SQL_TYPES[types[name]["type"]], "description": types[name]["description"]}
    node_tables = [{"name": "Evidence", "description": f"One row per evidence record; node_id equals {schema['id_field']}.",
                    "columns": [{"name": "node_id", "type": "TEXT", "description": "Node key."}]
                               + [column(field["name"]) for field in schema["fields"]]}]
    edge_tables = []
    for spec in entity_specs(schema):
        node_tables.append({"name": spec["label"], "description": f"{spec['description']} One row per distinct ("
                            + ", ".join(spec["fields"]) + ") among the evidence.",
                            "columns": [{"name": "node_id", "type": "TEXT", "description": "Node key."}]
                                       + [column(name) for name in spec["fields"]]})
        edge_tables.append({"name": spec["edge"], "source": "Evidence", "target": spec["label"],
                            "description": f"Each evidence record to its {spec['label']}."})
    if condition == "temporal":
        date = schema["date_field"]
        edge_tables += [
            {"name": "NEXT", "source": "Evidence", "target": "Evidence",
             "description": f"Within one History, from each record to each record on the next later distinct {date} "
                            f"(consecutive versions). A record without an outgoing NEXT edge has the latest {date} of its "
                            f"History; one without an incoming NEXT edge has the earliest."},
            {"name": "SAME_DATE", "source": "Evidence", "target": "Evidence",
             "description": f"Within one History, between distinct records with the same {date}; stored in both directions."}]
    return node_tables, edge_tables


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def graph_schema_text(schema: dict, condition: str) -> str:
    node_tables, edge_tables = table_layout(schema, condition)
    lines = ["Graph schema (SQLite). Each node is a row of its label's table, keyed by node_id. Each edge is a row "
             "(source, target) of its type's table; source and target hold node_id values.", "Node tables:"]
    for table in node_tables:
        lines.append(f"- {table['name']}: {table['description']}")
        lines += [f"    {item['name']} {item['type']}: {item['description']}" for item in table["columns"]]
    lines.append("Edge tables:")
    lines += [f"- {table['name']}(source -> {table['source']}.node_id, target -> {table['target']}.node_id): "
              f"{table['description']}" for table in edge_tables]
    lines.append("Evidence notes:")
    lines += [f"- {note}" for note in schema["notes"]]
    return "\n".join(lines)


def load_database(graph: dict, schema: dict, condition: str) -> sqlite3.Connection:
    node_tables, edge_tables = table_layout(schema, condition)
    connection = sqlite3.connect(":memory:")
    for table in node_tables:
        names = [item["name"] for item in table["columns"]]
        connection.execute(f"CREATE TABLE {quote(table['name'])} ("
                           + ", ".join(f"{quote(item['name'])} {item['type']}" for item in table["columns"]) + ")")
        rows = [[node["id"]] + [node["properties"][name] for name in names[1:]]
                for node in graph["nodes"] if node["label"] == table["name"]]
        connection.executemany(f"INSERT INTO {quote(table['name'])} VALUES ({', '.join('?' * len(names))})", rows)
    for table in edge_tables:
        connection.execute(f"CREATE TABLE {quote(table['name'])} (source TEXT, target TEXT)")
        connection.executemany(f"INSERT INTO {quote(table['name'])} VALUES (?, ?)",
                               [(edge["source"], edge["target"]) for edge in graph["edges"] if edge["type"] == table["name"]])
    connection.commit()
    connection.execute("PRAGMA query_only = ON")
    return connection


# ---------------------------------------------------------------------------
# Executor: one read-only SELECT, time-limited; the evidence_id column is the prediction
# ---------------------------------------------------------------------------
ALLOWED_ACTIONS = frozenset({sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
                             getattr(sqlite3, "SQLITE_RECURSIVE", 33)})


class QueryFailure(ValueError):
    def __init__(self, kind: str, message: str, diagnostics: dict, outcome: str = "execution_error"):
        super().__init__(message)
        self.kind, self.diagnostics, self.outcome = kind, diagnostics, outcome


def query_text(raw_output: str, thinking: bool) -> tuple[str, bool]:
    """Text after the last </think>; one wrapping Markdown fence (e.g. ```sql) is removed and recorded."""
    text, fenced = final_answer_text(raw_output, thinking)
    return text.strip(), fenced


def execute_query(connection: sqlite3.Connection, sql: str, context_ids: set[str], timeout: float, max_rows: int) -> tuple[list[str], dict]:
    tables, denied, timed_out = set(), [], [False]
    diagnostics = {"tables_read": [], "rows": 0, "duplicate_rows": 0, "unknown_ids": [], "execution_seconds": 0.0}

    def authorizer(action, first, second, database, source):  # noqa: ARG001 - sqlite3 callback signature
        if action == sqlite3.SQLITE_READ and first:
            tables.add(first)
        if action in ALLOWED_ACTIONS:
            return sqlite3.SQLITE_OK
        denied.append(action)
        return sqlite3.SQLITE_DENY

    def progress():
        timed_out[0] = time.perf_counter() > deadline
        return int(timed_out[0])

    started = time.perf_counter()
    deadline = started + timeout
    connection.set_authorizer(authorizer)
    connection.set_progress_handler(progress, 1000)

    def fail(kind: str, message: str, outcome: str):
        diagnostics.update(tables_read=sorted(tables), execution_seconds=time.perf_counter() - started)
        raise QueryFailure(kind, message, diagnostics, outcome)

    if not sql:
        fail("EmptyQuery", "The model returned no SQL", "invalid_code")
    try:
        cursor = connection.execute(sql)
        columns = [item[0] for item in cursor.description or []]
        rows = cursor.fetchmany(max_rows + 1)
    except sqlite3.Error as error:
        if timed_out[0]:
            fail("QueryTimeout", f"Query exceeded {timeout:g} s", "execution_error")
        if denied:
            fail("QueryRejected", f"Only read-only SELECT statements are allowed (denied action {denied[0]}): {error}",
                 "policy_rejected")
        fail(type(error).__name__, str(error), classify_sqlite_error(error))
    matches = [index for index, name in enumerate(columns) if name.lower() == "evidence_id"]
    if len(matches) != 1:
        fail("InvalidResult", f"The result needs exactly one evidence_id column; got columns {columns}", "invalid_result_shape")
    if len(rows) > max_rows:
        fail("ResultTooLarge", f"Query returned more than {max_rows} rows", "invalid_result_shape")
    values = [row[matches[0]] for row in rows]
    if any(not isinstance(value, str) for value in values):
        fail("InvalidResult", "evidence_id values must be non-null strings", "invalid_result_shape")
    diagnostics.update(tables_read=sorted(tables), rows=len(values), duplicate_rows=len(values) - len(set(values)),
                       unknown_ids=sorted(set(values) - context_ids), execution_seconds=time.perf_counter() - started)
    return values, diagnostics  # every row; the harness deduplicates and scores duplicates/unknown IDs


def run_query(graph: dict, schema: dict, condition: str, sql: str, args) -> tuple[list[str], dict]:
    started = time.perf_counter()
    connection = load_database(graph, schema, condition)
    load_seconds = time.perf_counter() - started
    context_ids = {node["id"] for node in graph["nodes"] if node["label"] == "Evidence"}
    try:
        predicted, diagnostics = execute_query(connection, sql, context_ids, args.query_timeout, args.max_result_rows)
    except QueryFailure as failure:
        failure.diagnostics["load_seconds"] = load_seconds
        raise
    finally:
        connection.close()
    return predicted, dict(diagnostics, load_seconds=load_seconds)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
QUERY_SYSTEM = """You are a query writer for a knowledge graph. You receive a question and the
schema of a property graph stored in SQLite, NOT the graph's data. Write ONE read-only SQLite
statement that, run against the graph, returns exactly the evidence records the question requires.
The result must have one column named evidence_id holding Evidence.evidence_id values; other
columns are ignored. Encode every condition the question states (identifiers, periods, dates,
windows, thresholds, ordering, cutoff) in the query; do not guess data values it does not state.
Use only the tables and columns in the schema. Double-quote identifiers that are SQL keywords,
e.g. "end". Dates are ISO text (YYYY-MM-DD) and compare correctly as strings. Floating-point
division can misjudge exact thresholds; prefer multiplied comparisons (100 * a >= t * b).
SELECT or WITH only (CTEs, recursive CTEs and window functions are allowed); no other statement.
Output ONLY the SQL statement, without Markdown or commentary.
The question's answer-format instruction is met by your query's result: do not output a JSON list."""
GRAPH_INSTRUCTIONS = {
    "traditional": "The graph is a traditional property graph: evidence records linked to their entities and their "
                   "History. Dates are properties only; there are no temporal ordering edges.",
    "temporal": "The graph is a temporal property graph: evidence records linked to their entities and their History, "
                "plus NEXT and SAME_DATE edges ordering the records of each History (records sharing: {history_key}) "
                "by {date_field}, with same-date ties preserved.",
}


def query_messages(question: str, condition: str, schema: dict) -> list[dict]:
    instruction = GRAPH_INSTRUCTIONS[condition].format(history_key=", ".join(schema["history_key"]),
                                                       date_field=schema["date_field"])
    return [{"role": "system", "content": f"{QUERY_SYSTEM}\n\n{instruction}\n\n{graph_schema_text(schema, condition)}"},
            {"role": "user", "content": json.dumps({"question": question}, ensure_ascii=False)}]


# ---------------------------------------------------------------------------
# Benchmark method
# ---------------------------------------------------------------------------
def process(context: RunContext, batch: list[tuple[dict, str]]) -> list[dict]:
    schema, args = context.schema, context.args
    results, prepared = {}, {}
    for example, condition in batch:
        key = result_key(example, condition)
        try:
            validate_example(example, schema)
            started = time.perf_counter()
            graph = build_graph(example["evidence_list"], schema, condition)
            prepared[key] = (example, condition, graph, time.perf_counter() - started)
        except Exception as error:  # noqa: BLE001 - recorded as input_error
            results[key] = input_error_result(context, example, condition, error)
    query = run_stage(context, [(key, query_messages(example["question"], condition, schema))
                                for key, (example, condition, _, _) in prepared.items()], "query", args.max_tokens)
    for key, (example, condition, graph, build_seconds) in prepared.items():
        stage, started = query[key], time.perf_counter()
        artifacts = {"graph_summary": graph_summary(graph), "timings": {"graph_build_seconds": build_seconds}}
        if stage["status"] != "ok":
            status, error = stage_failure("query", stage)
            predicted, outcome = [], stage_sql_outcome(stage)
        else:
            try:
                sql, fenced = query_text(stage["raw_output"], args.thinking)
                artifacts.update(query=sql, fenced_outputs={"query": fenced})
                predicted, artifacts["execution"] = run_query(graph, schema, condition, sql, args)
                status, error = "ok", None
                outcome = executed_outcome(predicted, example.get("golden_evidence_ids"))
            except QueryFailure as failure:
                predicted, artifacts["execution"], outcome = [], failure.diagnostics, failure.outcome
                status = "invalid_output" if failure.kind == "EmptyQuery" else "execution_error"
                error = {"stage": "executor", "type": failure.kind, "message": str(failure)[:500]}
            except Exception as error_:  # noqa: BLE001
                predicted, status, outcome = [], "invalid_output", "invalid_code"  # e.g. unfinished reasoning
                error = {"stage": "query", "type": type(error_).__name__, "message": str(error_)[:500]}
        artifacts.update(sql_outcome_artifacts(outcome))
        results[key] = make_result(context, example, condition, status=status, error=error, predicted=predicted,
                                   stages={"query": stage}, artifacts=artifacts,
                                   postprocessing_seconds=build_seconds + time.perf_counter() - started)
    return [results[result_key(example, condition)] for example, condition in batch]


def fake_responder(messages: list[dict], call: int) -> str:
    json.loads(messages[-1]["content"])["question"]  # the payload is the question only
    if call % 7 == 0:
        return "SELEC evidence_id FROM Evidence"  # exercises execution_error (syntax error)
    if call % 17 == 0:
        return "```sql\n```"  # exercises invalid_output (empty query)
    if call % 11 == 0:
        return "DELETE FROM Evidence"  # exercises execution_error (rejected: not read-only)
    if call % 3 == 0 and "NEXT(" in messages[0]["content"]:  # temporal graph: latest record of every history
        sql = 'SELECT e.evidence_id FROM Evidence e WHERE NOT EXISTS (SELECT 1 FROM "NEXT" n WHERE n.source = e.node_id)'
    else:
        sql = "SELECT evidence_id FROM Evidence ORDER BY evidence_id LIMIT 2"
    return "```sql\n" + sql + "\n```" if call % 5 == 0 else sql


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--query-timeout", type=float, default=10.0,
                        help="Seconds a generated query may run before it is stopped (default: 10)")
    parser.add_argument("--max-result-rows", type=int, default=10000,
                        help="Largest query result accepted, in rows (default: 10000)")


METHOD = Method(name="knowledge_graph_v3", script=Path(__file__), conditions=CONDITIONS,
                prompts={"query_system": QUERY_SYSTEM, "graph_instructions": GRAPH_INSTRUCTIONS,
                         "graph_rules": {"version": GRAPH_VERSION, "entities": ENTITY_SPECS, "history_label": HISTORY_LABEL,
                                         "history_edge": HISTORY_EDGE, "sql_types": SQL_TYPES}},
                process=process, responder=fake_responder, add_arguments=add_arguments)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_benchmark_arguments(parser)
    METHOD.add_arguments(parser)
    args = parser.parse_args()
    validate_benchmark_args(parser, args)
    if not args.query_timeout > 0:
        parser.error("--query-timeout must be positive")
    if args.max_result_rows < 1:
        parser.error("--max-result-rows must be positive")
    setup_logging(args.log_level)
    return run_benchmark(METHOD, args, LOG)


if __name__ == "__main__":
    run_main(main, LOG)

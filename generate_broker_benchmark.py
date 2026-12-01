#!/usr/bin/env python3
"""Step 2b: generate the broker evidence-retrieval benchmark (rule-based; pyarrow for Parquet output).

    python generate_broker_benchmark.py
    python generate_broker_benchmark.py --overwrite
    python generate_broker_benchmark.py --self-test

Input : artifacts/raw/broker_revisions.json (download_broker.py; must be status=complete
        unless --allow-partial).
Output: artifacts/benchmarks/broker.parquet                   (all examples, schema fam-benchmark-v3)
        artifacts/benchmarks/broker.audit.parquet             (logged candidates)
        artifacts/benchmarks/broker.metadata.parquet          (run information for both files)
        artifacts/benchmarks/broker.filtered.parquet          (balanced subset of broker.parquet)
        artifacts/benchmarks/broker.filtered.metadata.parquet (its run information)

No quotas: every proposal that yields a valid question is kept, at every natural context
size its neighborhoods produce, up to --max-context-size records (default 60); generation
stops after --max-candidates-per-level proposals per difficulty. Natural, gold-centered
neighborhoods are NEVER padded or trimmed; larger ones are rejected.
After the full benchmark is written, a balanced subset is filtered from it: --filter-per-size
examples (default 10) per difficulty x context size, for sizes --filter-min-size to
--filter-max-size (default 5 to 50) every --filter-size-step (default 1). Re-filter later
without regenerating: python filter_benchmark.py --input artifacts/benchmarks/broker.parquet

Templates (two per difficulty, alternating). Every question reads an analyst signal. Revisions
are measured relative to the target being replaced, 100 * (later - earlier) / earlier, so they
compare across stocks and firms whatever the share price.
  L1_revision_size / L1_revision_stance              size, or direction and level, of one report's revision
  L2_material_raises / L2_material_cuts              reports in a window raising / cutting the target by >= X%
  L3_analyst_disagreement / L3_relative_conviction   gap between two firms' prevailing targets on one stock /
                                                     which of two stocks one firm last revised more favourably
  L4_reaction_across_date / L4_drift_over_window     one firm's revision across a date / over a window
  L5_stronger_reaction / L5_stronger_drift           which of two firms turned more bullish, in percent

Proposals use no random numbers: the cutoff, ticker, anchor report, firms, window and threshold
of proposal n are SHA-256 derived from (template, n), so the same input gives the same benchmark.

Evidence prefilter (complete_positive_targets_v1): date, ticker and firm present and
both price targets finite and positive; duplicates on the projected fields removed.
"Latest/earliest" refer to this filtered collection. Stock splits are archived by the
downloader but NOT applied to price targets.

Conventions shared with generate_edgar_benchmark.py (see pipeline_common.py): example
schema, base/example IDs, sorted gold/distractor lists, decimal-string answers, question ending
(cutoff + answer instruction), gold-contract-v2, family/nesting checks, audit sidecar,
exit codes. Send a retriever ONLY pipeline_common.retriever_payload(example, schema).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import tempfile
from typing import Any

from pipeline_common import (BENCHMARK_CODEC, check_parquet_support, filter_benchmark, filter_options, filtered_path_for,
                             self_test_filter, BROKER_EVIDENCE_SCHEMA as SCHEMA, DEFAULT_PATHS, GOLD_CONTRACT_VERSION, LEVELS,
                             AuditLog, CandidateRejected, DeterministicStream, ExampleSink, FamilyChecker, ParquetSpoolWriter,
                             PipelineError, add_generator_arguments, quiet, audit_path_for, base_identifier,
                             benchmark_metadata, check_output, decimal_text, exclusive_lock, finalize_question,
                             generator_config, get_logger, make_example, metadata_path_for, open_raw_input,
                             publish_benchmark, reference, require, run_main, setup_logging, short_id, stable_hash,
                             stable_index, stable_order, stable_pick, stable_sample, validate_generator_args,
                             verify_common_example)

LOG = get_logger("generate_broker_benchmark")
DOMAIN = "broker"
GENERATOR_VERSION = "broker-generator-v3"
QUESTION_WINDOW_DAYS = (30, 90, 180, 365)
PERCENT_THRESHOLDS = (5, 10, 20)
PROJECTION = ["date", "ticker", "firm", "currentPriceTarget", "priorPriceTarget"]
SOURCE_POLICY = {
    "name": "complete_positive_targets_v1",
    "required_nonempty": ["date", "ticker", "firm"],
    "required_finite_positive": ["currentPriceTarget", "priorPriceTarget"],
    "date_rule": "UTC calendar date of Yahoo GradeDate, YYYY-MM-DD",
    "deduplicate_on": PROJECTION,
    "temporal_scope": "Latest/earliest refer to reports remaining after this prefilter.",
}
RULES = ("Match ticker and firm names exactly. All supplied reports have both targets available; "
         "latest and earliest refer to this report collection.")
# Each level keeps the operation of QUESTION_DESIGN.md section 2.4; each question asks for an analyst signal.
#   L1 lookup .......... one report: how big was the revision / did the analyst raise, cut or maintain?
#   L2 filter .......... material raises or cuts (percent of the replaced target) in a window: revision momentum
#   L3 latest per group  two firms' prevailing targets on one stock (disagreement), or one firm's latest
#                        revisions on two stocks (relative conviction)
#   L4 two endpoints ... one firm's revision across a date (reaction) or over a window (drift), in percent
#   L5 two x two ....... which of two firms turned more bullish across a date or over a window, in percent
TEMPLATES = {
    "L1_revision_size": {"level": 1, "kind": "lookup"},
    "L1_revision_stance": {"level": 1, "kind": "lookup"},
    "L2_material_raises": {"level": 2, "kind": "filter", "direction": "raise"},
    "L2_material_cuts": {"level": 2, "kind": "filter", "direction": "cut"},
    "L3_analyst_disagreement": {"level": 3, "kind": "latest", "groups": "firms"},
    "L3_relative_conviction": {"level": 3, "kind": "latest", "groups": "tickers"},
    "L4_reaction_across_date": {"level": 4, "kind": "boundary"},
    "L4_drift_over_window": {"level": 4, "kind": "window"},
    "L5_stronger_reaction": {"level": 5, "kind": "boundary"},
    "L5_stronger_drift": {"level": 5, "kind": "window"},
}
REVISION_FORMULA = "100 * (currentPriceTarget - priorPriceTarget) / priorPriceTarget"
CHANGE_FORMULA = "100 * (later currentPriceTarget - earlier currentPriceTarget) / earlier currentPriceTarget"


# ---------------------------------------------------------------------------
# Evidence preparation
# ---------------------------------------------------------------------------
def utc_day(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        moment = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).date().isoformat()


def positive_target(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def prepare_evidence(source, width: int) -> tuple[list[dict], dict, dict]:
    """Returns (evidence, audit, ticker -> CIK)."""
    audit, registry, seen, records, ciks = Counter(), {}, set(), [], {}
    for row in source:
        audit["source_rows"] += 1
        day = utc_day(row.get("GradeDate"))
        ticker, firm = row.get("ticker"), row.get("Firm")
        if day is None or not isinstance(ticker, str) or not ticker.strip() or not isinstance(firm, str) or not firm.strip():
            audit["invalid_identity_or_date_rows"] += 1
            continue
        targets = {field: positive_target(row.get(field)) for field in ("currentPriceTarget", "priorPriceTarget")}
        for field, value in targets.items():
            audit[f"unusable_{field}"] += value is None
        if None in targets.values():
            audit["excluded_target_rows"] += 1
            continue
        ticker = ticker.strip()
        cik = row.get("cik")
        require(isinstance(cik, str) and ciks.setdefault(ticker, cik) == cik, f"Ticker {ticker} has missing or inconsistent CIKs")
        record = {"date": day, "ticker": ticker, "firm": firm.strip(), **targets}
        fingerprint = stable_hash(record)
        if fingerprint in seen:
            audit["projected_duplicate_rows"] += 1
            continue
        seen.add(fingerprint)
        records.append(dict(evidence_id=short_id("e_", fingerprint, registry, width), **record))
    records.sort(key=lambda record: (record["date"], record["evidence_id"]))
    require(records, "No complete-target evidence remains")
    audit_out = dict(sorted(audit.items()), evidence_rows=len(records), earliest=records[0]["date"],
                     latest=records[-1]["date"], source_policy=SOURCE_POLICY)
    return records, audit_out, ciks


def decimal_value(value: Any) -> Decimal:
    return Decimal(repr(float(value)))


def percent_change(earlier: Any, later: Any) -> Fraction:
    """Exact 100 * (later - earlier) / earlier; earlier is a positive price target."""
    base = Fraction(decimal_value(earlier))
    return 100 * (Fraction(decimal_value(later)) - base) / base


def stance(earlier: Any, later: Any) -> str:
    change = percent_change(earlier, later)
    return "raised" if change > 0 else ("cut" if change < 0 else "maintained")


# ---------------------------------------------------------------------------
# Gold resolution (two independent implementations)
# ---------------------------------------------------------------------------
def resolve_gold(records: list[dict], template_id: str, params: dict) -> set[str]:
    spec = TEMPLATES[template_id]
    rows = [record for record in records if record["ticker"] in params["tickers"] and record["date"] <= params["cutoff"]]

    def choose(candidates, order=None):
        if not candidates:
            raise CandidateRejected("missing_endpoint")
        if order:
            selected_date = (min if order == "first" else max)(record["date"] for record in candidates)
            candidates = [record for record in candidates if record["date"] == selected_date]
        if len(candidates) != 1:
            raise CandidateRejected("ambiguous_same_day")
        return candidates[0]

    if spec["kind"] == "lookup":
        return {choose([record for record in rows if record["firm"] == params["firms"][0] and record["date"] == params["date"]])["evidence_id"]}
    if spec["kind"] == "filter":
        selected = set()
        for record in rows:
            if not params["start"] <= record["date"] <= params["end"]:
                continue
            revision = percent_change(record["priorPriceTarget"], record["currentPriceTarget"])
            matches = revision >= params["threshold"] if spec["direction"] == "raise" else -revision >= params["threshold"]
            if matches:
                selected.add(record["evidence_id"])
        return selected
    entities = ([(ticker, params["firms"][0]) for ticker in params["tickers"]] if spec.get("groups") == "tickers"
                else [(params["tickers"][0], firm) for firm in params["firms"]])
    selected, changes = set(), []
    for ticker, firm in entities:
        group = [record for record in rows if record["ticker"] == ticker and record["firm"] == firm]
        if spec["kind"] == "latest":
            selected.add(choose(group, "last")["evidence_id"])
            continue
        if spec["kind"] == "boundary":
            first = choose([record for record in group if record["date"] < params["boundary"]], "last")
            last = choose([record for record in group if record["date"] >= params["boundary"]], "first")
        else:
            window = [record for record in group if params["start"] <= record["date"] <= params["end"]]
            first, last = choose(window, "first"), choose(window, "last")
        if first["evidence_id"] == last["evidence_id"]:
            raise CandidateRejected("endpoints_not_distinct")
        selected.update([first["evidence_id"], last["evidence_id"]])
        changes.append(percent_change(first["currentPriceTarget"], last["currentPriceTarget"]))
    if spec["level"] == 5 and changes[0] == changes[1]:
        raise CandidateRejected("tied_comparison")
    return selected


def predicate(field, operator, value):
    return {"field": field, "operator": operator, "value": value}


def golden_conditions(template_id: str, params: dict) -> dict:
    spec, branches = TEMPLATES[template_id], []

    def branch(name, ticker, firm, times, mode, values=None):
        entities = [predicate("ticker", "=", ticker)]
        if firm is not None:
            entities.append(predicate("firm", "=", firm))
        branches.append({"name": name, "entity_filters": entities, "time_filters": times, "value_filters": values or [],
                         "selection": {"mode": mode, "order_by": "date", "partition_by": ["ticker", "firm"],
                                       "tie_policy": "reject" if mode != "all_matches" else "include_all"},
                         "expected_rows": 1 if mode != "all_matches" else None})

    kind = spec["kind"]
    if kind == "lookup":
        branch("dated_report", params["tickers"][0], params["firms"][0], [predicate("date", "=", params["date"])], "exactly_one")
    elif kind == "filter":
        metric = "target_raise_percent" if spec["direction"] == "raise" else "target_cut_percent"
        expression = (REVISION_FORMULA if metric == "target_raise_percent"
                      else "100 * (priorPriceTarget - currentPriceTarget) / priorPriceTarget")
        branch("matching_reports", params["tickers"][0], None,
               [predicate("date", ">=", params["start"]), predicate("date", "<=", params["end"])], "all_matches",
               values=[{"metric": metric, "expression": expression, "operator": ">=", "value": params["threshold"],
                        "arithmetic": "decimal; percentage comparison uses cross multiplication"}])
    else:
        entities = ([(ticker, params["firms"][0]) for ticker in params["tickers"]] if spec.get("groups") == "tickers"
                    else [(params["tickers"][0], firm) for firm in params["firms"]])
        for index, (ticker, firm) in enumerate(entities):
            if kind == "latest":
                branch(f"entity_{index}_latest", ticker, firm, [], "latest")
            elif kind == "boundary":
                branch(f"entity_{index}_earlier", ticker, firm, [predicate("date", "<", params["boundary"])], "latest")
                branch(f"entity_{index}_later", ticker, firm, [predicate("date", ">=", params["boundary"])], "earliest")
            else:
                times = [predicate("date", ">=", params["start"]), predicate("date", "<=", params["end"])]
                branch(f"entity_{index}_earlier", ticker, firm, copy.deepcopy(times), "earliest")
                branch(f"entity_{index}_later", ticker, firm, copy.deepcopy(times), "latest")
    return {"version": GOLD_CONTRACT_VERSION, "domain": DOMAIN, "template_id": template_id, "difficulty": spec["level"],
            "parameters": params, "cutoff_filter": predicate("date", "<=", params["cutoff"]),
            "temporal_order": "date", "tie_policy": "reject", "combine": "UNION_DISTINCT", "rule": kind,
            "source_scope": {"collection": "prefiltered_reports", "policy": SOURCE_POLICY["name"]},
            "branches": branches,
            "validity_conditions": {"nonempty_gold": True, "all_branches_required": True,
                                    "distinct_endpoints": kind in ["boundary", "window"],
                                    "comparison": {"metric": "100 * (later_currentPriceTarget - earlier_currentPriceTarget)"
                                                             " / earlier_currentPriceTarget",
                                                   "reject_equal_changes": spec["level"] == 5}},
            "expected_gold_count": None if kind == "filter" else len(branches)}


def condition_matches(record: dict, condition: dict) -> bool:
    value, expected, operator = record[condition["field"]], condition["value"], condition["operator"]
    if operator == "=":
        return value == expected
    if operator == "<":
        return value < expected
    if operator == "<=":
        return value <= expected
    if operator == ">=":
        return value >= expected
    raise PipelineError("Unknown condition operator")


def evaluate_golden_conditions(records: list[dict], contract: dict) -> set[str]:
    """Independent evaluator over the structured contract; whitelisted operations only, never eval."""
    require(contract["version"] == GOLD_CONTRACT_VERSION and contract["combine"] == "UNION_DISTINCT", "Unsupported contract")
    eligible = [record for record in records if condition_matches(record, contract["cutoff_filter"])]
    gold, endpoints = set(), defaultdict(list)
    for branch in contract["branches"]:
        conditions = branch["entity_filters"] + branch["time_filters"]
        chosen = [record for record in eligible if all(condition_matches(record, item) for item in conditions)]
        for value_filter in branch["value_filters"]:
            require(value_filter["operator"] == ">=", "Unsupported value operator")
            filtered = []
            for record in chosen:
                current, prior, threshold = map(decimal_value, [record["currentPriceTarget"], record["priorPriceTarget"], value_filter["value"]])
                if value_filter["metric"] == "target_raise_percent":
                    matches = (current - prior) * 100 >= threshold * prior
                elif value_filter["metric"] == "target_cut_percent":
                    matches = (prior - current) * 100 >= threshold * prior
                else:
                    raise PipelineError("Unsupported value metric")
                if matches:
                    filtered.append(record)
            chosen = filtered
        mode = branch["selection"]["mode"]
        if mode != "all_matches":
            if not chosen:
                raise CandidateRejected("missing_endpoint")
            if mode in ["earliest", "latest"]:
                target = (min if mode == "earliest" else max)(record["date"] for record in chosen)
                chosen = [record for record in chosen if record["date"] == target]
            elif mode != "exactly_one":
                raise PipelineError("Unsupported selection")
            if len(chosen) != 1:
                raise CandidateRejected("ambiguous_same_day")
        gold.update(record["evidence_id"] for record in chosen)
        if contract["validity_conditions"]["distinct_endpoints"]:
            for record in chosen:
                endpoints[(record["ticker"], record["firm"])].append(record)
    changes = []
    for reports in endpoints.values():
        if len(reports) != 2 or reports[0]["evidence_id"] == reports[1]["evidence_id"]:
            raise CandidateRejected("endpoints_not_distinct")
        reports.sort(key=lambda record: record["date"])
        earlier, later = (Fraction(decimal_value(report["currentPriceTarget"])) for report in reports)
        changes.append((later - earlier, earlier))  # percent change = 100 * delta / base, with base > 0
    if contract["validity_conditions"]["comparison"]["reject_equal_changes"] and (
            len(changes) != 2 or changes[0][0] * changes[1][1] == changes[1][0] * changes[0][1]):
        raise CandidateRejected("tied_comparison")
    expected = contract["expected_gold_count"]
    require(expected is None or len(gold) == expected, "incorrect_gold_count")
    return gold


def golden_conditions_sql(contract: dict) -> str:
    """Documentation over a logical relation, not an executed database query."""
    def literal(value):
        return "'" + value.replace("'", "''") + "'" if isinstance(value, str) else str(value)
    statements = []
    for branch in contract["branches"]:
        filters = [contract["cutoff_filter"]] + branch["entity_filters"] + branch["time_filters"]
        terms = [f'{item["field"]} {item["operator"]} {literal(item["value"])}' for item in filters]
        terms.extend(f'({item["expression"]}) {item["operator"]} {item["value"]}' for item in branch["value_filters"])
        statement = "SELECT evidence_id FROM prefiltered_reports WHERE " + " AND ".join(terms)
        mode = branch["selection"]["mode"]
        if mode in ["earliest", "latest"]:
            order = "ASC" if mode == "earliest" else "DESC"
            statement += f" QUALIFY DENSE_RANK() OVER (PARTITION BY ticker, firm ORDER BY date {order}) = 1"
        if mode != "all_matches":
            statement += " /* REQUIRE EXACTLY ONE ROW; REJECT TIES */"
        statements.append("(" + statement + ")")
    return " UNION ".join(statements)


def private_answer(records: list[dict], template_id: str, gold: set[str]) -> dict:
    chosen = sorted((record for record in records if record["evidence_id"] in gold),
                    key=lambda record: (record["ticker"], record["firm"], record["date"]))
    spec = TEMPLATES[template_id]
    kind = spec["kind"]
    if kind == "lookup":
        report = chosen[0]
        prior, current = report["priorPriceTarget"], report["currentPriceTarget"]
        targets = {"priorPriceTarget": decimal_text(decimal_value(prior)),
                   "currentPriceTarget": decimal_text(decimal_value(current))}
        if template_id == "L1_revision_size":
            return dict(targets, revision_pct=decimal_text(percent_change(prior, current)))
        return dict(targets, stance=stance(prior, current))
    if kind == "filter":
        firms = sorted({record["firm"] for record in chosen})
        return {"qualifying_report_count": len(gold), "qualifying_firm_count": len(firms), "qualifying_firms": firms}
    if kind == "latest":
        if spec["groups"] == "firms":
            targets = {record["firm"]: Fraction(decimal_value(record["currentPriceTarget"])) for record in chosen}
            high, low = max(targets.values()), min(targets.values())
            leaders = [firm for firm, value in targets.items() if value == high]
            return {"prevailing_targets": [{"firm": record["firm"], "date": record["date"],
                                            "currentPriceTarget": decimal_text(decimal_value(record["currentPriceTarget"]))}
                                           for record in chosen],
                    "disagreement_pct": decimal_text(100 * (high - low) / low),
                    "more_bullish_firm": leaders[0] if len(leaders) == 1 else None}
        revisions = {record["ticker"]: percent_change(record["priorPriceTarget"], record["currentPriceTarget"])
                     for record in chosen}
        best = max(revisions.values())
        leaders = [ticker for ticker, value in revisions.items() if value == best]
        return {"latest_revisions": [{"ticker": record["ticker"], "date": record["date"],
                                      "priorPriceTarget": decimal_text(decimal_value(record["priorPriceTarget"])),
                                      "currentPriceTarget": decimal_text(decimal_value(record["currentPriceTarget"])),
                                      "revision_pct": decimal_text(revisions[record["ticker"]])} for record in chosen],
                "more_favourable_ticker": leaders[0] if len(leaders) == 1 else None}
    groups = defaultdict(list)
    for record in chosen:
        groups[record["firm"]].append(record)
    revisions, changes = {}, {}
    for firm, (earlier, later) in groups.items():
        changes[firm] = percent_change(earlier["currentPriceTarget"], later["currentPriceTarget"])
        revisions[firm] = {"earlier_date": earlier["date"], "later_date": later["date"],
                           "earlier_target": decimal_text(decimal_value(earlier["currentPriceTarget"])),
                           "later_target": decimal_text(decimal_value(later["currentPriceTarget"])),
                           "change_dollars": decimal_text(decimal_value(later["currentPriceTarget"])
                                                          - decimal_value(earlier["currentPriceTarget"])),
                           "change_pct": decimal_text(changes[firm]),
                           "stance": stance(earlier["currentPriceTarget"], later["currentPriceTarget"])}
    answer = {"revisions": revisions}
    if spec["level"] == 5:
        answer["more_bullish_firm"] = max(changes, key=changes.get)
    return answer


def question_text(template_id: str, params: dict) -> str:
    ticker, firms, cutoff = params["tickers"][0], params["firms"], params["cutoff"]
    spec = TEMPLATES[template_id]
    kind, level = spec["kind"], spec["level"]
    if template_id == "L1_revision_size":
        body = (f'By what percentage did {firms[0]} revise its {ticker} price target in its report dated {params["date"]}? '
                f"Measure the revision against the target it replaced: {REVISION_FORMULA}. "
                "Select the one report matching this ticker, firm and date.")
    elif template_id == "L1_revision_stance":
        body = (f'Did {firms[0]} raise, cut or maintain its {ticker} price target in its report dated {params["date"]}, '
                "and to what level? Compare currentPriceTarget with priorPriceTarget. "
                "Select the one report matching this ticker, firm and date.")
    elif kind == "filter":
        threshold = params["threshold"]
        if spec["direction"] == "raise":
            body = (f'Which analysts materially raised their {ticker} price targets between {params["start"]} and '
                    f'{params["end"]}, including both dates? Count a report as a material raise when it lifts the target '
                    f"by at least {threshold}% of the target it replaced: 100 * (currentPriceTarget - priorPriceTarget) "
                    f">= {threshold} * priorPriceTarget. Select every qualifying report, from any firm.")
        else:
            body = (f'Which analysts materially cut their {ticker} price targets between {params["start"]} and '
                    f'{params["end"]}, including both dates? Count a report as a material cut when it lowers the target '
                    f"by at least {threshold}% of the target it replaced: 100 * (priorPriceTarget - currentPriceTarget) "
                    f">= {threshold} * priorPriceTarget. Select every qualifying report, from any firm.")
    elif template_id == "L3_analyst_disagreement":
        body = (f"How far apart are {firms[0]} and {firms[1]} on {ticker}? Use each firm's prevailing view: its most recent "
                f"report dated on or before {cutoff}. Measure the disagreement as 100 * (higher currentPriceTarget / lower "
                "currentPriceTarget - 1). Select the two prevailing reports, one per firm.")
    elif template_id == "L3_relative_conviction":
        body = (f'{firms[0]} covers both {params["tickers"][0]} and {params["tickers"][1]}. In its most recent report on '
                f"each stock dated on or before {cutoff}, on which stock did it revise its price target more favourably, "
                f"measured as {REVISION_FORMULA}? Select the two reports, one per ticker.")
    else:
        if kind == "boundary":
            boundary = params["boundary"]
            reports = (f"its prevailing target going into {boundary} (its most recent report dated before {boundary}) "
                       f"with the first target it published from {boundary} to {cutoff}, including both dates")
        else:
            reports = (f'its first report with its last report dated from {params["start"]} to {params["end"]}, '
                       "including both dates")
        if level == 4:
            subject = (f"How did {firms[0]}'s view on {ticker} change across {params['boundary']}?" if kind == "boundary"
                       else f"How far did {firms[0]}'s {ticker} price target drift between {params['start']} and {params['end']}?")
            body = f"{subject} Compare {reports}, measuring the revision as {CHANGE_FORMULA}. Select both reports."
        else:
            subject = (f"Across {params['boundary']}, which firm turned more bullish on {ticker}: {firms[0]} or {firms[1]}?"
                       if kind == "boundary" else
                       f"Between {params['start']} and {params['end']}, whose {ticker} price target drifted more bullishly: "
                       f"{firms[0]} or {firms[1]}?")
            body = (f"{subject} For EACH firm, compare {reports} (four reports in total), measuring the revision as "
                    f"{CHANGE_FORMULA}. A smaller percentage cut counts as more bullish. "
                    "Return reports for both firms, not only the winner.")
    return finalize_question(body, cutoff, RULES)


def natural_neighborhood(history: list[dict], gold: set[str], radius: int) -> list[dict]:
    gold_days = [date.fromisoformat(record["date"]).toordinal() for record in history if record["evidence_id"] in gold]
    return [record for record in history if any(abs(date.fromisoformat(record["date"]).toordinal() - day) <= radius for day in gold_days)]


def context_problem(context, template_id, params, gold) -> str | None:
    ids = [record["evidence_id"] for record in context]
    if len(ids) != len(set(ids)):
        return "duplicate_ids"
    if any(record["date"] > params["cutoff"] for record in context):
        return "future_evidence"
    if not gold or not set(gold) < set(ids):
        return "missing_gold_or_distractor"
    try:
        if resolve_gold(context, template_id, params) != set(gold):
            return "context_gold_mismatch"
    except CandidateRejected as error:
        return str(error)
    return None


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
class Benchmark:
    def __init__(self, evidence: list[dict], audit: dict, ciks: dict, args):
        self.evidence, self.audit, self.ciks, self.args = evidence, audit, ciks, args
        self.snapshot = stable_hash(sorted(record["evidence_id"] for record in evidence))
        self.by_ticker, self.tickers_by_firm = defaultdict(list), defaultdict(set)
        for record in evidence:
            self.by_ticker[record["ticker"]].append(record)
            self.tickers_by_firm[record["firm"]].add(record["ticker"])
        self.tickers = sorted(self.by_ticker)

    def source_history(self, params: dict) -> list[dict]:
        return [record for ticker in params["tickers"] for record in self.by_ticker[ticker] if record["date"] <= params["cutoff"]]

    def proposal(self, template_id: str, cutoff: str, key: list) -> dict:
        """Proposal parameters; every choice is a hash of (key, purpose), never a random draw."""
        ticker = stable_pick(self.tickers, *key, "ticker")
        rows = [record for record in self.by_ticker[ticker] if record["date"] <= cutoff]
        if not rows:
            raise CandidateRejected("no_ticker_history")
        anchor = stable_pick(rows, *key, "anchor")
        groups = defaultdict(list)
        for record in rows:
            groups[record["firm"]].append(record)
        firms = sorted(groups)
        params = {"tickers": [ticker], "firms": [stable_pick(firms, *key, "firm")], "cutoff": cutoff}
        spec = TEMPLATES[template_id]
        if spec["kind"] == "lookup":
            params.update(firms=[anchor["firm"]], date=anchor["date"])
        elif spec["kind"] == "filter":
            days = stable_pick(QUESTION_WINDOW_DAYS, *key, "window")
            params.update(start=(date.fromisoformat(anchor["date"]) - timedelta(days=days)).isoformat(), end=anchor["date"],
                          threshold=stable_pick(PERCENT_THRESHOLDS, *key, "threshold"))
        elif spec["kind"] == "latest":
            if spec["groups"] == "tickers":
                firm = params["firms"][0]
                alternatives = [symbol for symbol in sorted(self.tickers_by_firm[firm]) if symbol != ticker
                                and any(record["firm"] == firm and record["date"] <= cutoff for record in self.by_ticker[symbol])]
                if not alternatives:
                    raise CandidateRejected("no_second_ticker")
                params["tickers"].append(stable_pick(alternatives, *key, "second_ticker"))
            else:
                if len(firms) < 2:
                    raise CandidateRejected("no_second_firm")
                params["firms"] = stable_sample(firms, 2, *key, "firms")
        else:
            if spec["kind"] == "boundary":
                params["boundary"] = anchor["date"]
                eligible = [firm for firm in firms if any(record["date"] < params["boundary"] for record in groups[firm])
                            and any(record["date"] >= params["boundary"] for record in groups[firm])]
            else:
                days = stable_pick(QUESTION_WINDOW_DAYS, *key, "window")
                params.update(start=(date.fromisoformat(anchor["date"]) - timedelta(days=days)).isoformat(), end=anchor["date"])
                eligible = [firm for firm in firms
                            if len({record["date"] for record in groups[firm] if params["start"] <= record["date"] <= params["end"]}) >= 2]
            needed = 2 if spec["level"] == 5 else 1
            if len(eligible) < needed:
                raise CandidateRejected("insufficient_temporal_coverage")
            params["firms"] = stable_sample(eligible, needed, *key, "firms")
        return params

    def generate(self, audit_log: AuditLog, sink: ExampleSink) -> None:
        """Every valid question at every natural context size goes to sink, one base question at a time."""
        args = self.args
        first = date.fromisoformat(self.audit["earliest"]).toordinal()
        last = date.fromisoformat(self.audit["latest"]).toordinal()
        for level in LEVELS:
            templates = [name for name, spec in TEMPLATES.items() if spec["level"] == level]
            seen_effective = set()
            for attempt in range(args.max_candidates_per_level):
                if attempt and attempt % 10000 == 0:
                    LOG.info("L%d: %d candidates; %d examples", level, attempt, sink.level_total(level))
                template_id = templates[attempt % len(templates)]
                key = [DOMAIN, template_id, attempt]
                cutoff = date.fromordinal(first + stable_index(last - first + 1, *key, "cutoff")).isoformat()
                try:
                    params = self.proposal(template_id, cutoff, key)
                    history = self.source_history(params)
                    gold = resolve_gold(history, template_id, params)
                    if not gold:
                        raise CandidateRejected("no_gold")
                except CandidateRejected as error:
                    audit_log.count(level, template_id, str(error))
                    continue
                identity = {key: value for key, value in params.items() if key != "cutoff"}
                identity["firms"], identity["tickers"] = sorted(identity["firms"]), sorted(identity["tickers"])
                effective = stable_hash([template_id, identity, sorted(gold)])
                if effective in seen_effective:
                    audit_log.count(level, template_id, "duplicate_effective_question")
                    continue
                seen_effective.add(effective)
                base_id = base_identifier(DOMAIN, self.snapshot, template_id, [identity, sorted(gold)])
                neighborhoods, seen_contexts, survivors = [], set(), []
                for radius in args.radii:
                    rows = natural_neighborhood(history, gold, radius)
                    outcome = {"radius_days": radius, "context_size": len(rows)}
                    neighborhoods.append(outcome)
                    signature = tuple(sorted(record["evidence_id"] for record in rows))
                    if signature in seen_contexts:
                        outcome["reason"] = "duplicate_neighborhood"
                        continue
                    seen_contexts.add(signature)
                    if len(rows) > args.max_context_size:
                        outcome["reason"] = "context_too_large"
                        continue
                    problem = context_problem(rows, template_id, params, gold)
                    if problem:
                        outcome["reason"] = problem
                        continue
                    outcome["reason"] = "accepted"
                    survivors.append((radius, rows))
                if not survivors:
                    audit_log.outcome(level, template_id, attempt, neighborhoods, cutoff=cutoff, base_id=base_id)
                    continue
                contract = golden_conditions(template_id, params)
                require(evaluate_golden_conditions(history, contract) == gold, "Source gold resolvers disagree")
                answer = private_answer(history, template_id, gold)
                sql = golden_conditions_sql(contract)
                entity_ciks = sorted({self.ciks[ticker] for ticker in params["tickers"]})
                family = []
                for radius, rows in survivors:
                    size = len(rows)
                    require(evaluate_golden_conditions(rows, contract) == gold, "Context gold resolvers disagree")
                    shuffled = stable_order(copy.deepcopy(rows), lambda record: [base_id, radius, record["evidence_id"]])
                    distractors = [record for record in rows if record["evidence_id"] not in gold]
                    family.append(make_example(
                        example_id=f"{base_id}_{size}", base_id=base_id, domain=DOMAIN, difficulty=level,
                        template_id=template_id, entity_ciks=entity_ciks,
                        question=question_text(template_id, params), cutoff=cutoff, context_size=size,
                        gold_count=len(gold), gold_fraction=len(gold) / size, adjacency_radius_days=radius,
                        evidence_list=shuffled, golden_evidence_ids=sorted(gold),
                        distractor_ids=sorted(record["evidence_id"] for record in distractors),
                        parameters=copy.deepcopy(params), golden_conditions=copy.deepcopy(contract),
                        private_answer=copy.deepcopy(answer), snapshot_hash=self.snapshot,
                        diagnostics={"source_history_count": len(history),
                                     "same_firm_distractors": sum(record["firm"] in params["firms"] for record in distractors),
                                     "golden_conditions_sql_like": sql}))
                sink.add_family(family)
                audit_log.add(level, template_id, attempt, "accepted", cutoff=cutoff, base_id=base_id,
                              parameters=params, neighborhoods=neighborhoods)
            LOG.info("L%d final: %d examples", level, sink.level_total(level))

    def verify_example(self, row: dict) -> None:
        verify_common_example(row, SCHEMA)
        params, template = row["parameters"], row["template_id"]
        require(template in TEMPLATES and row["difficulty"] == TEMPLATES[template]["level"], "Template mismatch")
        require(row["cutoff"] == params["cutoff"], "Cutoff mismatch")
        require(row["question"] == question_text(template, params), "Question mismatch")
        contract = golden_conditions(template, params)
        require(row["golden_conditions"] == contract, "Contract mismatch")
        require(row["diagnostics"]["golden_conditions_sql_like"] == golden_conditions_sql(contract), "Contract rendering mismatch")
        gold, records = set(row["golden_evidence_ids"]), row["evidence_list"]
        history = self.source_history(params)
        require(resolve_gold(history, template, params) == evaluate_golden_conditions(history, contract) == gold, "Source gold mismatch")
        require(resolve_gold(records, template, params) == evaluate_golden_conditions(records, contract) == gold, "Context gold mismatch")
        require(context_problem(records, template, params, gold) is None, "Context filter failed")
        require({record["evidence_id"] for record in records}
                == {record["evidence_id"] for record in natural_neighborhood(history, gold, row["adjacency_radius_days"])},
                "Natural neighborhood changed")
        require(row["private_answer"] == private_answer(history, template, gold), "Private answer mismatch")
        require(row["snapshot_hash"] == self.snapshot, "Snapshot mismatch")
        require(row["entity_ciks"] == sorted({self.ciks[ticker] for ticker in params["tickers"]}), "Entity CIKs mismatch")

    def verify_all(self, examples: list[dict]) -> None:
        require(len({example["example_id"] for example in examples}) == len(examples), "Duplicate example IDs")
        families = FamilyChecker()
        for example in examples:
            self.verify_example(example)
            families.add(example, SCHEMA)
        families.verify()


POLICIES = {
    "proposal": "Proposal n of a template derives its cutoff, ticker, anchor report, firms, window and threshold from "
                "SHA-256 of (template, n); temporal templates choose only among firms with the required date coverage; "
                "templates alternate within each difficulty. No random numbers are used.",
    "cutoff": "Hash-derived calendar day between the earliest and latest evidence dates (spread evenly over the range).",
    "neighborhood": "All prefiltered reports of the question's tickers dated within radius days of a gold report and on or before the cutoff.",
    "deduplication": "Duplicate effective questions (same template, parameters except cutoff, and gold) are rejected.",
    "stopping": "No quotas: every valid question is kept at every distinct natural context size up to "
                "max_context_size; each difficulty stops after --max-candidates-per-level proposals.",
    "context_size": "Neighborhoods larger than max_context_size are rejected (context_too_large), never trimmed.",
    "revision_measure": "Revisions and comparisons are percentages of the target being replaced, so they compare "
                        "across stocks and firms regardless of share price.",
}
LIMITATIONS = [
    "Latest/earliest refer to prefiltered complete-target reports.",
    "Report dates are not verified availability dates; firm aliases are not merged; targets are not split-adjusted.",
    "Temporal-coverage proposals introduce selection bias; context sizes follow the data, so their distribution is uneven.",
    "Template proportions are not forced to be equal.",
    "Context variants of one base question are not independent; size comparisons must use matched bases.",
    "Gold-centered adjacency may reveal proximity cues; method neutrality is not guaranteed.",
    "Universe membership is as recorded by build_universe.py; Yahoo coverage is not guaranteed complete.",
]


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------
def fixture_record(evidence_id, day, firm="A", current=120.0, prior=100.0, ticker="TEST"):
    return dict(evidence_id=evidence_id, date=f"2020-01-{day:02d}", ticker=ticker, firm=firm,
                currentPriceTarget=current, priorPriceTarget=prior)


def synthetic_raw(count: int = 3000) -> list[dict]:
    rng, rows = DeterministicStream("broker-self-test-raw"), []
    firms, tickers = ["Alpha", "Beta", "Gamma", "Delta"], [f"T{index}" for index in range(1, 9)]
    for index in range(count):
        ticker = rng.choice(tickers)
        prior = float(rng.randrange(50, 150))
        rows.append({"GradeDate": f"2020-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:00:00+00:00",
                     "ticker": ticker, "cik": f"{int(ticker[1:]):010d}", "Firm": rng.choice(firms),
                     "currentPriceTarget": prior + rng.choice([-20, -10, -5, 0, 5, 10, 25]), "priorPriceTarget": prior})
    rows.append({"GradeDate": "2020-01-01T00:00:00+00:00", "ticker": "T1", "cik": f"{1:010d}", "Firm": "A",
                 "currentPriceTarget": None, "priorPriceTarget": 10.0})
    return rows


def run_self_tests() -> None:
    tests = 0
    params = dict(tickers=["TEST"], firms=["A"], cutoff="2020-01-31", date="2020-01-01", start="2020-01-01",
                  end="2020-01-31", boundary="2020-01-15", threshold=10)
    rows = [fixture_record("a1", 1, current=100), fixture_record("a2", 15, current=120), fixture_record("a3", 31, current=140),
            fixture_record("b1", 1, firm="B", current=100), fixture_record("b2", 15, firm="B", current=110),
            fixture_record("b3", 31, firm="B", current=120), fixture_record("o1", 31, ticker="OTHER", current=200)]

    def check(template, data, settings, expected=None, error=None):
        nonlocal tests
        for resolver in [resolve_gold, lambda data, template, settings: evaluate_golden_conditions(data, golden_conditions(template, settings))]:
            try:
                actual = resolver(data, template, settings)
            except CandidateRejected as caught:
                require(str(caught) == error, f"{template}: {caught} != {error}")
            else:
                require(error is None and actual == set(expected), f"Wrong answer: {template}")
            tests += 1

    check("L1_revision_size", rows, params, ["a1"])
    check("L1_revision_stance", rows, params, ["a1"])
    check("L2_material_raises", rows, params, ["a2", "a3", "b2", "b3"])
    check("L2_material_cuts", [fixture_record("cut", 1, current=90), fixture_record("small", 2, current=91)], params, ["cut"])
    check("L3_analyst_disagreement", rows, dict(params, firms=["A", "B"]), ["a3", "b3"])
    check("L3_relative_conviction", rows, dict(params, tickers=["TEST", "OTHER"]), ["a3", "o1"])
    check("L4_reaction_across_date", rows, params, ["a1", "a2"])
    check("L4_drift_over_window", rows, params, ["a1", "a3"])
    check("L5_stronger_reaction", rows, dict(params, firms=["A", "B"]), ["a1", "a2", "b1", "b2"])
    check("L5_stronger_drift", rows, dict(params, firms=["A", "B"]), ["a1", "a3", "b1", "b3"])
    check("L1_revision_size", rows + [fixture_record("tie", 1)], params, error="ambiguous_same_day")
    check("L4_drift_over_window", [rows[0]], params, error="endpoints_not_distinct")
    check("L4_reaction_across_date", [rows[1]], params, error="missing_endpoint")
    check("L3_analyst_disagreement", rows, dict(params, cutoff="2020-01-15", firms=["A", "B"]), ["a2", "b2"])
    tied = [fixture_record("a1", 1, current=100), fixture_record("a2", 15, current=120),
            fixture_record("b1", 1, firm="B", current=200), fixture_record("b2", 15, firm="B", current=240)]
    check("L5_stronger_reaction", tied, dict(params, firms=["A", "B"]), error="tied_comparison")
    dollar_tie = [fixture_record("a1", 1, current=100), fixture_record("a2", 15, current=120),
                  fixture_record("b1", 1, firm="B", current=200), fixture_record("b2", 15, firm="B", current=220)]
    check("L5_stronger_reaction", dollar_tie, dict(params, firms=["A", "B"]), ["a1", "a2", "b1", "b2"])  # +20% beats +10%
    answer = private_answer(rows, "L5_stronger_reaction", {"a1", "a2", "b1", "b2"})
    require(answer["more_bullish_firm"] == "A" and answer["revisions"]["A"]["change_pct"] == "20"
            and answer["revisions"]["B"]["change_pct"] == "10" and answer["revisions"]["A"]["change_dollars"] == "20",
            "Wrong L5 answer")
    require(private_answer(rows, "L1_revision_size", {"a2"}) == {"priorPriceTarget": "100", "currentPriceTarget": "120",
                                                                 "revision_pct": "20"}, "Wrong L1 revision answer")
    require(private_answer(rows, "L1_revision_stance", {"a1"})["stance"] == "maintained", "Wrong L1 stance answer")
    disagreement = private_answer(rows, "L3_analyst_disagreement", {"a3", "b3"})
    require(disagreement["disagreement_pct"] == decimal_text(Fraction(100 * 20, 120)) and disagreement["more_bullish_firm"] == "A",
            "Wrong L3 disagreement answer")
    conviction = private_answer(rows, "L3_relative_conviction", {"a3", "o1"})
    require(conviction["more_favourable_ticker"] == "OTHER", "Wrong L3 conviction answer")
    neighbors = [fixture_record("gold", 8), fixture_record("left", 1), fixture_record("right", 15), fixture_record("outside", 16)]
    require({row["evidence_id"] for row in natural_neighborhood(neighbors, {"gold"}, 7)} == {"gold", "left", "right"}, "Radius boundaries changed")
    raw = [{"GradeDate": f"2020-01-01T{hour}:00:00+00:00", "ticker": "TEST", "cik": "0000000001", "Firm": "A",
            "currentPriceTarget": 120, "priorPriceTarget": 100, "Action": action} for hour, action in [("01", "up"), ("23", "down")]]
    clean, audit, _ = prepare_evidence(raw + [dict(raw[0], currentPriceTarget=bad) for bad in (None, 0, float("inf"), True)], 12)
    require(len(clean) == 1 and audit["projected_duplicate_rows"] == 1 and audit["excluded_target_rows"] == 4, "Prefilter changed")
    require(set(clean[0]) == {field["name"] for field in SCHEMA["fields"]}, "Projection fields changed")
    require(utc_day("2020-01-01T23:30:00-05:00") == "2020-01-02", "UTC date conversion failed")
    rng, randomized = DeterministicStream("broker-self-test-resolvers"), 0
    for case in range(100):
        records = [fixture_record(f"case{case}_{index}", rng.randint(1, 28), firm=rng.choice(["A", "B", "C"]),
                                  current=rng.choice([80., 100., 120.]), prior=rng.choice([90., 100.]),
                                  ticker=rng.choice(["TEST", "OTHER"])) for index in range(rng.randint(10, 50))]
        for template, spec in TEMPLATES.items():
            settings = dict(params, tickers=["TEST", "OTHER"] if spec.get("groups") == "tickers" else ["TEST"],
                            firms=["A", "B"] if spec.get("groups") == "firms" or spec["level"] == 5 else ["A"],
                            cutoff="2020-01-28", end="2020-01-28")
            contract = json.loads(json.dumps(golden_conditions(template, settings)))
            outcomes = []
            for resolver in [lambda: resolve_gold(records, template, settings), lambda: evaluate_golden_conditions(records, contract)]:
                try:
                    outcomes.append(("gold", resolver()))
                except CandidateRejected as error:
                    outcomes.append(("error", str(error)))
            require(outcomes[0] == outcomes[1] or outcomes[0][0] == outcomes[1][0] == "error", "Resolvers disagree")
            randomized += 1
    contract = golden_conditions("L2_material_raises", params)
    records = [fixture_record("small", 1, current=110), fixture_record("large", 2, current=120)]
    require(evaluate_golden_conditions(records, contract) == {"small", "large"}, "Threshold boundary failed")
    contract["branches"][0]["value_filters"][0]["value"] = 20
    require(evaluate_golden_conditions(records, contract) == {"large"}, "Contract value mutation ignored")
    contract["branches"][0]["time_filters"][1]["value"] = "2020-01-01"
    require(evaluate_golden_conditions(records, contract) == set(), "Contract date mutation ignored")
    # End-to-end mini generation through the shared conventions.
    evidence, audit, ciks = prepare_evidence(synthetic_raw(), 12)
    args = argparse.Namespace(radii=[0, 7, 14, 30, 60, 90, 180, 365, 730], max_candidates_per_level=40, max_context_size=60)
    engine = Benchmark(evidence, audit, ciks, args)
    runs = []
    for _ in range(2):  # two identical runs must give identical examples (no randomness)
        examples = []
        with tempfile.TemporaryDirectory() as directory:
            audit_log = AuditLog(Path(directory) / "audit.parquet")
            try:
                engine.generate(audit_log, ExampleSink(SCHEMA, engine.verify_example, examples.append,
                                                       max_context_size=args.max_context_size))
            finally:
                audit_log.close()
        runs.append(examples)
    require(stable_hash(runs[0]) == stable_hash(runs[1]), "Generation is not reproducible")
    examples = runs[0]
    by_level = Counter(example["difficulty"] for example in examples)
    require(all(by_level[level] for level in LEVELS), f"Mini generation missed a level: {dict(by_level)}")
    require({example["template_id"] for example in examples} == set(TEMPLATES), "Mini generation missed a template")
    engine.verify_all(examples)
    require(max(example["context_size"] for example in examples) <= args.max_context_size, "max_context_size ignored")
    self_test_filter(LOG)
    LOG.info("Broker generator self-test passed: %d contract checks, %d generated-case checks, %d mini examples %s",
             tests, randomized, len(examples), dict(sorted(by_level.items())))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_generator_arguments(parser, input_default=DEFAULT_PATHS["broker_revisions"],
                            output_default=DEFAULT_PATHS["broker_benchmark"], max_candidates=400000)
    args = parser.parse_args()
    setup_logging(args.log_level)
    if args.self_test:
        run_self_tests()
        return 0
    with quiet(LOG):  # preflight: rule checks are cheap insurance before an hours-long generation
        run_self_tests()
    LOG.info("Preflight self-test passed")
    validate_generator_args(parser, args)
    check_parquet_support()
    source_path, output = args.input.resolve(), args.output.resolve()
    filtered = filtered_path_for(output)
    require(source_path not in {output, audit_path_for(output), metadata_path_for(output), filtered, metadata_path_for(filtered)},
            "Input and outputs must differ")
    with exclusive_lock(output):
        check_output(output, args.overwrite)
        check_output(filtered, args.overwrite)
        with open_raw_input(source_path, "broker_revisions", args.allow_partial, LOG) as reader:
            evidence, source_audit, ciks = prepare_evidence(reader, args.id_width)
            source = reference(reader)
        LOG.info("Source audit: %s", json.dumps(source_audit, sort_keys=True))
        engine = Benchmark(evidence, source_audit, ciks, args)
        audit = AuditLog(audit_path_for(output))
        writer = ParquetSpoolWriter(output, BENCHMARK_CODEC)
        try:
            sink = ExampleSink(SCHEMA, engine.verify_example, writer.add, max_context_size=args.max_context_size)
            engine.generate(audit, sink)
            require(sink.total, "No valid questions generated")
            config = generator_config(args, question_window_days=list(QUESTION_WINDOW_DAYS),
                                      percent_thresholds=list(PERCENT_THRESHOLDS),
                                      templates={name: spec["level"] for name, spec in TEMPLATES.items()})
            metadata = benchmark_metadata(domain=DOMAIN, script=__file__, generator_version=GENERATOR_VERSION, config=config,
                                          sink=sink, source=source, source_audit=source_audit,
                                          snapshot_hash=engine.snapshot, output=output, limitations=LIMITATIONS,
                                          policies=dict(POLICIES, source_prefilter=SOURCE_POLICY))
            code = publish_benchmark(output=output, audit=audit, examples=writer, metadata=metadata,
                                     check=lambda example: verify_common_example(example, SCHEMA, args.max_context_size),
                                     logger=LOG)
        finally:
            writer.close()
            audit.close()
        # The full benchmark is published first; the balanced subset is filtered from that file.
        filter_benchmark(source=output, output=filtered, options=filter_options(args), script=__file__, logger=LOG)
        return code


if __name__ == "__main__":
    run_main(main, LOG)

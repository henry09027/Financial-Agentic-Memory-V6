#!/usr/bin/env python3
"""Step 2a: generate the EDGAR evidence-retrieval benchmark (rule-based; pyarrow for Parquet output).

    python generate_edgar_benchmark.py
    python generate_edgar_benchmark.py --overwrite
    python generate_edgar_benchmark.py --self-test

Input : artifacts/raw/edgar_facts.json (download_edgar.py; must be status=complete
        unless --allow-partial).
Output: artifacts/benchmarks/edgar.parquet                   (all examples, schema fam-benchmark-v3)
        artifacts/benchmarks/edgar.audit.parquet             (logged candidates)
        artifacts/benchmarks/edgar.metadata.parquet          (run information for both files)
        artifacts/benchmarks/edgar.filtered.parquet          (balanced subset of edgar.parquet)
        artifacts/benchmarks/edgar.filtered.metadata.parquet (its run information)

No quotas: every candidate that yields a valid question is kept, at every natural context
size its neighborhoods produce, up to --max-context-size records (default 60). Natural,
gold-centered neighborhoods are NEVER padded or trimmed; larger ones are rejected.
After the full benchmark is written, a balanced subset is filtered from it: --filter-per-size
examples (default 10) per difficulty x context size, for sizes --filter-min-size to
--filter-max-size (default 5 to 50) every --filter-size-step (default 1). Re-filter later
without regenerating: python filter_benchmark.py --input artifacts/benchmarks/edgar.parquet

Scope: the 50 metric families (53 us-gaap concepts) configured in download_edgar.py.

Proposals: every structural candidate is enumerated exactly once (no random sampling),
interleaved round-robin across series in a fixed hash order, so early output comes from many
different series. An exact pre-screen first drops candidates that the cheap checks would
certainly reject (most EDGAR series are never revised, so most L1-L4 candidates cannot pass);
--max-candidates-per-level then counts only candidates that can pass, so a capped run spends its
whole budget on usable questions. No rule changes: an uncapped run accepts the same questions.
0 (default) means no cap. Early rejections are only counted in the audit; candidates that
resolve gold are logged in detail. Same input, same output.

Templates
  L1_accession_lookup     value reported in a named filing
  L2_revision_threshold   consecutive-filing revisions above a percentage threshold
  L3_latest_two_periods   latest reported values for two periods of one concept
  L4_filing_boundary      change across a filing-date boundary
  L5_annual_vintages      did later filings change annual YoY growth (revenue) or
                          direction (other items)? Both values of each calculation come
                          from the same accession. Unchanged controls are included.

Conventions shared with generate_broker_benchmark.py (see pipeline_common.py): example
schema, base/example IDs, sorted gold/distractor lists,
decimal-string answers, question ending (cutoff + answer instruction), gold-contract-v2,
family/nesting checks, audit sidecar, exit codes. Send a retriever ONLY
pipeline_common.retriever_payload(example, schema).

Limitations: current snapshot, not point-in-time API availability; observed changes are
not necessarily formal restatements; exact concepts are not merged; capital expenditure
covers PP&E cash payments only; neighborhoods are biased; context variants of one base
question are not independent.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from array import array
from fractions import Fraction
import re

from download_edgar import CONCEPTS
from pipeline_common import (BENCHMARK_CODEC, check_parquet_support, filter_benchmark, filter_options, filtered_path_for,
                             self_test_filter, DEFAULT_PATHS, EDGAR_EVIDENCE_SCHEMA as SCHEMA, GOLD_CONTRACT_VERSION, LEVELS,
                             AuditLog, CandidateRejected, DeterministicStream, ExampleSink, FamilyChecker, ParquetSpoolWriter,
                             PipelineError, add_generator_arguments, quiet, audit_path_for, base_identifier,
                             benchmark_metadata, check_output, decimal_text, exclusive_lock, finalize_question,
                             generator_config, get_logger, make_example, metadata_path_for, open_raw_input,
                             publish_benchmark, reference, require, run_main, setup_logging, stable_hash, stable_index,
                             stable_order, stable_pick, short_id, validate_generator_args, verify_common_example)

LOG = get_logger("generate_edgar_benchmark")
DOMAIN = "edgar"
GENERATOR_VERSION = "edgar-generator-v4"
KEY = ("cik", "taxonomy", "concept", "unit", "start", "end")
FORMS = ("10-K", "10-K/A", "10-Q", "10-Q/A")
ANNUAL = ("10-K", "10-K/A")
TEMPLATES = {1: "L1_accession_lookup", 2: "L2_revision_threshold", 3: "L3_latest_two_periods",
             4: "L4_filing_boundary", 5: "L5_annual_vintages"}
RULES = ("Order filing versions by filed date; start and end identify measured periods. "
         "Use only the supplied evidence; do not assume historical API availability.")
EVIDENCE_COPY = [field["name"] for field in SCHEMA["fields"] if field["name"] != "evidence_id"]


def series(row: dict) -> tuple:
    return tuple(row[field] for field in KEY)


def number(row: dict) -> Fraction:
    value = row["val"]
    if isinstance(value, bool) or value is None:
        raise ValueError("Missing or non-numeric value")
    parsed = Decimal(str(value))
    if not parsed.is_finite():
        raise ValueError("Nonfinite value")
    return Fraction(parsed)


def direction(value: Fraction) -> str:
    return "increase" if value > 0 else ("decrease" if value < 0 else "unchanged")


class Dataset:
    def __init__(self, records, id_width: int):
        self.audit = Counter()
        groups, proposals = defaultdict(dict), defaultdict(dict)
        conflicts, registry = set(), {}
        self.entities: dict[str, dict] = {}
        for row in records:
            self.audit["input_rows"] += 1
            if not isinstance(row, dict):
                raise PipelineError("Every source record must be an object")
            concept = row.get("concept")
            if row.get("taxonomy") != "us-gaap" or concept not in CONCEPTS:
                self.audit["outside_scope"] += 1
                continue
            item, unit = CONCEPTS[concept]
            if row.get("unit") != unit:
                self.audit["wrong_unit"] += 1
                continue
            try:
                cik = str(row["cik"])
                if not re.fullmatch(r"[0-9]{10}", cik) or int(cik) == 0:
                    raise ValueError("Bad CIK")
                accession = row["accn"]
                if not isinstance(accession, str) or not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
                    raise ValueError("Bad accession")
                start, end, filed = (date.fromisoformat(row[field]) for field in ("start", "end", "filed"))
                if not start <= end <= filed:
                    raise ValueError("Invalid dates")
                if not isinstance(row.get("ticker"), str) or not row["ticker"]:
                    raise ValueError("Missing ticker")
                canonical = {"cik": cik, "ticker": row["ticker"], "entity_name": row.get("entity_name") or row["ticker"],
                             "taxonomy": "us-gaap", "concept": concept, "item": item,
                             "label": row.get("label") if isinstance(row.get("label"), str) and row.get("label") else None,
                             "unit": unit, "start": start.isoformat(), "end": end.isoformat(), "val": row.get("val"),
                             "accn": accession, "form": row.get("form"), "filed": filed.isoformat(),
                             "source_url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
                                           f"{accession.replace('-', '')}/{accession}-index.html"}
                key = series(canonical)
                # Index identities before numeric and form quality filtering.
                proposals[key][(canonical["filed"], accession)] = (canonical["filed"], accession)
                number(canonical)
                if canonical["form"] not in FORMS:
                    raise ValueError("Unsupported form")
            except (KeyError, ValueError, TypeError, InvalidOperation):
                self.audit["invalid_rows"] += 1
                continue
            self.entities.setdefault(cik, {"cik": cik, "ticker": canonical["ticker"], "name": canonical["entity_name"]})
            if accession in groups[key]:
                prior = groups[key][accession]
                if any(prior[field] != canonical[field] for field in ("val", "filed", "form")):
                    conflicts.add(key)
                self.audit["duplicate_accession_rows"] += 1
                continue
            full_hash = stable_hash(canonical)
            canonical["evidence_id"] = short_id("e_", full_hash, registry, id_width)
            groups[key][accession] = canonical
        self.histories = {}
        for key, rows in groups.items():
            history = sorted(rows.values(), key=lambda record: (record["filed"], record["accn"]))
            if key in conflicts or len({record["filed"] for record in history}) != len(history):
                self.audit["ambiguous_series"] += 1
                continue
            self.histories[key] = history
        require(self.histories, "No eligible evidence remains after filtering")
        self.proposals = {key: sorted(values) for key, values in proposals.items()}
        self.peers, self.groups = defaultdict(list), defaultdict(list)
        for key in sorted(self.proposals):
            self.peers[key[:4]].append(key)
        for key, history in self.histories.items():
            self.groups[(key[0], CONCEPTS[key[2]][0])].extend(history)
        self.days = {}
        for group, rows in self.groups.items():
            rows.sort(key=lambda record: (record["filed"], record["evidence_id"]))
            self.days[group] = [date.fromisoformat(record["filed"]).toordinal() for record in rows]
        # Pre-screen facts. revised_from[key]: filed date from which the series shows two distinct values.
        # transitions[key]: (later filed date, earlier value, later value) for consecutive versions that differ
        # from a nonzero baseline. Only revised series get entries, so memory stays small.
        self.revised_from, self.transitions = {}, {}
        for key, history in self.histories.items():
            values = [number(row) for row in history]
            first_change = next((index for index, value in enumerate(values) if value != values[0]), None)
            if first_change is not None:
                self.revised_from[key] = history[first_change]["filed"]
                self.transitions[key] = [(later["filed"], before, after) for later, before, after
                                         in zip(history[1:], values, values[1:]) if before != 0 and after != before]
        self.revised_groups = {key[:4] for key in self.revised_from}
        self.audit.update(eligible_series=len(self.histories), eligible_records=sum(map(len, self.histories.values())),
                          revised_series=len(self.revised_from))
        self.snapshot = stable_hash(sorted(registry.values()))


def annual_pair(older, newer) -> bool:
    if older[:4] != newer[:4]:
        return False
    old_start, old_end, new_start, new_end = map(date.fromisoformat, (older[4], older[5], newer[4], newer[5]))
    old_days, new_days = (old_end - old_start).days + 1, (new_end - new_start).days + 1
    return (350 <= old_days <= 378 and 350 <= new_days <= 378 and abs(old_days - new_days) <= 7
            and (new_start - old_end).days == 1 and 350 <= (new_end - old_end).days <= 378)


def choose(records: list[dict], mode: str) -> dict:
    if not records:
        raise CandidateRejected("missing_endpoint")
    if mode != "exact":
        day = (min if mode == "first" else max)(row["filed"] for row in records)
        records = [row for row in records if row["filed"] == day]
    if len(records) != 1:
        raise CandidateRejected("ambiguous_endpoint")
    return records[0]


def vintage_answer(first, last, item) -> dict:
    old_first, new_first = map(number, first)
    old_last, new_last = map(number, last)
    initial_delta, latest_delta = new_first - old_first, new_last - old_last
    answer = dict(initial_accession=first[0]["accn"], latest_accession=last[0]["accn"],
                  initial_yoy_change=decimal_text(initial_delta), latest_yoy_change=decimal_text(latest_delta),
                  initial_direction=direction(initial_delta), latest_direction=direction(latest_delta),
                  direction_changed=direction(initial_delta) != direction(latest_delta),
                  values_revised=old_first != old_last or new_first != new_last)
    if item == "revenue":
        if old_first <= 0 or old_last <= 0:
            raise CandidateRejected("nonpositive_revenue_baseline")
        initial_growth, latest_growth = 100 * initial_delta / old_first, 100 * latest_delta / old_last
        answer.update(initial_growth_pct=decimal_text(initial_growth), latest_growth_pct=decimal_text(latest_growth),
                      growth_change_percentage_points=decimal_text(latest_growth - initial_growth),
                      growth_revision=direction(latest_growth - initial_growth))
    return answer


def resolve(records: list[dict], level: int, params: dict) -> tuple[set, dict]:
    keys = [tuple(key) for key in params["series"]]
    histories = [sorted((row for row in records if series(row) == key and row["filed"] <= params["cutoff"]),
                        key=lambda row: row["filed"]) for key in keys]
    chosen = []
    if level == 1:
        chosen = [choose([row for row in histories[0] if row["accn"] == params["accession"]], "exact")]
        answer = {"value": decimal_text(number(chosen[0]))}
    elif level == 2:
        transitions = []
        for earlier, later in zip(histories[0], histories[0][1:]):
            baseline = number(earlier)
            if (later["filed"] >= params["window_start"] and baseline != 0
                    and 100 * abs(number(later) - baseline) >= params["threshold"] * abs(baseline)):
                chosen.extend((earlier, later))
                transitions.append([earlier["evidence_id"], later["evidence_id"]])
        answer = {"qualifying_transitions": transitions}
    elif level == 3:
        chosen = [choose(history, "last") for history in histories]
        answer = {"values": [decimal_text(number(row)) for row in chosen]}
    elif level == 4:
        first = choose([row for row in histories[0] if row["filed"] < params["boundary"]], "last")
        last = choose([row for row in histories[0] if row["filed"] >= params["boundary"]], "first")
        delta = number(last) - number(first)
        if delta == 0:
            raise CandidateRejected("unchanged_endpoints")
        chosen = [first, last]
        answer = {"change": decimal_text(delta)}
    elif level == 5:
        if len(keys) != 2 or not annual_pair(*keys):
            raise CandidateRejected("incomparable_annual_periods")
        vintages = defaultdict(lambda: defaultdict(list))
        for history in histories:
            for row in history:
                if row["form"] in ANNUAL:
                    vintages[row["accn"]][series(row)].append(row)
        pairs = []
        for periods in vintages.values():
            if not all(key in periods for key in keys):
                continue
            if any(len(periods[key]) != 1 for key in keys):
                raise CandidateRejected("ambiguous_vintage")
            pair = [periods[key][0] for key in keys]
            if pair[0]["filed"] != pair[1]["filed"]:
                raise CandidateRejected("inconsistent_filing_date")
            pairs.append(pair)
        pairs.sort(key=lambda pair: pair[0]["filed"])
        if len(pairs) < 2:
            raise CandidateRejected("need_two_shared_vintages")
        if len({pair[0]["filed"] for pair in pairs}) != len(pairs):
            raise CandidateRejected("ambiguous_vintage")
        chosen = pairs[0] + pairs[-1]
        answer = vintage_answer(pairs[0], pairs[-1], CONCEPTS[keys[0][2]][0])
    else:
        raise PipelineError("Unsupported level")
    if not chosen:
        raise CandidateRejected("empty_gold")
    return {row["evidence_id"] for row in chosen}, answer


def contract(level: int, params: dict) -> dict:
    return {"version": GOLD_CONTRACT_VERSION, "domain": DOMAIN, "template_id": TEMPLATES[level], "difficulty": level,
            "parameters": params, "cutoff_filter": {"field": "filed", "operator": "<=", "value": params["cutoff"]},
            "temporal_order": "filed", "tie_policy": "reject", "combine": "UNION_DISTINCT",
            "rule": {1: "exact_accession", 2: "consecutive_absolute_percent_threshold", 3: "latest_each_period",
                     4: "latest_before_and_earliest_on_or_after_boundary",
                     5: "earliest_and_latest_annual_accessions_containing_both_periods"}[level]}


def evaluate_contract(records: list[dict], specification: dict) -> set:
    """Independent selection implementation; never calls resolve()."""
    require(specification["version"] == GOLD_CONTRACT_VERSION and specification["combine"] == "UNION_DISTINCT",
            "Unsupported gold contract")
    params, level = specification["parameters"], specification["difficulty"]
    cutoff = specification["cutoff_filter"]["value"]
    keys = [tuple(key) for key in params["series"]]
    buckets = {key: [] for key in keys}
    for row in records:
        if series(row) in buckets and row["filed"] <= cutoff:
            buckets[series(row)].append(row)
    if level == 5:
        if len(keys) != 2 or not annual_pair(*keys):
            raise CandidateRejected("incomparable_annual_periods")
        maps = []
        for key in keys:
            mapping = defaultdict(list)
            for row in buckets[key]:
                if row["form"] in ANNUAL:
                    mapping[row["accn"]].append(row)
            maps.append(mapping)
        ordered = []
        for accession in set(maps[0]).intersection(maps[1]):
            if any(len(mapping[accession]) != 1 for mapping in maps):
                raise CandidateRejected("ambiguous_vintage")
            if maps[0][accession][0]["filed"] != maps[1][accession][0]["filed"]:
                raise CandidateRejected("inconsistent_filing_date")
            ordered.append((maps[0][accession][0]["filed"], accession))
        if len(ordered) < 2 or len({day for day, _ in ordered}) != len(ordered):
            raise CandidateRejected("missing_or_ambiguous_vintages")
        ordered.sort()
        endpoints = [ordered[0][1], ordered[-1][1]]
        if CONCEPTS[keys[0][2]][0] == "revenue" and any(number(maps[0][accession][0]) <= 0 for accession in endpoints):
            raise CandidateRejected("nonpositive_revenue_baseline")
        return {mapping[accession][0]["evidence_id"] for mapping in maps for accession in endpoints}
    selected = set()
    for key in keys:
        rows = sorted(buckets[key], key=lambda row: row["filed"])
        if level == 2:
            for index in range(1, len(rows)):
                prior, current = rows[index - 1:index + 1]
                old = number(prior)
                if current["filed"] >= params["window_start"] and old != 0:
                    if abs(number(current) - old) / abs(old) >= Fraction(params["threshold"], 100):
                        selected.update((prior["evidence_id"], current["evidence_id"]))
            continue
        if level == 1:
            branches = [[row for row in rows if row["accn"] == params["accession"]]]
        elif level == 3:
            branches = [[row for row in rows if rows and row["filed"] == rows[-1]["filed"]]]
        else:
            before = [row for row in rows if row["filed"] < params["boundary"]]
            after = [row for row in rows if row["filed"] >= params["boundary"]]
            branches = [[row for row in before if row["filed"] == before[-1]["filed"]],
                        [row for row in after if row["filed"] == after[0]["filed"]]]
        for branch in branches:
            if len(branch) != 1:
                raise CandidateRejected("missing_or_ambiguous_endpoint")
            selected.add(branch[0]["evidence_id"])
    return selected


def question(level: int, params: dict) -> str:
    key, entity = params["series"][0], params["entity"]
    metric = CONCEPTS[key[2]][0].replace("_", " ")
    identity = f"{entity['name']} (ticker {entity['ticker']}, CIK {entity['cik']}), {key[1]}:{key[2]} ({key[3]})"
    period = f"{key[4]} through {key[5]}"
    if level == 1:
        text = f"For {identity}, what {metric} value appears in accession {params['accession']} for period {period}? Select that one observation."
    elif level == 2:
        text = (f"For {identity}, period {period}, which consecutive-filing revisions changed the value by at least {params['threshold']}% in absolute terms? "
                f"The later filing must be dated {params['window_start']} through {params['cutoff']}, inclusive. "
                "Use 100 * abs(new-old)/abs(old), excluding zero baselines. Return both observations for every qualifying revision; its predecessor may predate the window.")
    elif level == 3:
        other = params["series"][1]
        text = (f"For {identity}, what are the latest reported {metric} values for periods {period} and {other[4]} through {other[5]}? "
                "Return one latest observation per period.")
    elif level == 4:
        text = (f"For {identity}, period {period}, how did the reported value change across {params['boundary']}? "
                "Select the last filing before that date and the first filing on or after it. Calculate later minus earlier. Return both observations.")
    else:
        other = params["series"][1]
        if metric == "revenue":
            task = ("Did later filings raise, lower, or leave unchanged reported year-over-year revenue growth? "
                    "For each filing version calculate 100 * (current-year revenue / prior-year revenue - 1), then compare latest minus initial in percentage points.")
        else:
            task = (f"Did later filings change whether year-over-year {metric} increased, decreased, or stayed unchanged? "
                    "Compare current minus prior-year value within each filing version, then compare the two directions. "
                    "Increase means numerically higher, not necessarily better economic performance.")
        text = (f"{task} For {identity}, compare annual periods {period} (prior year) and {other[4]} through {other[5]} (current year). "
                "Use the earliest eligible annual filing containing BOTH periods and the latest such filing. "
                "Both values within each calculation must come from the SAME accession. Return all four supporting observations, even if the conclusion is unchanged.")
    return finalize_question(text, params["cutoff"], RULES)


L2_WINDOWS_DAYS = (90, 365, 730)
L2_THRESHOLDS_PCT = (1, 5, 10, 20)


def annual_units(dataset: Dataset) -> list[tuple]:
    """(older, newer, cutoffs): adjacent annual periods and every shared-accession filing day except the first."""
    starts = defaultdict(list)
    for key in dataset.proposals:
        starts[(key[:4], key[4])].append(key)
    units = []
    for older in sorted(dataset.proposals):
        following = (date.fromisoformat(older[5]) + timedelta(days=1)).isoformat()
        for newer in sorted(starts[(older[:4], following)]):
            if not annual_pair(older, newer):
                continue
            prior = {accession: day for day, accession in dataset.proposals[older]}
            common = sorted({day for day, accession in dataset.proposals[newer] if prior.get(accession) == day})
            if len(common) > 1:
                units.append((older, newer, common[1:]))
    return units


def candidate_count(dataset: Dataset, level: int, unit) -> int:
    """Number of structural candidates one series (or annual pair) contributes at a level."""
    if level == 5:
        return len(unit[2])
    filings = len(dataset.proposals[unit])
    if level == 1:
        return filings
    if level == 2:
        return filings * len(L2_WINDOWS_DAYS) * len(L2_THRESHOLDS_PCT)
    if level == 3:
        return filings if len(dataset.peers[unit[:4]]) > 1 else 0
    return filings * (filings - 1) // 2  # L4: boundary at filing b >= 1, cutoff at any filing c >= b


def candidate(dataset: Dataset, level: int, unit, index: int) -> tuple[str, dict]:
    """Decode the index-th structural candidate of one unit (deterministic, no sampling)."""
    if level == 5:
        older, newer, cutoffs = unit
        return CONCEPTS[older[2]][0], dict(entity=dataset.entities.get(older[0]), series=[list(older), list(newer)],
                                           cutoff=cutoffs[index])
    key, history = unit, dataset.proposals[unit]
    item, entity = CONCEPTS[key[2]][0], dataset.entities.get(key[0])
    if level == 4:
        boundary = 1
        while index >= len(history) - boundary:
            index -= len(history) - boundary
            boundary += 1
        return item, dict(entity=entity, series=[list(key)], cutoff=history[boundary + index][0],
                          boundary=history[boundary][0])
    filing = index % len(history)
    day, accession = history[filing]
    params = dict(entity=entity, series=[list(key)], cutoff=day)
    if level == 1:
        params["accession"] = accession
    elif level == 2:
        combination = index // len(history)
        window = L2_WINDOWS_DAYS[combination // len(L2_THRESHOLDS_PCT)]
        params.update(window_start=(date.fromisoformat(day) - timedelta(days=window)).isoformat(),
                      threshold=L2_THRESHOLDS_PCT[combination % len(L2_THRESHOLDS_PCT)])
    else:  # L3: pair the period with a hash-chosen period among the company's other periods of the same concept/unit
        peers = [other for other in dataset.peers[key[:4]] if other != key]
        peer = stable_pick(peers, DOMAIN, level, "peer", list(key), index)
        params["series"] = sorted([list(key), list(peer)])
    return item, params


def can_pass(dataset: Dataset, level: int, params: dict) -> bool:
    """Exact pre-screen of the cheap rejections in screen(): False means screen() would certainly reject.

    It reproduces invalid_or_ambiguous_series, missing_endpoint, unchanged_endpoints, empty_gold and
    no_observed_revision_as_of_cutoff from precomputed series facts. L5 is not pre-screened (it does
    not require a revision and almost every L5 candidate passes). The self-test checks, candidate by
    candidate, that can_pass() == "screen() does not raise".
    """
    if level == 5:
        return True
    keys = [tuple(key) for key in params["series"]]
    if params["entity"] is None or any(key not in dataset.histories for key in keys):
        return False
    cutoff = params["cutoff"]
    if not any(dataset.revised_from.get(key, "9999-12-31") <= cutoff for key in keys):
        return False
    histories = [[row for row in dataset.histories[key] if row["filed"] <= cutoff] for key in keys]
    if level == 1:
        return any(row["accn"] == params["accession"] for row in histories[0])
    if level == 2:
        return any(params["window_start"] <= later <= cutoff and 100 * abs(after - before) >= params["threshold"] * abs(before)
                   for later, before, after in dataset.transitions[keys[0]])
    if level == 3:
        return all(histories)
    before = [row for row in histories[0] if row["filed"] < params["boundary"]]
    after = [row for row in histories[0] if row["filed"] >= params["boundary"]]
    return bool(before and after) and number(before[-1]) != number(after[0])


def structural_candidates(dataset: Dataset, level: int, unit) -> list[int]:
    """Indices of the unit's structural candidates that pass the pre-screen."""
    count = candidate_count(dataset, level, unit)
    if level == 5:
        return list(range(count))
    if level == 3 and unit not in dataset.revised_from and unit[:4] not in dataset.revised_groups:
        return []  # neither this period nor any peer period of the same concept was ever revised
    if level != 3 and unit not in dataset.revised_from:
        return []  # L1, L2 and L4 ask about this one series, which was never revised
    return [index for index in range(count) if can_pass(dataset, level, candidate(dataset, level, unit, index)[1])]


def candidates(dataset: Dataset, level: int, args, audit: AuditLog | None = None):
    """Enumerate every structural candidate that can pass the pre-screen exactly once, interleaved across units.

    Units (series for L1-L4, annual period pairs for L5) are put in a fixed hash order. Round r
    yields the unit's (offset_u + r) mod n_u-th passing candidate for every unit with more than r of
    them, where offset_u is a hash-derived per-unit rotation. Early output therefore comes from many
    different series instead of exhausting one series before moving to the next.
    --max-candidates-per-level caps the number of passing candidates tried (0 = no cap).
    """
    def label(unit):
        return [list(unit[0]), list(unit[1])] if level == 5 else list(unit)

    units = stable_order(annual_units(dataset) if level == 5 else sorted(dataset.proposals),
                         lambda unit: [DOMAIN, level, "units", label(unit)])
    active, structural = [], 0
    for unit in units:
        structural += candidate_count(dataset, level, unit)
        indices = array("I", structural_candidates(dataset, level, unit))
        if indices:
            active.append((unit, indices, stable_index(len(indices), DOMAIN, level, "offset", label(unit))))
    passing = sum(len(indices) for _, indices, _ in active)
    LOG.info("L%d: %d structural candidates; %d pass the pre-screen, from %d units", level, structural, passing, len(active))
    if audit is not None:
        audit.skip(level, TEMPLATES[level], "prescreened_out", structural - passing)
    produced, round_index = 0, 0
    while active:
        remaining = []
        for unit, indices, offset in active:
            if args.max_candidates_per_level and produced >= args.max_candidates_per_level:
                return
            produced += 1
            yield candidate(dataset, level, unit, indices[(offset + round_index) % len(indices)])
            if len(indices) > round_index + 1:
                remaining.append((unit, indices, offset))
        active, round_index = remaining, round_index + 1


def neighborhood_span(dataset: Dataset, group, gold_days, cutoff: int, radius: int) -> tuple[int, list]:
    """Size and merged index intervals of the natural neighborhood, without materializing it."""
    days = dataset.days[group]
    intervals = sorted((bisect_left(days, day - radius), min(bisect_right(days, day + radius), bisect_right(days, cutoff)))
                       for day in gold_days)
    merged = []
    for start, end in intervals:
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged), merged


def neighborhood(dataset: Dataset, group, gold_days, cutoff: int, radius: int) -> list[dict]:
    _, merged = neighborhood_span(dataset, group, gold_days, cutoff, radius)
    return [row for start, end in merged for row in dataset.groups[group][start:end]]


def screen(dataset: Dataset, level: int, params: dict) -> tuple[list[dict], set, dict, dict]:
    """The cheap checks before any neighborhood is built; raises CandidateRejected. Returns (full, gold, answer, spec)."""
    keys = [tuple(key) for key in params["series"]]
    if params["entity"] is None or any(key not in dataset.histories for key in keys):
        raise CandidateRejected("invalid_or_ambiguous_series")
    full = [row for key in keys for row in dataset.histories[key]]
    gold, answer = resolve(full, level, params)
    if level != 5 and not any(len({number(row) for row in dataset.histories[key] if row["filed"] <= params["cutoff"]}) > 1
                              for key in keys):
        raise CandidateRejected("no_observed_revision_as_of_cutoff")
    specification = contract(level, params)
    require(evaluate_contract(full, specification) == gold, "Independent source gold mismatch")
    return full, gold, answer, specification


def generate(dataset: Dataset, args, audit: AuditLog, sink: ExampleSink) -> None:
    """Every valid question at every natural context size goes to sink, one base question at a time."""
    for level in LEVELS:
        template_id = TEMPLATES[level]
        seen_effective = set()
        for attempt, (item, params) in enumerate(candidates(dataset, level, args, audit)):
            if attempt and attempt % 10000 == 0:
                LOG.info("L%d: %d candidates; %d examples", level, attempt, sink.level_total(level))
            keys = [tuple(key) for key in params["series"]]
            try:
                full, gold, answer, specification = screen(dataset, level, params)
            except CandidateRejected as error:
                audit.count(level, template_id, str(error))
                continue
            identity = {key: value for key, value in params.items() if key != "cutoff"}
            effective = stable_hash([template_id, identity, sorted(gold)])
            if effective in seen_effective:
                audit.count(level, template_id, "duplicate_effective_question")
                continue
            seen_effective.add(effective)
            base = base_identifier(DOMAIN, dataset.snapshot, template_id, [identity, sorted(gold)])
            group = (keys[0][0], item)
            cutoff = date.fromisoformat(params["cutoff"]).toordinal()
            gold_days = {date.fromisoformat(row["filed"]).toordinal() for row in full if row["evidence_id"] in gold}
            history_count = sum(row["filed"] <= params["cutoff"] for row in dataset.groups[group])
            neighborhoods, sizes_seen, family = [], set(), []
            for radius in args.radii:
                size, merged = neighborhood_span(dataset, group, gold_days, cutoff, radius)
                outcome = {"radius_days": radius, "context_size": size}
                neighborhoods.append(outcome)
                if size in sizes_seen:
                    outcome["reason"] = "duplicate_neighborhood"
                    continue
                sizes_seen.add(size)
                if size > args.max_context_size:
                    outcome["reason"] = "context_too_large"
                    continue
                context = [row for start, end in merged for row in dataset.groups[group][start:end]]
                ids = {row["evidence_id"] for row in context}
                if len(ids) != size or not gold < ids:
                    outcome["reason"] = "missing_gold_or_distractor"
                    continue
                try:
                    if resolve(context, level, params) != (gold, answer) or evaluate_contract(context, specification) != gold:
                        raise CandidateRejected("context_gold_mismatch")
                except CandidateRejected as error:
                    outcome["reason"] = str(error)
                    continue
                outcome["reason"] = "accepted"
                shuffled = stable_order(context, lambda row: [base, radius, row["evidence_id"]])
                family.append(make_example(
                    example_id=f"{base}_{size}", base_id=base, domain=DOMAIN, difficulty=level, template_id=template_id,
                    entity_ciks=[keys[0][0]], question=question(level, params), cutoff=params["cutoff"],
                    context_size=size, gold_count=len(gold), gold_fraction=len(gold) / size, adjacency_radius_days=radius,
                    evidence_list=shuffled, golden_evidence_ids=sorted(gold), distractor_ids=sorted(ids - gold),
                    parameters=params, golden_conditions=specification, private_answer=answer,
                    snapshot_hash=dataset.snapshot,
                    diagnostics={"item": item, "source_history_count": history_count,
                                 "same_series_distractors": sum(series(row) in keys and row["evidence_id"] not in gold
                                                                for row in context)}))
            sink.add_family(family)
            audit.outcome(level, template_id, attempt, neighborhoods, base_id=base)
        LOG.info("L%d final: %d examples", level, sink.level_total(level))


def verify_example(example: dict, dataset: Dataset) -> None:
    verify_common_example(example, SCHEMA)
    level, params = example["difficulty"], example["parameters"]
    require(example["template_id"] == TEMPLATES[level], "Template mismatch")
    rows, gold = example["evidence_list"], set(example["golden_evidence_ids"])
    full = [row for key in params["series"] for row in dataset.histories[tuple(key)]]
    for collection in (full, rows):
        require(resolve(collection, level, params) == (gold, example["private_answer"]), "Gold/answer disagreement")
        require(evaluate_contract(collection, example["golden_conditions"]) == gold, "Independent gold disagreement")
    require(example["golden_conditions"] == contract(level, params), "Gold contract mismatch")
    days = {date.fromisoformat(row["filed"]).toordinal() for row in full if row["evidence_id"] in gold}
    expected = neighborhood(dataset, (params["series"][0][0], example["diagnostics"]["item"]), days,
                            date.fromisoformat(params["cutoff"]).toordinal(), example["adjacency_radius_days"])
    require({row["evidence_id"] for row in expected} == {row["evidence_id"] for row in rows},
            "Context is not the complete natural neighborhood")
    require(question(level, params) == example["question"], "Question/parameters mismatch")
    require(example["snapshot_hash"] == dataset.snapshot, "Snapshot mismatch")


def verify_all(examples: list[dict], dataset: Dataset) -> None:
    require(len({example["example_id"] for example in examples}) == len(examples), "Duplicate example IDs")
    families = FamilyChecker()
    for example in examples:
        verify_example(example, dataset)
        families.add(example, SCHEMA)
    families.verify()


POLICIES = {
    "prescreen": "Before enumeration, candidates that the cheap checks would certainly reject are dropped: series never "
                 "revised as of the cutoff (L1-L4), a missing filing or endpoint, unchanged L4 endpoints, and L2 windows "
                 "with no qualifying revision. The self-test proves the pre-screen equals those checks candidate by "
                 "candidate, so no question that could pass is lost; the candidate cap counts only candidates that pass.",
    "proposal": "Exhaustive deterministic enumeration of structural candidates (no random sampling). L1: every filing of "
                "every series; L2: every filing x window (90/365/730 days) x threshold (1/5/10/20%); L3: every filing "
                "paired with a hash-chosen peer period; L4: every boundary filing (after the first) x every cutoff filing "
                "on or after it; L5: every adjacent annual pair x every shared-accession filing day after the first. "
                "Units are put in a fixed hash order and interleaved round-robin so output comes from many series. "
                "--max-candidates-per-level 0 (default) means no cap.",
    "cutoff": "A filing date from the proposed series history.",
    "neighborhood": "All evidence of the same company and metric item filed within radius days of a gold filing and on or before the cutoff.",
    "deduplication": "Duplicate effective questions (same template, parameters except cutoff, and gold) are rejected.",
    "stopping": "No quotas: every valid question is kept at every distinct natural context size up to "
                "max_context_size; generation ends when every candidate has been tried (or the optional per-level cap "
                "is reached).",
    "context_size": "Neighborhoods larger than max_context_size are rejected (context_too_large), never trimmed.",
    "ordering": "No random numbers; candidate order, peer choice and evidence order are SHA-256 derived from the data.",
}
LIMITATIONS = [
    "Current snapshot, not point-in-time historical API availability.",
    "Changes may reflect splits, recasts or errors, not formal restatements.",
    "Exact XBRL concepts are not merged; capital expenditure covers PP&E cash payments only.",
    "Families differ in coverage: financial-sector concepts exist only for banks/insurers, so family mix is uneven.",
    "Natural neighborhoods introduce selection bias; context sizes follow the data, so their distribution is uneven.",
    "Context variants of one base question are not independent; unchanged L5 controls are included.",
    "Universe membership is as recorded by build_universe.py, not historical index membership.",
]


def synthetic_records() -> list[dict]:
    """Small deterministic Company Facts history with revisions, comparatives and amendments."""
    rng, records = DeterministicStream("edgar-self-test"), []
    for company in range(1, 7):
        cik, ticker = f"{company:010d}", f"T{company}"
        for concept, unit, scale in [("Revenues", "USD", 1000), ("NetIncomeLoss", "USD", 100), ("EarningsPerShareDiluted", "USD/shares", 1)]:
            values = {}
            for year in range(2012, 2024):
                values[year] = scale * (10 + year - 2012 + rng.choice([0, 1, 2]))
                quarters = [(f"{year}-01-01", f"{year}-03-31"), (f"{year}-04-01", f"{year}-06-30"), (f"{year}-07-01", f"{year}-09-30")]
                for index, (start, end) in enumerate(quarters):
                    accession = f"{cik}-{year % 100:02d}-{100 + index:06d}"
                    filed = (date.fromisoformat(end) + timedelta(days=40)).isoformat()
                    value = values[year] // 4 + (rng.choice([0, 0, 1]) * scale)
                    records.append(dict(cik=cik, ticker=ticker, entity_name=f"Company {company}", taxonomy="us-gaap", concept=concept,
                                        label=concept, unit=unit, start=start, end=end, val=value, accn=accession, form="10-Q", filed=filed))
                    if year > 2012:  # prior-year comparative quarter, sometimes revised
                        prior = (date.fromisoformat(start).replace(year=year - 1).isoformat(), date.fromisoformat(end).replace(year=year - 1).isoformat())
                        records.append(dict(cik=cik, ticker=ticker, entity_name=f"Company {company}", taxonomy="us-gaap", concept=concept,
                                            label=concept, unit=unit, start=prior[0], end=prior[1], val=value - rng.choice([0, scale]),
                                            accn=accession, form="10-Q", filed=filed))
                accession = f"{cik}-{(year + 1) % 100:02d}-{1:06d}"
                filed = f"{year + 1}-02-{10 + company:02d}"
                for period_year, value in [(year, values[year]), (year - 1, values.get(year - 1))]:
                    if value is None:
                        continue
                    revised = value + (scale if rng.chance(0.4) and period_year < year else 0)
                    records.append(dict(cik=cik, ticker=ticker, entity_name=f"Company {company}", taxonomy="us-gaap", concept=concept,
                                        label=concept, unit=unit, start=f"{period_year}-01-01", end=f"{period_year}-12-31", val=revised,
                                        accn=accession, form="10-K", filed=filed))
                if year > 2012 and rng.chance(0.5):  # amendment restating both years of the annual report
                    for period_year, bump in [(year, 2 * scale), (year - 1, rng.choice([0, scale]))]:
                        records.append(dict(cik=cik, ticker=ticker, entity_name=f"Company {company}", taxonomy="us-gaap",
                                            concept=concept, label=concept, unit=unit, start=f"{period_year}-01-01",
                                            end=f"{period_year}-12-31", val=values[period_year] + bump,
                                            accn=f"{cik}-{(year + 1) % 100:02d}-{2:06d}", form="10-K/A",
                                            filed=f"{year + 1}-06-{10 + company:02d}"))
    records.append({"taxonomy": "ifrs", "concept": "Revenues"})
    return records


def self_test() -> None:
    dataset = Dataset(synthetic_records(), 12)
    require(dataset.audit["outside_scope"] == 1 and dataset.histories, "Dataset filtering failed")
    args = argparse.Namespace(radii=[0, 7, 14, 30, 60, 90, 180, 365, 730], max_candidates_per_level=0, max_context_size=20)
    require(dataset.revised_from and dataset.audit["revised_series"] < dataset.audit["eligible_series"],
            "Self-test data needs revised and unrevised series")
    for level in LEVELS:
        # The pre-screen is exact: it keeps a structural candidate iff screen() would not reject it.
        units = annual_units(dataset) if level == 5 else list(dataset.proposals)
        expected, dropped = set(), 0
        for unit in units:
            for index in range(candidate_count(dataset, level, unit)):
                params = candidate(dataset, level, unit, index)[1]
                try:
                    screen(dataset, level, params)
                    passes = True
                except CandidateRejected:
                    passes = False
                kept = can_pass(dataset, level, params)
                require(kept or not passes, f"L{level} pre-screen dropped a passing candidate")
                require(level == 5 or kept == passes, f"L{level} pre-screen kept a failing candidate")
                if kept:
                    expected.add(stable_hash(params))
                else:
                    dropped += 1
        # The interleaved enumeration yields every pre-screened candidate exactly once.
        produced = [stable_hash(params) for _, params in candidates(dataset, level, args)]
        require(len(produced) == len(set(produced)) and set(produced) == expected,
                f"L{level} enumeration is not exhaustive and duplicate-free")
        require(level == 5 or dropped, f"L{level} pre-screen removed nothing from the self-test data")
    capped = argparse.Namespace(**dict(vars(args), max_candidates_per_level=7))
    require(sum(1 for _ in candidates(dataset, 1, capped)) == 7, "Candidate cap ignored")
    require([stable_hash(params) for _, params in candidates(dataset, 3, capped)]
            == [stable_hash(params) for _, params in candidates(dataset, 3, capped)], "Candidate order is not reproducible")
    import tempfile
    from pathlib import Path
    sample = argparse.Namespace(**dict(vars(args), max_candidates_per_level=300))
    with tempfile.TemporaryDirectory() as directory:
        audit = AuditLog(Path(directory) / "audit.parquet")
        examples = []
        try:
            generate(dataset, sample, audit, ExampleSink(SCHEMA, lambda example: verify_example(example, dataset), examples.append,
                                                         max_context_size=sample.max_context_size))
        finally:
            audit.close()
    by_level = Counter(example["difficulty"] for example in examples)
    require(all(by_level[level] > 0 for level in LEVELS), f"Self-test did not exercise every level: {dict(by_level)}")
    verify_all(examples, dataset)
    require(max(example["context_size"] for example in examples) <= sample.max_context_size, "max_context_size ignored")
    require(audit.reasons.get("L2:L2_revision_threshold:accepted"), "Self-test exercised no accepted L2 candidate")
    self_test_filter(LOG)
    tampered = dict(examples[0], golden_evidence_ids=examples[0]["golden_evidence_ids"][:-1] or ["e_x"])
    try:
        verify_example(tampered, dataset)
    except (PipelineError, CandidateRejected):
        pass
    else:
        raise PipelineError("Tampered gold was not detected")
    require(decimal_text(Fraction(10, 4)) == "2.5", "Decimal rendering changed")
    LOG.info("EDGAR generator self-test passed: %d examples across levels %s", len(examples), dict(sorted(by_level.items())))


class Summary:
    """Streaming replacement for the former whole-list summaries: L5 answer mix, item mix and per-level diversity
    (how concentrated each level is: distinct companies, series and metric families behind its base questions)."""

    def __init__(self):
        self.answers, self.items = Counter(), Counter()
        self.levels = {level: {"examples": 0, "base_questions": set(), "companies": set(), "series": set(), "items": set()}
                       for level in LEVELS}

    def observe(self, example: dict) -> None:
        level, item = example["difficulty"], example["diagnostics"]["item"]
        if level == 5:
            self.answers["revised" if example["private_answer"]["values_revised"] else "unchanged"] += 1
        self.items[item] += 1
        report = self.levels[level]
        report["examples"] += 1
        report["base_questions"].add(example["base_id"])
        report["companies"].add(example["entity_ciks"][0])
        report["series"].add(tuple(map(tuple, example["parameters"]["series"])))
        report["items"].add(item)

    def metadata(self) -> dict:
        return {"answer_mix": {"L5": dict(sorted(self.answers.items()))}, "item_mix": dict(sorted(self.items.items())),
                "diversity": {f"L{level}": {key: value if isinstance(value, int) else len(value)
                                            for key, value in report.items()} for level, report in self.levels.items()}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_generator_arguments(parser, input_default=DEFAULT_PATHS["edgar_facts"],
                            output_default=DEFAULT_PATHS["edgar_benchmark"], max_candidates=0)
    args = parser.parse_args()
    setup_logging(args.log_level)
    if args.self_test:
        self_test()
        return 0
    with quiet(LOG):  # preflight: rule checks are cheap insurance before an hours-long generation
        self_test()
    LOG.info("Preflight self-test passed")
    validate_generator_args(parser, args, allow_unbounded=True)
    check_parquet_support()
    source_path, output = args.input.resolve(), args.output.resolve()
    filtered = filtered_path_for(output)
    require(source_path not in {output, audit_path_for(output), metadata_path_for(output), filtered, metadata_path_for(filtered)},
            "Input and outputs must differ")
    with exclusive_lock(output):
        check_output(output, args.overwrite)
        check_output(filtered, args.overwrite)
        with open_raw_input(source_path, "edgar_facts", args.allow_partial, LOG) as reader:
            dataset = Dataset(reader, args.id_width)
            source = reference(reader)
        LOG.info("Prepared %d eligible observations in %d series", dataset.audit["eligible_records"], dataset.audit["eligible_series"])
        audit = AuditLog(audit_path_for(output))
        writer = ParquetSpoolWriter(output, BENCHMARK_CODEC)
        try:
            summary = Summary()
            sink = ExampleSink(SCHEMA, lambda example: verify_example(example, dataset), writer.add, summary.observe,
                               max_context_size=args.max_context_size)
            generate(dataset, args, audit, sink)
            require(sink.total, "No valid questions generated")
            config = generator_config(args, templates=TEMPLATES)
            metadata = benchmark_metadata(domain=DOMAIN, script=__file__, generator_version=GENERATOR_VERSION, config=config,
                                          sink=sink, source=source, source_audit=dict(dataset.audit),
                                          snapshot_hash=dataset.snapshot, output=output, limitations=LIMITATIONS,
                                          policies=POLICIES)
            metadata.update(summary.metadata())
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

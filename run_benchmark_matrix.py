#!/usr/bin/env python3
"""Reproducible, resumable sweep over models x temperatures x replicates x benchmarks x methods.

    python run_benchmark_matrix.py --dry-run                       # print plan, write manifest only
    python run_benchmark_matrix.py --model all --smoke-test        # every official model, smoke sample
    python run_benchmark_matrix.py --models "Qwen3.5 (4B)" Qwen/Qwen3.5-9B --methods llm rag --temperatures 0 0.6
    python run_benchmark_matrix.py --summarize-only --sweep-dir artifacts/results/matrix/<name>   # [--include-partial]
    python run_benchmark_matrix.py --backend fake --inputs a.json --dry-run   # CPU harness check

Each cell runs one existing runner script as a child process (sys.executable + absolute script path,
argument list, never a shell) with its own unique --run-dir:

    <sweep-dir>/<model>/temp_<T>/rep<R>_seed<S>/<domain>/<method>/

Resumability: a cell whose run_metadata.json reports status "complete" is skipped; a cell with a
journal is restarted with --resume (the runner's fingerprint check rejects changed configuration).
The plan itself is fingerprinted in <sweep-dir>/manifest.json; reusing a sweep dir with a different
plan is refused unless --allow-plan-change.

Replicates and seeds:
  * temperature 0 (greedy) runs exactly ONE replicate: repeated greedy decodes are not independent
    trials, so they are never counted as such (--repeats is ignored for T=0).
  * temperature > 0 runs --repeats replicates with decoder seeds --seed + r (r = 0..repeats-1).
  * Example selection is held fixed across replicates by --split-seed, which the shared runner
    options now accept, so every runner normally receives it. Only for an older runner without it, the runner's single --seed also drives selection, so a
    sampled (--per-level/--smoke-test) sweep with replicate seeds != split seed is refused (use the
    full split, or a runner with --split-seed). The manifest records which mode was used.

Pooled summary (<sweep-dir>/sweep_summary.{json,csv}); per-run results stay in each run dir.
  One row per (model, temperature, domain, method, condition): accuracy (exact set match),
  strict_accuracy, precision, recall, f1 pooled over all scored rows of all replicates, with 95%
  percentile CIs from a cluster bootstrap. Sampling unit = base question (base_id; example_id when
  missing): each bootstrap draw resamples base questions with replacement and takes ALL of their rows
  (every context variant and every replicate seed), so seed-to-seed variation is nested within the
  question and repeated decodes never inflate the effective sample size. Conditions are read from
  the results, so any runner's condition names work.
  Runs whose run_metadata.json is not "complete" are excluded unless --include-partial; each row
  reports included/excluded partial runs. Latency mean/p95 come from per-request
  engine_latency_seconds (engine metrics or serial wall clock, never divided batch time).
Timing and cost (optional prices: --input-cost-per-million / --output-cost-per-million /
  --compute-cost-per-hour, forwarded to runners that accept them and applied in the summary):
  * timing_source "session_wall": run_metadata.json records whole-session wall time
    (session_wall_seconds / runtime_sessions[*].wall_seconds); it already contains generation and
    embedding work, so nothing else is added to it.
  * timing_source "generation_only": otherwise, batch generation wall time from summary.json, plus
    (RAG) rag_timing.json embedding load / document encode / query encode seconds, reported as
    separate fields and added to compute_seconds; audit-write seconds are reported but not costed.
  compute_seconds is the costed time; generation_wall_seconds and rag_* fields are never summed twice.
--summarize-only needs only --sweep-dir: it reads the existing manifest.json, not the original flags.
Unknown flags are forwarded only to the runners whose --help lists them (so RAG flags never reach
other methods); a flag no selected runner accepts is an error. Prefer --flag=value form.
Exit codes: 0 all cells complete (or dry run), 1 a cell failed, 130 interrupted (re-run to resume).
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
METHOD_SCRIPTS = {
    "llm": HERE / "run_llm_benchmark.py",
    "mcp": HERE / "run_mcp_benchmark.py",
    "rag": HERE / "run_rag_benchmark.py",
    "knowledge_graph_v3": HERE / "run_knowledge_graph_benchmark_v3.py",
}
DEFAULT_INPUTS = [ARTIFACTS / "benchmarks" / "broker.filtered10.parquet", ARTIFACTS / "benchmarks" / "edgar.filtered10.parquet"]
DEFAULT_TEMPERATURES = [0.0, 0.6, 0.8, 1.0]
METRICS = ("accuracy", "strict_accuracy", "precision", "recall", "f1")
CSV_METRIC_COLUMN = {"accuracy": "exact_match", "strict_accuracy": "strict_match",
                     "precision": "precision", "recall": "recall", "f1": "f1"}
COST_FLAGS = ("input_cost_per_million", "output_cost_per_million", "compute_cost_per_hour")
EXIT_OK, EXIT_ERROR, EXIT_INTERRUPTED = 0, 1, 130


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def official_models() -> dict[str, str]:
    """alias -> model ID from retrieval_common.MODEL_NAMES (empty when not defined yet)."""
    try:
        import retrieval_common
    except Exception:  # noqa: BLE001 - optional dependency of the planner
        return {}
    names = getattr(retrieval_common, "MODEL_NAMES", None) or {}
    if isinstance(names, dict):
        return {str(key): str(value) for key, value in names.items()}
    return {str(value): str(value) for value in names}


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "model"


def resolve_models(requested: list[str], registry: dict[str, str]) -> list[tuple[str, str]]:
    """Return unique (label, model_id). Accepts an alias, an official ID, any HF ID/local dir, or 'all'."""
    by_id = {value: key for key, value in registry.items()}
    lowered = {key.lower(): key for key in registry}
    out: list[tuple[str, str]] = []
    for item in requested:
        if item.lower() == "all":
            if not registry:
                raise SystemExit("--model all needs retrieval_common.MODEL_NAMES, which is not defined yet; "
                                 "pass explicit model IDs with --models")
            out.extend((alias, model) for alias, model in registry.items())
        elif item.lower() in lowered:
            alias = lowered[item.lower()]
            out.append((alias, registry[alias]))
        elif item in by_id:
            out.append((by_id[item], item))
        else:
            out.append((item, item))
    unique, seen = [], set()
    for label, model in out:
        if model not in seen:
            seen.add(model)
            unique.append((slug(label), model))
    labels = [label for label, _ in unique]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"Model labels collide after sanitizing: {labels}")
    return unique


# ---------------------------------------------------------------------------
# Runner capability detection (help text; imports only, no GPU)
# ---------------------------------------------------------------------------
_HELP_CACHE: dict[Path, set[str]] = {}


def runner_flags(script: Path) -> set[str]:
    if script not in _HELP_CACHE:
        completed = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True,
                                   cwd=str(HERE), timeout=300, check=False)
        if completed.returncode != 0:
            raise SystemExit(f"Cannot read options of {script.name}: {completed.stderr.strip()[-500:]}")
        _HELP_CACHE[script] = set(re.findall(r"(?<![\w-])(--[A-Za-z0-9][A-Za-z0-9-]*)", completed.stdout))
    return _HELP_CACHE[script]


def group_extras(extras: list[str]) -> list[list[str]]:
    """Split unknown args into [flag, values...] groups."""
    groups: list[list[str]] = []
    for token in extras:
        if token.startswith("--"):
            groups.append([token])
        elif groups and "=" not in groups[-1][0]:
            groups[-1].append(token)
        else:
            raise SystemExit(f"Unexpected argument {token!r}; pass runner flags as --flag=value")
    return groups


def route_extras(groups: list[list[str]], methods: list[str]) -> dict[str, list[str]]:
    routed = {method: [] for method in methods}
    for group in groups:
        flag = group[0].split("=", 1)[0]
        if flag in {"--run-dir", "--resume", "--input", "--model", "--temperature", "--seed", "--split-seed",
                    "--self-test", "--backend"}:
            raise SystemExit(f"{flag} is controlled by the matrix; do not pass it through")
        targets = [method for method in methods if flag in runner_flags(METHOD_SCRIPTS[method])]
        if not targets:
            raise SystemExit(f"No selected runner accepts {flag}")
        for method in targets:
            routed[method].extend(group)
    return routed


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
def temp_label(value: float) -> str:
    return "temp_" + (f"{value:g}".replace(".", "p").replace("-", "m"))


def domain_label(path: Path) -> str:
    stem = path.name.split(".")[0]
    return slug(stem)


def stable_json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def build_plan(args: argparse.Namespace, extras: list[str]) -> dict:
    registry = official_models()
    requested = args.models if args.models else [args.model]
    models = resolve_models(requested, registry)
    inputs = [Path(path).resolve() for path in args.inputs]
    domains = [domain_label(path) for path in inputs]
    if len(set(domains)) != len(domains):
        raise SystemExit(f"Input files map to duplicate domain labels {domains}; rename the files")
    routed = route_extras(group_extras(extras), args.methods)
    sampled = args.per_level is not None or args.smoke_test
    split_seed_support = {method: "--split-seed" in runner_flags(METHOD_SCRIPTS[method]) for method in args.methods}
    cost_support = {method: {name: f"--{name.replace('_', '-')}" in runner_flags(METHOD_SCRIPTS[method])
                             for name in COST_FLAGS} for method in args.methods}
    cells, warnings = [], []
    for label, model in models:
        for temperature in args.temperatures:
            replicates = 1 if temperature == 0 else args.repeats
            for replicate in range(replicates):
                seed = args.seed + replicate
                for input_path, domain in zip(inputs, domains):
                    for method in args.methods:
                        run_dir = (args.sweep_dir / label / temp_label(temperature) / f"rep{replicate}_seed{seed}"
                                   / domain / method)
                        command = [sys.executable, str(METHOD_SCRIPTS[method]), "--input", str(input_path),
                                   "--run-dir", str(run_dir), "--backend", args.backend, "--temperature",
                                   repr(float(temperature)), "--seed", str(seed),
                                   "--batch-size", str(args.batch_size), "--max-tokens", str(args.max_tokens),
                                   "--max-model-len", str(args.max_model_len), "--split", args.split]
                        if args.backend != "fake":
                            command += ["--model", model]
                        if split_seed_support[method]:
                            command += ["--split-seed", str(args.split_seed)]
                            selection_seed = args.split_seed
                        else:
                            selection_seed = seed
                            if sampled and seed != args.split_seed:
                                warnings.append(f"{method}: runner has no --split-seed, so seed {seed} would change "
                                                f"the sampled examples (split seed {args.split_seed})")
                        if args.smoke_test:
                            command.append("--smoke-test")
                        elif args.per_level is not None:
                            command += ["--per-level", str(args.per_level)]
                        if args.thinking:
                            command.append("--thinking")
                        for name in COST_FLAGS:
                            value = getattr(args, name)
                            if value is not None and cost_support[method][name]:
                                command += [f"--{name.replace('_', '-')}", repr(float(value))]
                        command += routed[method]
                        cells.append({"cell_id": "/".join([label, temp_label(temperature), f"rep{replicate}_seed{seed}",
                                                           domain, method]),
                                      "model_label": label, "model": model, "temperature": float(temperature),
                                      "replicate": replicate, "decoder_seed": seed, "selection_seed": selection_seed,
                                      "greedy": temperature == 0, "domain": domain, "input": str(input_path),
                                      "method": method, "run_dir": str(run_dir), "command": command})
    plan_core = {"models": models, "temperatures": args.temperatures, "repeats": args.repeats, "seed": args.seed,
                 "split_seed": args.split_seed, "inputs": [str(path) for path in inputs], "methods": args.methods,
                 "backend": args.backend, "cells": [cell["command"][1:] for cell in cells]}
    return {"format": "benchmark_matrix_manifest/1", "plan_sha256": stable_json_hash(plan_core),
            "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "python": sys.executable,
            "sweep_dir": str(args.sweep_dir), "model_registry": registry, "models": [list(item) for item in models],
            "temperatures": args.temperatures, "repeats_stochastic": args.repeats, "repeats_greedy": 1,
            "seed": args.seed, "split_seed": args.split_seed, "split_seed_support": split_seed_support,
            "cost_flag_support": cost_support, "costs": {name: getattr(args, name) for name in COST_FLAGS},
            "inputs": [str(path) for path in inputs], "domains": domains, "methods": args.methods,
            "backend": args.backend, "passthrough": routed, "warnings": sorted(set(warnings)),
            "sampling_unit": "base_id cluster bootstrap across replicates", "cells": cells}


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".partial")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=False, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def cell_state(run_dir: Path) -> str:
    metadata = run_dir / "run_metadata.json"
    if metadata.exists():
        try:
            if json.loads(metadata.read_text(encoding="utf-8")).get("status") == "complete":
                return "complete"
        except (OSError, ValueError):
            pass
    return "partial" if (run_dir / "journal.jsonl").exists() else "new"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
_STOP = False


def run_plan(manifest: dict, args: argparse.Namespace) -> int:
    global _STOP

    def on_signal(signum, frame):  # noqa: ARG001
        global _STOP
        _STOP = True
    previous = signal.signal(signal.SIGTERM, on_signal)
    status_path = Path(manifest["sweep_dir"]) / "cell_status.json"
    statuses = json.loads(status_path.read_text()) if status_path.exists() else {}
    failed = 0
    try:
        for index, cell in enumerate(manifest["cells"], 1):
            if _STOP:
                return EXIT_INTERRUPTED
            run_dir = Path(cell["run_dir"])
            state = cell_state(run_dir)
            if state == "complete":
                statuses[cell["cell_id"]] = "complete"
                continue
            command = list(cell["command"]) + (["--resume"] if state == "partial" else [])
            print(f"[{index}/{len(manifest['cells'])}] {cell['cell_id']} ({state})", flush=True)
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            try:
                code = subprocess.run(command, cwd=str(HERE), check=False).returncode
            except KeyboardInterrupt:
                statuses[cell["cell_id"]] = "interrupted"
                return EXIT_INTERRUPTED
            statuses[cell["cell_id"]] = {0: "complete", 130: "interrupted"}.get(code, f"failed_exit_{code}")
            write_json(status_path, statuses)
            if code == EXIT_INTERRUPTED:
                return EXIT_INTERRUPTED
            if code != 0:
                failed += 1
                if not args.keep_going:
                    return EXIT_ERROR
    finally:
        write_json(status_path, statuses)
        signal.signal(signal.SIGTERM, previous)
    return EXIT_ERROR if failed else EXIT_OK


# ---------------------------------------------------------------------------
# Pooled summary with cluster bootstrap
# ---------------------------------------------------------------------------
def _float(value):
    if value in (None, ""):
        return None
    if value in ("True", "true"):
        return 1.0
    if value in ("False", "false"):
        return 0.0
    try:
        return float(value)
    except ValueError:
        return None


def cluster_bootstrap(clusters: list[list[dict]], samples: int, seed: int) -> dict[str, tuple]:
    """Percentile 95% CI of the pooled row mean, resampling whole clusters (ratio of sums)."""
    import numpy as np
    count = np.array([len(rows) for rows in clusters], dtype=float)
    result = {}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(clusters), size=(samples, len(clusters))) if len(clusters) > 1 else None
    for metric in METRICS:
        sums = np.array([sum(row[metric] for row in rows) for rows in clusters], dtype=float)
        if draws is None:
            result[metric] = (None, None)
            continue
        boot = sums[draws].sum(axis=1) / count[draws].sum(axis=1)
        result[metric] = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))
    return result


RAG_TIMING_FIELDS = ("load_seconds", "document_encode_seconds", "query_encode_seconds", "audit_write_seconds")


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run_timing(run_dir: Path) -> dict:
    """Per-run timing with an explicit source; see module docstring. Values are run totals (all conditions)."""
    summary = _read_json(run_dir / "summary.json") or {}
    throughput = summary.get("throughput_by_stage") or {}
    generation = sum((entry or {}).get("wall_seconds") or 0.0 for entry in throughput.values())
    rag = {name: 0.0 for name in RAG_TIMING_FIELDS}
    rag_present = False
    for session in (_read_json(run_dir / "rag_timing.json") or {}).get("sessions", []) or []:
        for entry in (session.get("models") or {}).values():
            rag_present = True
            for name in RAG_TIMING_FIELDS:
                rag[name] += entry.get(name) or 0.0
    metadata = _read_json(run_dir / "run_metadata.json") or {}
    session_wall = metadata.get("session_wall_seconds")
    if session_wall is None:
        walls = [entry.get("wall_seconds") for entry in metadata.get("runtime_sessions") or []
                 if isinstance(entry, dict)]
        if walls and all(isinstance(value, (int, float)) for value in walls):
            session_wall = float(sum(walls))
    if isinstance(session_wall, (int, float)):
        source, compute = "session_wall", float(session_wall)
    else:
        source, session_wall = "generation_only", None
        compute = generation + rag["load_seconds"] + rag["document_encode_seconds"] + rag["query_encode_seconds"]
    return {"source": source, "session_wall": session_wall, "generation": generation, "rag": rag,
            "rag_present": rag_present, "compute": compute}


def _percentile(values: list[float], q: float):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarize_sweep(manifest: dict, samples: int, seed: int, include_partial: bool = False) -> list[dict]:
    groups: dict[tuple, dict] = {}
    excluded: dict[tuple, set] = {}
    for cell in manifest["cells"]:
        run_dir = Path(cell["run_dir"])
        results_csv = run_dir / "results.csv"
        if not results_csv.exists():
            continue
        complete = cell_state(run_dir) == "complete"
        with results_csv.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        conditions = sorted({row["condition"] for row in rows})
        if not complete and not include_partial:
            for condition in conditions:
                key = (cell["model_label"], cell["model"], cell["temperature"], cell["domain"], cell["method"], condition)
                excluded.setdefault(key, set()).add(cell["run_dir"])
            continue
        timing = run_timing(run_dir)
        share = 1.0 / max(len(conditions), 1)  # shared run time split evenly across conditions
        for row in rows:
            key = (cell["model_label"], cell["model"], cell["temperature"], cell["domain"], cell["method"], row["condition"])
            group = groups.setdefault(key, {"clusters": {}, "replicates": {}, "runs": set(), "incomplete": set(),
                                            "results": 0, "input_tokens": 0, "output_tokens": 0, "timing": {},
                                            "latencies": [], "greedy": cell["greedy"], "status_ok": 0})
            group["results"] += 1
            group["runs"].add(cell["run_dir"])
            if not complete:
                group["incomplete"].add(cell["run_dir"])
            group["timing"][cell["run_dir"]] = (timing, share)
            latency = _float(row.get("engine_latency_seconds"))
            if latency is not None:
                group["latencies"].append(latency)
            group["input_tokens"] += int(_float(row.get("input_tokens")) or 0)
            group["output_tokens"] += int(_float(row.get("output_tokens")) or 0)
            group["status_ok"] += row.get("status") == "ok"
            values = {metric: _float(row.get(column)) for metric, column in CSV_METRIC_COLUMN.items()}
            if values["accuracy"] is None:  # input_error rows are unscored, as in the runners
                continue
            values = {metric: (value or 0.0) for metric, value in values.items()}
            cluster = row.get("base_id") or row.get("example_id")
            group["clusters"].setdefault(cluster, []).append(values)
            group["replicates"].setdefault(cell["replicate"], []).append(values["accuracy"])
    costs = manifest.get("costs", {})
    table = []
    for key in sorted(groups, key=lambda item: tuple(str(part) for part in item)):
        group = groups[key]
        clusters = list(group["clusters"].values())
        scored = [row for rows in clusters for row in rows]
        entry = {"model_label": key[0], "model": key[1], "temperature": key[2], "domain": key[3], "method": key[4],
                 "condition": key[5], "greedy": group["greedy"], "replicates": len(group["replicates"]),
                 "runs": len(group["runs"]), "incomplete_runs": len(group["incomplete"]),
                 "excluded_partial_runs": len(excluded.get(key, ())),
                 "status": "partial" if group["incomplete"] else "complete", "results": group["results"],
                 "scored": len(scored), "clusters": len(clusters),
                 "ok_rate": group["status_ok"] / group["results"] if group["results"] else None}
        intervals = cluster_bootstrap(clusters, samples, seed) if clusters else {metric: (None, None) for metric in METRICS}
        for metric in METRICS:
            entry[metric] = sum(row[metric] for row in scored) / len(scored) if scored else None
            entry[f"{metric}_ci_low"], entry[f"{metric}_ci_high"] = intervals[metric]
        means = [sum(values) / len(values) for values in group["replicates"].values() if values]
        entry["replicate_accuracy_sd"] = (math.sqrt(sum((m - sum(means) / len(means)) ** 2 for m in means) / (len(means) - 1))
                                          if len(means) > 1 else None)
        latencies = group["latencies"]
        entry["latency_requests"] = len(latencies)
        entry["latency_mean_seconds"] = sum(latencies) / len(latencies) if latencies else None
        entry["latency_p95_seconds"] = _percentile(latencies, 0.95)
        entry["input_tokens"], entry["output_tokens"] = group["input_tokens"], group["output_tokens"]
        timings = list(group["timing"].values())
        entry["timing_source"] = "+".join(sorted({timing["source"] for timing, _ in timings}))
        session = [timing["session_wall"] * share for timing, share in timings if timing["session_wall"] is not None]
        entry["session_wall_seconds"] = sum(session) if session else None
        entry["generation_wall_seconds"] = sum(timing["generation"] * share for timing, share in timings)
        rag = any(timing["rag_present"] for timing, _ in timings)
        for name in RAG_TIMING_FIELDS:
            entry[f"rag_embedding_{name}"] = (sum(timing["rag"][name] * share for timing, share in timings)
                                              if rag else None)
        entry["compute_seconds"] = sum(timing["compute"] * share for timing, share in timings)
        entry["wall_seconds"] = entry["compute_seconds"]  # backward-compatible alias of the costed time
        cost = None
        if any(costs.get(name) is not None for name in COST_FLAGS):
            cost = ((costs.get("input_cost_per_million") or 0) * group["input_tokens"] / 1e6
                    + (costs.get("output_cost_per_million") or 0) * group["output_tokens"] / 1e6
                    + (costs.get("compute_cost_per_hour") or 0) * entry["compute_seconds"] / 3600)
        entry["estimated_cost"] = cost
        table.append(entry)
    return table


def write_summary(manifest: dict, table: list[dict], samples: int, seed: int, include_partial: bool = False) -> None:
    sweep_dir = Path(manifest["sweep_dir"])
    write_json(sweep_dir / "sweep_summary.json", {
        "plan_sha256": manifest["plan_sha256"], "bootstrap_samples": samples, "bootstrap_seed": seed,
        "confidence": 0.95, "interval": "percentile",
        "sampling_unit": ("base question (base_id; example_id if absent). Each draw resamples base questions with "
                          "replacement and keeps all their rows across context variants and replicate seeds. Greedy "
                          "(T=0) cells contribute a single replicate."),
        "point_estimate": "mean over all scored rows pooled across replicates (input_error rows excluded)",
        "include_partial": include_partial,
        "partial_runs": "excluded by default (excluded_partial_runs); --include-partial adds them (status 'partial')",
        "timing": ("timing_source session_wall = whole-session wall time from run_metadata.json (includes embedding); "
                   "generation_only = batch generation wall time + RAG embedding load/document/query encode seconds "
                   "from rag_timing.json (audit write reported, not costed). compute_seconds is the costed time; "
                   "shared run time is split evenly across conditions."),
        "latency": "mean/p95 of per-request engine_latency_seconds (engine metrics or serial wall clock)",
        "estimated_cost": "tokens x per-million prices + compute_seconds x compute price; null when no price given",
        "table": table})
    columns = list(table[0]) if table else ["model_label"]
    temporary = sweep_dir / ".sweep_summary.csv.partial"
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)
    os.replace(temporary, sweep_dir / "sweep_summary.csv")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="all", help="Alias or ID from retrieval_common.MODEL_NAMES, any model ID, or 'all'")
    parser.add_argument("--models", nargs="+", help="Several aliases/IDs (overrides --model)")
    parser.add_argument("--inputs", nargs="+", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--methods", nargs="+", choices=list(METHOD_SCRIPTS), default=list(METHOD_SCRIPTS))
    parser.add_argument("--temperatures", nargs="+", type=float, default=DEFAULT_TEMPERATURES)
    parser.add_argument("--repeats", type=int, default=3, help="Replicates per stochastic temperature (T=0 always runs 1)")
    parser.add_argument("--seed", type=int, default=42, help="Base decoder seed; replicate r uses seed + r")
    parser.add_argument("--split-seed", type=int, default=42, help="Example-selection seed held fixed across replicates")
    parser.add_argument("--split", choices=["train", "dev", "test", "all"], default="all")
    parser.add_argument("--per-level", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--backend", choices=["vllm", "fake"], default="vllm")
    for name in COST_FLAGS:
        parser.add_argument(f"--{name.replace('_', '-')}", type=float)
    parser.add_argument("--sweep-dir", type=Path, help="Default: artifacts/results/matrix/<plan hash prefix>")
    parser.add_argument("--dry-run", action="store_true", help="Write manifest and print commands; run nothing")
    parser.add_argument("--summarize-only", action="store_true", help="Rebuild sweep_summary from existing runs")
    parser.add_argument("--include-partial", action="store_true",
                        help="Include runs that are not complete in the summary (excluded by default)")
    parser.add_argument("--keep-going", action="store_true", help="Continue after a failed cell")
    parser.add_argument("--allow-plan-change", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=12345)
    args, extras = parser.parse_known_args(argv)
    if args.repeats < 1 or args.bootstrap_samples < 1:
        parser.error("--repeats and --bootstrap-samples must be positive")
    if any(not math.isfinite(t) or t < 0 for t in args.temperatures):
        parser.error("--temperatures must be finite and nonnegative")
    if args.smoke_test and args.per_level not in (None, 4):
        parser.error("--smoke-test conflicts with --per-level")
    args.temperatures = list(dict.fromkeys(float(t) for t in args.temperatures))
    args.methods = list(dict.fromkeys(args.methods))
    return args, extras


def main(argv=None) -> int:
    args, extras = parse_args(argv)
    if args.sweep_dir is not None:
        args.sweep_dir = args.sweep_dir.resolve()  # before build_plan: run dirs and commands must be absolute
    if args.summarize_only:
        if args.sweep_dir is None or not (args.sweep_dir / "manifest.json").is_file():
            print("--summarize-only needs --sweep-dir pointing at an existing manifest.json", file=sys.stderr)
            return EXIT_ERROR
        manifest = json.loads((args.sweep_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest["sweep_dir"] = str(args.sweep_dir)
        table = summarize_sweep(manifest, args.bootstrap_samples, args.bootstrap_seed, args.include_partial)
        write_summary(manifest, table, args.bootstrap_samples, args.bootstrap_seed, args.include_partial)
        print(f"{len(table)} summary rows; {args.sweep_dir / 'sweep_summary.json'}")
        return EXIT_OK
    provisional = args.sweep_dir is None
    if provisional:
        args.sweep_dir = ARTIFACTS / "results" / "matrix" / "_pending"
    manifest = build_plan(args, extras)
    if provisional:
        args.sweep_dir = ARTIFACTS / "results" / "matrix" / manifest["plan_sha256"][:12]
        manifest = build_plan(args, extras)
    args.sweep_dir = args.sweep_dir.resolve()
    manifest["sweep_dir"] = str(args.sweep_dir)
    manifest_path = args.sweep_dir / "manifest.json"
    if manifest_path.exists() and not args.allow_plan_change:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("plan_sha256") != manifest["plan_sha256"]:
            print(f"Plan differs from {manifest_path}; use a new --sweep-dir or --allow-plan-change", file=sys.stderr)
            return EXIT_ERROR
        manifest["created_at"] = old.get("created_at", manifest["created_at"])
    for warning in manifest["warnings"]:
        print("WARNING:", warning, file=sys.stderr)
    write_json(manifest_path, manifest)
    if args.dry_run:
        for cell in manifest["cells"]:
            print(f"{cell['cell_id']}\t{cell_state(Path(cell['run_dir']))}\t" + " ".join(cell["command"]))
        print(f"{len(manifest['cells'])} cells; manifest: {manifest_path}")
        return EXIT_OK
    if manifest["warnings"]:
        print("Refusing to run: example selection would vary across replicates (see warnings)", file=sys.stderr)
        return EXIT_ERROR
    code = run_plan(manifest, args)
    table = summarize_sweep(manifest, args.bootstrap_samples, args.bootstrap_seed, args.include_partial)
    write_summary(manifest, table, args.bootstrap_samples, args.bootstrap_seed, args.include_partial)
    return code


if __name__ == "__main__":
    sys.exit(main())

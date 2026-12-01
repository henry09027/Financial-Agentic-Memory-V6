# Financial Agentic Memory: evidence-retrieval benchmarks

This repository builds two rule-based benchmarks for testing retrieval methods (for example a
knowledge graph or a semantic layer) on financial evidence:

* **EDGAR**: reported values of 50 metric families from SEC filings, including later revisions
  of the same number.
* **Broker**: analyst price-target reports from Yahoo Finance.

Each example gives a method a **question** and an **evidence list**. The method must return the
IDs of exactly the records needed to answer the question; scoring is exact set match. How the
questions are designed is explained in [QUESTION_DESIGN.md](QUESTION_DESIGN.md).

## Files

| File | Step | Purpose |
|---|---|---|
| `pipeline_common.py` | shared | Paths, file formats, determinism helpers, evidence schemas, Parquet I/O, filtering. Imported by every script. |
| `build_universe.py` | 0 | Builds the company list shared by both downloaders. |
| `download_edgar.py` | 1a | Downloads SEC Company Facts for the 50 metric families. |
| `download_broker.py` | 1b | Downloads Yahoo Finance analyst actions (and stock splits, archived only). |
| `generate_edgar_benchmark.py` | 2a | Generates the EDGAR benchmark, then its balanced subset. |
| `generate_broker_benchmark.py` | 2b | Generates the broker benchmark, then its balanced subset. |
| `filter_benchmark.py` | 2c | Re-filters a generated benchmark with other settings, without regenerating. |
| `retrieval_common.py` | run | Shared runner code: CLI (`--model`, model dictionary, pinned revision), benchmark loading and checksum checks, balanced sampling, vLLM engine, scoring, cluster-bootstrap CIs, timing and cost, resumable result files. |
| `run_llm_benchmark.py` | run | Method `llm`: the model reads the whole evidence list and returns evidence IDs. |
| `run_mcp_benchmark.py` | run | Method `mcp`: the model writes SQLite SQL over the supplied evidence, with and without the domain semantic-model YAML. |
| `run_rag_benchmark.py` | run | Method `rag`: a non-LLM ranker keeps the top-k records; the model (reader) selects from those. |
| `run_knowledge_graph_benchmark_v3.py` | run | Method `knowledge_graph_v3`: Python builds a rule-based graph; the model writes SQL over it. |
| `run_benchmark_matrix.py` | run | Sweep over models × temperatures × replicates × benchmarks × methods, with a pooled summary. |
| `test_*.py` | tests | CPU regression tests (synthetic fixtures, fake backend). |
| `QUESTION_DESIGN.md` | | Design of every template, gold rule, context and quality check. |
| `requirements.txt` | | Dependencies for generation (steps 0–2), CPU tests and the matrix summary. |
| `requirements-gpu.txt` | | Dependencies for the GPU runners. |

Keep all `.py` files in one directory. Outputs go to `./artifacts/` beside the scripts.

### Packaged distribution (run existing data only)

The archive is meant to **run the benchmark on the existing filtered data**; nothing has to be
downloaded or generated. It contains:

| Path | Content |
|---|---|
| `artifacts/benchmarks/broker.filtered10.parquet` + `broker.filtered10.metadata.parquet` | Broker balanced subset (10 per difficulty × size). |
| `artifacts/benchmarks/edgar.filtered10.parquet` + `edgar.filtered10.metadata.parquet` | EDGAR balanced subset. |
| `semantic_models/{edgar,broker}.yaml` | Semantic-model YAML for the MCP runner. |

The four Parquet files are unchanged byte copies of the repository's
`<domain>_filter10.filtered.parquet` and `<domain>_filter10.filtered.metadata.parquet`; only the
names differ, so their `items_sha256` checksums match. The archive excludes `artifacts/results/`,
`artifacts/raw/`, full/audit benchmarks, the obsolete knowledge-graph runners (v1
`run_knowledge_graph_benchmark.py`, v2 `run_knowledge_graph_benchmark_v2.py`) and archived
material. The generators (steps 0–2 below) are preserved for reference and reproduction but
are **not needed to run**; they were not changed. If you only run the benchmark, skip to
[Running the benchmark](#running-the-benchmark).

## Setup

Steps 0–2 (download and generation, historical; not needed to run) need Python 3.10 or newer on
Linux or macOS (file locking uses `fcntl`). The runners need Python 3.11 or newer (the SQL
runners use `sqlite3.Connection.setlimit`); see [Running the benchmark](#running-the-benchmark).

```bash
pip install -r requirements.txt
```

`pyarrow` is needed by step 2, the runners and the tests; `numpy` by the matrix bootstrap. The SEC requires a contact in the User-Agent of every
request; set it once:

```bash
export SEC_USER_AGENT="Your Name your.email@example.com"
```

Before a long run you can check every script offline:

```bash
for script in build_universe download_edgar download_broker generate_edgar_benchmark \
              generate_broker_benchmark filter_benchmark; do
  python $script.py --self-test || break
done
```

## Generating the data (historical, optional)

The packaged filtered files were produced by these steps; re-running them is only needed to
rebuild the data, and a new download reflects SEC/Yahoo on that day, so it will not reproduce
the packaged files.

```bash
# Step 0: company universe (current S&P 500 from Wikipedia)
python build_universe.py

# Step 1: raw data (resumable; both read artifacts/raw/universe.json)
python download_edgar.py
python download_broker.py

# Step 2: benchmarks (each also writes its balanced subset)
python generate_edgar_benchmark.py
python generate_broker_benchmark.py
```

Other universe sources: `--source notebook` (the fixed 500-CIK research list) or
`--source file --input companies.csv` (columns `ticker` and/or `cik`).

### If a download is interrupted or partial

Downloads are checkpointed per company. Exit code 2 means some companies failed; re-run with
`--resume` to retry only those. If the same companies keep failing (delisted or unsupported
symbols), generate anyway with `--allow-partial`; the gap is recorded in the metadata.

```bash
python download_edgar.py --resume
python generate_edgar_benchmark.py --allow-partial
```

### Replacing existing outputs

No script overwrites an existing output unless you pass `--overwrite`.

## Outputs

```
artifacts/
├── raw/                                    fam-envelope-v1 JSON
│   ├── universe.json
│   ├── edgar_facts.json
│   ├── broker_revisions.json
│   └── broker_splits.json                  archived; not applied to targets
└── benchmarks/                             Parquet
    ├── edgar.parquet                       all examples
    ├── edgar.audit.parquet                 logged candidates and rejection outcomes
    ├── edgar.metadata.parquet              run information for the two files above
    ├── edgar.filtered.parquet              balanced subset of edgar.parquet
    ├── edgar.filtered.metadata.parquet     run information for the subset
    └── broker.*                            the same five files for the broker domain
```

* **Full benchmark** (`<name>.parquet`): every valid question at every natural context size,
  from 2 up to 60 evidence records. There are no quotas, so sizes and levels are uneven.
* **Balanced subset** (`<name>.filtered.parquet`): up to 10 examples for every difficulty
  (L1 to L5) and every context size from 5 to 50, one size at a time: at most
  5 × 46 × 10 = 2,300 examples per domain. A level and size with fewer than 10 examples keeps
  all it has;
  `filter_report` in the subset's metadata shows available versus selected for each.
* **Metadata** (`*.metadata.parquet`): one row per `(artifact, key)` with a JSON `value`:
  configuration, coverage, template mix, source provenance, rejection counts, and the row count
  and content checksum (`item_count`, `items_sha256`) of each data file.

Nested fields that vary by template (`evidence_list`, `parameters`, `golden_conditions`,
`private_answer`, `diagnostics`) are stored as JSON text columns.

## Main options

Both generators:

| Option | Default | Meaning |
|---|---|---|
| `--max-context-size` | 60 | Largest context kept; larger neighbourhoods are rejected, never trimmed. |
| `--radii` | 0 7 14 30 60 90 180 365 730 | Neighbourhood radii in days; each distinct neighbourhood is one context variant. |
| `--max-candidates-per-level` | EDGAR 0 (no cap), broker 400,000 | Candidates tried per difficulty; lower it for quick runs. For EDGAR it counts only candidates that pass the pre-screen (section 3.4 of the design guide), so nearly each one becomes a question. |
| `--filter-per-size` | 10 | Subset: examples per difficulty × context size. |
| `--filter-min-size` | 5 | Subset: smallest context size. |
| `--filter-max-size` | 50 | Subset: largest context size (at most `--max-context-size`). |
| `--filter-size-step` | 1 | Subset: gap between context sizes. |
| `--allow-partial` | off | Accept a partial raw download. |

Quick trial run:

```bash
python generate_broker_benchmark.py --max-candidates-per-level 2000 \
    --output artifacts/benchmarks/broker_trial.parquet
```

If you retain previously generated artifacts, **re-filter both full benchmarks** to apply the
new default of 10. Uploading the revised source does not change existing filtered files; the
runners use whatever subset is in the input file. These commands replace only the filtered
files and their metadata, not the full benchmarks:

```bash
python filter_benchmark.py --input artifacts/benchmarks/edgar.parquet --overwrite
python filter_benchmark.py --input artifacts/benchmarks/broker.parquet --overwrite
```

Re-filter with other settings (the full file is never modified):

```bash
python filter_benchmark.py --input artifacts/benchmarks/edgar.parquet --filter-per-size 5 --overwrite
python filter_benchmark.py --input artifacts/benchmarks/edgar.parquet --filter-size-step 5 \
    --output artifacts/benchmarks/edgar.every5.parquet
```

Run any script with `--help` for its full options.

The generators and `filter_benchmark.py` are deterministic and rule-based: they use no language
model and take no `--model` argument. They also do not create the semantic-model YAML used by
the MCP runner.

## Using a benchmark

```python
from pipeline_common import EVIDENCE_SCHEMAS, read_benchmark, retriever_payload

metadata, examples = read_benchmark("artifacts/benchmarks/edgar.filtered10.parquet")
schema = EVIDENCE_SCHEMAS[metadata["domain"]]

for example in examples:
    payload = retriever_payload(example, schema)   # {"question": ..., "evidence_list": [...]}
    predicted = my_retriever(payload)               # your method: returns a list of evidence_id
    correct = set(predicted) == set(example["golden_evidence_ids"])
```

`read_benchmark` checks the row count and checksum against the metadata file and returns each
example exactly as the generator produced it. **Send a method only `retriever_payload(...)`**:
the example also contains the gold IDs, the private answer and the gold rule.

Useful fields for analysis: `difficulty`, `template_id`, `context_size`, `base_id` (shared by
all context variants of one question; cluster statistics by it) and `private_answer` (the
answer the gold evidence implies, for error analysis).

Without Python, any Parquet reader works, for example `pandas.read_parquet(...)`, with
`json.loads` on the JSON text columns.

## Running the benchmark

### Environment

Linux, Python 3.11+, an NVIDIA GPU and a driver compatible with the vLLM CUDA wheel pinned in
[requirements-gpu.txt](requirements-gpu.txt) (`vllm==0.34.0`, kept from the original MCP pilot).
Install in a clean virtual environment and let vLLM resolve its torch build:

```bash
python3 -m pip install -r requirements-gpu.txt
```

The full runs with real models **could not be tested in the development sandbox** (no GPU).
Before a sweep, run a smoke test per model on the target server: this checks VRAM, dtype
(default bfloat16), chat template and whether the installed vLLM supports the architecture.
No claim is made that every listed model loads under the pinned vLLM version; newer
architectures (for example Gemma 4 or Qwen3.5) may need a newer vLLM, which you should then
verify and pin yourself.

### Models

`--model` (on the four runners and the matrix) accepts a label, a Hugging Face ID or a local
directory. The dictionary is `MODEL_NAMES` in [retrieval_common.py](retrieval_common.py):

| Label | Hugging Face repository |
|---|---|
| Gemma 4 (E4B) | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) |
| Gemma 4 (12B) | [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) |
| Gemma 4 (26B-A4B) | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) |
| Qwen3.5 (4B) (default) | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |
| Qwen3.5 (9B) | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| Qwen3.5 (27B) | [Qwen/Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) |
| Phi 4-mini (3.8B) | [microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) |
| Phi 4 (14B) | [microsoft/phi-4](https://huggingface.co/microsoft/phi-4) |

All IDs were checked against the official Hugging Face repositories (not loaded on a GPU).
Gemma repositories are gated: accept
the licence on Hugging Face and log in (`huggingface-cli login` or `HF_TOKEN`) first.

Only the default model has a pinned revision (`DEFAULT_REVISION`); others use `main`, which is
resolved to a commit SHA at load time and recorded. Pass `--revision <sha>` for fixed runs.
The generators take no `--model`; they are rule-based and deliberately unchanged.

### Inputs

Pass the packaged files explicitly with `--input`, e.g.
`--input artifacts/benchmarks/edgar.filtered10.parquet` (the metadata sidecar
`edgar.filtered10.metadata.parquet` must sit beside it). Loading verifies row count and
checksum. Relative `--input` paths are relative to the current directory. The MCP runner reads
`semantic_models/<domain>.yaml` beside the scripts (or `--semantic-model` /
`--semantic-model-dir`). `--split all` is the default; the data have no split labels.

### Methods

Each runner evaluates its conditions on identical examples.

| Method | Runner | Conditions | What the model does |
|---|---|---|---|
| `llm` | [run_llm_benchmark.py](run_llm_benchmark.py) | `as_supplied`, `chronological` | Reads every record (only reordered in `chronological`) and returns a JSON list of IDs. |
| `mcp` | [run_mcp_benchmark.py](run_mcp_benchmark.py) | `baseline`, `semantic_model` | Writes one SQLite query from the schema (plus the YAML in `semantic_model`); never sees rows. |
| `rag` | [run_rag_benchmark.py](run_rag_benchmark.py) | rankers, default `bm25 tfidf minilm bge_m3` | Reader selects IDs from the ranker's top-k. |
| `knowledge_graph_v3` | [run_knowledge_graph_benchmark_v3.py](run_knowledge_graph_benchmark_v3.py) | `traditional`, `temporal` | Python builds the graph by fixed rules; the model writes SQL over the graph schema. |

Python validates, executes and scores, but never repairs model output. Oversized prompts are
recorded as `context_overflow` and exhausted output budgets as `truncated`, never trimmed.

**Output error kinds.** A JSON answer that does not parse (`invalid_json`) is distinguished from
JSON that parses but has the wrong shape/schema (`invalid_shape`), and from an unfinished
reasoning block.

**SQL outcomes (`mcp`, `knowledge_graph_v3`).** Each result records `sql_outcome`:
`invalid_code` (does not compile, missing or truncated), `policy_rejected`, `execution_error`,
`invalid_result_shape`, `valid_correct`, `valid_incorrect` (ran but returned the wrong set), plus
`sql_invalid_code`, `sql_executed`, `sql_attempted`. Summary `sql_<outcome>_rate` values
(including `sql_valid_incorrect_rate`), `sql_invalid_code_rate` and `sql_executed_rate` all use
the same denominator: rows where SQL was attempted (`sql_rows`). The separate
`sql_valid_incorrect_given_executed_rate` divides valid-but-wrong results by executed SQL rows.
The YAML is
portable SQLite prompt context, not a deployed MCP server or Snowflake semantic view. SQLite
REAL is floating point while gold uses exact arithmetic, so threshold-edge differences are a
known limitation.

**RAG.**
* Rankers: `bm25` (Okapi BM25; its score is *not* a cosine), `tfidf` (TF-IDF cosine),
  `minilm` (all-MiniLM-L6-v2) and `bge_m3` (BAAI/bge-m3) embedding cosines; `dense`/`hybrid` are
  compatibility aliases. Each example's index is its own evidence list.
* Main k = the example's gold count (`--top-k N` for a fixed k), clipped to the context size.
  This is an oracle on the *number* of gold records only; gold identities are never used for
  ranking, only afterwards for diagnostics.
* The reader stage is preserved: retrieval diagnostics (ranking precision/recall) are reported
  separately from reader accuracy (exact match of the reader's final selection).
* Appendix: ranking precision/recall at k+3 and k+5 (`--appendix-offsets`), clipped to the
  context size; precision uses the effective cutoff as denominator, recall the gold count. The
  reader always sees only the main top-k.
* Dense audit: `<run_dir>/dense_audit.csv` has every question × evidence pair for both
  embeddings (`--audit-models`, default `minilm bge_m3`) with cosine, ranks and gold flag. With
  `--backend fake` a hashing embedder is used and labelled `FAKE` in every embedding ID and row.
* `stages.reader.raw_output` holds the raw reader output; `artifacts.llm_output_text` holds
  the full ranked list with scores. Timing of model load, encoding and audit writing is in
  `<run_dir>/rag_timing.json`; per-result encoding time is an amortized share.
* Retrieval diagnostics are also written as `<run_dir>/retrieval_summary.csv` (main k) and
  `<run_dir>/retrieval_appendix.csv` (k+offsets), alongside the JSON summary.
* Pin `--minilm-revision` / `--bge-m3-revision` for repeatable runs.

### Single runs

```bash
IN=artifacts/benchmarks/edgar.filtered10.parquet
python3 run_llm_benchmark.py --input $IN --smoke-test --model "Qwen3.5 (4B)"
python3 run_mcp_benchmark.py --input $IN --smoke-test --model Qwen/Qwen3.5-4B
python3 run_rag_benchmark.py --input $IN --smoke-test --embedding-device cuda
python3 run_knowledge_graph_benchmark_v3.py --input $IN --smoke-test
```

`--smoke-test` = `--per-level 4` (20 base questions, four per difficulty, seed 42). Remove it
for the full file. Useful settings: `--batch-size`, `--max-num-seqs`, `--max-model-len`,
`--max-tokens`, `--temperature`, `--thinking`, `--tensor-parallel-size`, `--split-seed`.
`--thinking` is supported only for Qwen3/Qwen3.5 models and rejected for others. Run methods one at a
time on a GPU. Results go to `artifacts/results/<benchmark>/<method>/<split>/` (or `--run-dir`:
`results.json/csv`, `summary.json/csv`). Re-run the same command with `--resume`; a changed
configuration is rejected and needs a new `--run-dir`. Generation errors are counted as failures
and kept on resume by default; `--resume --retry-generation-errors` re-runs them (recorded in
the run metadata; the flag is rejected without `--resume`).

### Matrix sweep

[run_benchmark_matrix.py](run_benchmark_matrix.py) runs each cell as a child runner process with
its own run directory `<sweep-dir>/<model>/temp_<T>/rep<R>_seed<S>/<domain>/<method>/`.

```bash
python3 run_benchmark_matrix.py --dry-run                         # plan + manifest only
python3 run_benchmark_matrix.py --model all --smoke-test          # all 8 models, both domains, 4 methods
python3 run_benchmark_matrix.py --models 'Qwen3.5 (4B)' Qwen/Qwen3.5-9B --methods llm rag --temperatures 0 0.6
python3 run_benchmark_matrix.py --summarize-only --sweep-dir artifacts/results/matrix/<name>
python3 run_benchmark_matrix.py --backend fake --smoke-test       # CPU harness check
```

Defaults: both packaged inputs, all four methods, `--model all`, temperatures `0 0.6 0.8 1.0`.
Temperature 0 (greedy) runs **once**; each stochastic temperature runs `--repeats` (default 3)
replicates with decoder seeds `--seed + r`. Example selection is held fixed across replicates
by an independent `--split-seed` (default 42), which all runners accept. Completed cells are skipped and interrupted ones resumed; reusing a
sweep directory with a different plan needs `--allow-plan-change`. Runner-specific flags (e.g.
RAG flags) are forwarded only to runners that accept them; use `--flag=value`. `--keep-going`
continues after a failed cell.

The pooled summary `<sweep-dir>/sweep_summary.{json,csv}` has one row per model, temperature,
domain, method and condition: accuracy (exact set match), strict accuracy, precision, recall, F1,
and `replicate_accuracy_sd` across replicate seeds. `--summarize-only --sweep-dir <dir>` needs
only an existing sweep directory. Cells whose run is not complete are excluded by default (listed
as `excluded_partial_runs`); `--include-partial` adds them with status `partial`.

### Confidence intervals

Runner summaries and the sweep summary give 95% percentile intervals from a **cluster
bootstrap over `base_id`** (all context variants and, in the sweep, all replicate seeds of a
question are resampled together), so repeated decodes do not inflate the sample size. It
resamples questions conditional on the observed seeds; it does not estimate seed-generation
variability independently (see `replicate_accuracy_sd`, reported separately).
Generation, output and SQL failures are scored as wrong (zero); `input_error` rows (invalid
benchmark input) are excluded. The interval reflects sampling variability of the question set
given the observed seeds; it is not a certainty statement about a model's true
accuracy, and does not cover other models, prompts, data snapshots or hardware.

### Timing and cost

`--latency-mode auto` (default) always sends requests serially and measures each one, using
vLLM engine metrics when present and wall time otherwise; `engine` batches explicitly (latency
null when the engine reports none); `serial` uses wall-timed serial requests. Batch wall time is a
throughput cost, not per-request latency; the timing source is recorded with each result.
Prefix caching is off by default for comparable timing. Cost is computed only if you pass
`--input-cost-per-million`, `--output-cost-per-million` or `--compute-cost-per-hour`; unknown
prices stay `null`.

### CPU-only checks

Need `pyarrow`, `PyYAML` and `numpy` (from `requirements.txt`), no GPU or vLLM; they use
synthetic fixtures and do not evaluate real models.

```bash
for t in test_*.py; do python3 "$t" -v || break; done
for r in run_llm_benchmark run_mcp_benchmark run_rag_benchmark run_knowledge_graph_benchmark_v3; do
  python3 $r.py --self-test || break
done
```

## Reproducibility

The generators and the filter use no random numbers. Every choice that would otherwise be random
is derived from a SHA-256 hash of the data, so the same raw files give the same benchmark and the
same subset on any machine, operating system, Python version or `PYTHONHASHSEED`. Run
information (timestamps, platform, paths) is kept only in the metadata files.

To check that two runs match, compare `items_sha256` in their metadata files. It is computed from
the decoded rows, so it does not depend on the pyarrow version. Byte-identical Parquet files also
require the same pyarrow version.

The downloads themselves reflect SEC and Yahoo on the day you fetch them, so archive
`artifacts/raw/` if you need to regenerate the same benchmark later.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Error (message in the log) |
| 2 | Partial download; re-run with `--resume` |
| 130 | Interrupted; completed work is kept |

## Notes and limitations

* The data are today's snapshot of SEC and Yahoo, not what was available on each question's
  cutoff date.
* Broker price targets are not split-adjusted, and firm-name aliases are not merged.
* `yfinance` is an unofficial client; respect Yahoo's terms of use. It is pinned because empty
  responses are detected from its exception text.
* Respect the SEC fair-access policy: the EDGAR downloader enforces at most 10 requests per
  second.
* Full runs can take hours and produce millions of examples; examples are written to disk as
  they are generated, so memory use stays flat.

See section 7 of [QUESTION_DESIGN.md](QUESTION_DESIGN.md) for the biases to keep in mind when
analysing results.

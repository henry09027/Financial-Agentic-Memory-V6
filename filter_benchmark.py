#!/usr/bin/env python3
"""Step 2c: filter a generated benchmark into a balanced subset, saved as a separate file.

Both generators already run this step after writing the full benchmark. Use this script to
re-filter with other settings without regenerating (generation can take hours).

    python filter_benchmark.py --input artifacts/benchmarks/edgar.parquet
    python filter_benchmark.py --input artifacts/benchmarks/broker.parquet --filter-per-size 20 --overwrite
    python filter_benchmark.py --input artifacts/benchmarks/edgar.parquet --filter-min-size 10 \\
        --filter-max-size 50 --filter-size-step 5 --output artifacts/benchmarks/edgar.sizes_by_5.parquet
    python filter_benchmark.py --self-test

Input : <name>.parquet + <name>.metadata.parquet (from either generator; never modified).
Output: <name>.filtered.parquet + <name>.filtered.metadata.parquet (default; --output to change).

Selection: for every difficulty (L1-L5) and every context size from --filter-min-size to
--filter-max-size (defaults 5 and 50) in steps of --filter-size-step (default 1), keep up to
--filter-per-size examples (default 10). Within each difficulty x size, examples are ranked by
SHA-256 of their base_id: no randomness, the same base questions tend to be kept at every size,
and a smaller --filter-per-size always gives a subset of a larger one. Sizes with fewer examples
keep all of them; the metadata's filter_report lists available vs selected for every stratum.
Exit codes: 0 ok, 1 error, 130 interrupted.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from pipeline_common import (add_common_arguments, add_filter_arguments, audit_path_for, check_output,
                             check_parquet_support, exclusive_lock, filter_benchmark, filter_options, filtered_path_for,
                             get_logger, metadata_path_for, require, run_main, self_test_filter, setup_logging,
                             validate_filter_args)

LOG = get_logger("filter_benchmark")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, help="Full benchmark Parquet file written by a generator")
    parser.add_argument("--output", type=Path, help="Subset Parquet file (default: <input stem>.filtered.parquet)")
    add_filter_arguments(parser)
    add_common_arguments(parser)
    args = parser.parse_args()
    setup_logging(args.log_level)
    if args.self_test:
        self_test_filter(LOG)
        return 0
    if args.input is None:
        parser.error("--input is required")
    validate_filter_args(parser, args)
    check_parquet_support()
    source = args.input.resolve()
    output = (args.output or filtered_path_for(source)).resolve()
    require(output not in {source, metadata_path_for(source), audit_path_for(source)}
            and metadata_path_for(output) not in {source, metadata_path_for(source)}, "Input and output must differ")
    with exclusive_lock(output):
        check_output(output, args.overwrite)
        filter_benchmark(source=source, output=output, options=filter_options(args), script=__file__, logger=LOG)
    return 0


if __name__ == "__main__":
    run_main(main, LOG)

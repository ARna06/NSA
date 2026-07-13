"""Measure one isolated Phase 1 paper-target reproduction case."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from phase1.benchmark_selected_backward import PAPER_CASES, benchmark_case


def add_variance(result: dict) -> dict:
    for timing in result["timings"].values():
        samples = timing["samples_ms"]
        mean = statistics.fmean(samples)
        standard_deviation = statistics.stdev(samples) if len(samples) > 1 else 0.0
        timing["mean_ms"] = mean
        timing["standard_deviation_ms"] = standard_deviation
        timing["coefficient_of_variation"] = standard_deviation / mean if mean else 0.0
        timing["coefficient_of_variation_percent"] = 100 * timing["coefficient_of_variation"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case = next(case for case in PAPER_CASES if case.length == args.length)
    result = add_variance(benchmark_case(case))
    result["seed"] = 9000 + case.length
    result["cuda_visible_devices"] = "0"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

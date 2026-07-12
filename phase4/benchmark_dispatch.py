"""Measure cold validation and cached A1 dispatch overhead without kernels."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import torch

from phase2.profiling_matrix import ProfileCase, make_selection
from phase4.dispatcher import (
    clear_dispatch_validation_cache,
    dispatch_parallel_nsa_bwd,
    make_dispatch_decision,
)


def distribution(samples: list[float]) -> dict:
    ordered = sorted(samples)
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "min_ms": min(samples), "max_ms": max(samples),
        "variance_ms2": statistics.variance(samples) if len(samples) > 1 else 0.0,
        "samples_ms": samples,
    }


def stub(q, k, v, *args):
    return q, k, v


def make_values(length: int):
    q = torch.empty((1, length, 64, 192), device="cuda", dtype=torch.bfloat16)
    k = torch.empty((1, length, 4, 192), device="cuda", dtype=torch.bfloat16)
    v = torch.empty((1, length, 4, 128), device="cuda", dtype=torch.bfloat16)
    o = torch.empty((1, length, 64, 128), device="cuda", dtype=torch.bfloat16)
    lse = torch.empty((1, length, 64), device="cuda", dtype=torch.float32)
    do = torch.empty_like(o)
    case = ProfileCase(
        f"dispatch_t{length}", length, "uniform", "fixed", "sorted",
        query_heads=64, kv_heads=4, qk_dim=192, value_dim=128,
        block_size=64, topk=16, seed=17,
    )
    indices, counts = make_selection(case, "cuda")
    return q, k, v, o, lse, do, indices, counts, 192**-0.5


def elapsed_ms(fn):
    start = time.perf_counter_ns()
    value = fn()
    return (time.perf_counter_ns() - start) / 1e6, value


def benchmark(length: int, kernel_ms: float) -> dict:
    values = make_values(length)
    q, k, v, o, lse, do, indices, counts, scale = values
    decide = lambda: make_dispatch_decision(
        q, k, v, o, lse, do, indices, counts, 64, scale, None, None,
    )
    dispatch = lambda: dispatch_parallel_nsa_bwd(
        q, k, v, o, lse, do, indices, counts, 64, scale, None, None,
        baseline_fn=stub, a1_fn=stub,
    )
    # Compile the validator before measuring either cold or cached dispatch.
    clear_dispatch_validation_cache()
    decide()
    cold = []
    for _ in range(50):
        clear_dispatch_validation_cache()
        torch.cuda.synchronize()
        sample, decision = elapsed_ms(decide)
        assert decision.path == "a1" and not decision.validation_cached
        cold.append(sample)
    decide()
    warm_decision = [elapsed_ms(decide)[0] for _ in range(200)]
    warm_dispatch = [elapsed_ms(dispatch)[0] for _ in range(200)]
    result = {
        "length": length, "a1_kernel_total_reference_ms": kernel_ms,
        "cold_validation": distribution(cold),
        "cached_decision": distribution(warm_decision),
        "cached_dispatch_wrapper": distribution(warm_dispatch),
    }
    result["cold_percent_of_kernel"] = 100 * result["cold_validation"]["median_ms"] / kernel_ms
    result["cached_percent_of_kernel"] = 100 * result["cached_dispatch_wrapper"]["median_ms"] / kernel_ms
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=Path("results/phase4/generalization.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase4"))
    args = parser.parse_args()
    with args.matrix.open(newline="") as handle:
        matrix = list(csv.DictReader(handle))
    reference = {
        int(row["length"]): float(row["a1_median_ms"])
        for row in matrix
        if row["case_id"] in {
            "contract_t2k_uniform_fixed_sorted",
            "contract_t8k_uniform_fixed_sorted",
            "contract_t64k_uniform_fixed_sorted",
        }
    }
    rows = [benchmark(length, reference[length]) for length in (2048, 8192, 65536)]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "dispatch-overhead.json").write_text(
        json.dumps(rows, indent=2, sort_keys=True) + "\n"
    )
    with (args.output_dir / "dispatch-overhead.csv").open("w", newline="") as handle:
        fields = [
            "length", "a1_kernel_total_reference_ms", "cold_median_ms",
            "cold_p95_ms", "cold_percent_of_kernel", "cached_median_ms",
            "cached_p95_ms", "cached_percent_of_kernel",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "length": row["length"],
                "a1_kernel_total_reference_ms": row["a1_kernel_total_reference_ms"],
                "cold_median_ms": row["cold_validation"]["median_ms"],
                "cold_p95_ms": row["cold_validation"]["p95_ms"],
                "cold_percent_of_kernel": row["cold_percent_of_kernel"],
                "cached_median_ms": row["cached_dispatch_wrapper"]["median_ms"],
                "cached_p95_ms": row["cached_dispatch_wrapper"]["p95_ms"],
                "cached_percent_of_kernel": row["cached_percent_of_kernel"],
            })
    print(json.dumps(rows, sort_keys=True))


if __name__ == "__main__":
    main()

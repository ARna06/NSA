"""Synchronized 8K/64K original-versus-remediated A1 timing checks."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_bwd_preprocess, parallel_nsa_fwd

from phase2.profiling_matrix import ProfileCase, make_selection, validate_selection
from phase3.a1.implementation import build_reverse_query_map, launch_a1_dkv
from phase3.remediation.implementation import (
    A1_DEVELOPMENT_FLAG,
    A1_REMEDIATION_FLAG,
    parallel_nsa_bwd_a1_selected,
)
from phase3.a1.implementation import _launch_dq


WARMUPS = 3
SAMPLES = 7
ROUNDS = 3


def distribution(samples: list[float]) -> dict:
    values = torch.tensor(samples, dtype=torch.float64)
    mean = statistics.fmean(samples)
    return {
        "median_ms": float(values.quantile(0.5)),
        "p80_ms": float(values.quantile(0.8)),
        "p95_ms": float(values.quantile(0.95)),
        "min_ms": min(samples), "max_ms": max(samples), "mean_ms": mean,
        "cv_percent": 100 * statistics.stdev(samples) / mean,
        "samples_ms": samples,
    }


def measure(fn) -> dict:
    for _ in range(WARMUPS):
        value = fn()
        del value
    torch.cuda.synchronize()
    samples = []
    for _ in range(SAMPLES):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        value = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del value
    return distribution(samples)


def make_inputs(length: int):
    case = ProfileCase(
        f"t{length // 1024}k_uniform_fixed_sorted", length, "uniform", "fixed", "sorted",
        query_heads=64, kv_heads=4, qk_dim=192, value_dim=128,
        block_size=64, topk=16, seed=9000 + length,
    )
    torch.manual_seed(case.seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, length, 64, 192), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, length, 4, 192), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, length, 4, 128), device=device, dtype=torch.bfloat16)
    do = torch.randn((1, length, 64, 128), device=device, dtype=torch.bfloat16)
    indices, counts = make_selection(case, device)
    if not validate_selection(case, indices, counts)["pass"]:
        raise RuntimeError("selection validation failed")
    scale = 192**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    return q, k, v, do, indices, counts, o, lse, scale


def benchmark(length: int) -> list[dict]:
    q, k, v, do, indices, counts, o, lse, scale = make_inputs(length)
    delta = parallel_nsa_bwd_preprocess(o, do)
    reverse_map = build_reverse_query_map(
        indices, counts, 64, trusted_validated_indices=True
    )
    functions = {
        "original_total": lambda: parallel_nsa_bwd_a1_selected(
            q, k, v, o, lse, do, indices, counts, 64, scale,
            variant="original", development_flag=A1_DEVELOPMENT_FLAG,
            trusted_validated_indices=True,
        ),
        "deferred_total": lambda: parallel_nsa_bwd_a1_selected(
            q, k, v, o, lse, do, indices, counts, 64, scale,
            variant="deferred_map", development_flag=A1_REMEDIATION_FLAG,
            trusted_validated_indices=True,
        ),
        "reverse_map_preprocessing": lambda: build_reverse_query_map(
            indices, counts, 64, trusted_validated_indices=True
        ),
        "dq": lambda: _launch_dq(
            q, k, v, lse, delta, do, indices, counts, 64, scale
        ),
        "dk_dv": lambda: launch_a1_dkv(
            q, k, v, lse, delta, do, reverse_map, 64, scale
        ),
    }
    per_round = {name: [] for name in functions}
    for _ in range(ROUNDS):
        for name, fn in functions.items():
            per_round[name].append(measure(fn))
    rows = []
    for name, rounds in per_round.items():
        samples = [sample for round_ in rounds for sample in round_["samples_ms"]]
        summary = distribution(samples)
        rows.append({
            "length": length, "pattern": "uniform", "count_mode": "fixed",
            "index_order": "sorted", "component": name,
            "rounds": ROUNDS, "warmups_per_round": WARMUPS,
            "samples_per_round": SAMPLES,
            **{key: value for key, value in summary.items() if key != "samples_ms"},
            "round_medians_ms": json.dumps([round_["median_ms"] for round_ in rounds]),
            "raw_samples_ms": json.dumps(samples),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for length in (8192, 65536):
        rows.extend(benchmark(length))
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print({key: row[key] for key in ("length", "component", "median_ms", "cv_percent")})


if __name__ == "__main__":
    main()

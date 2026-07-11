"""Counter-free CUDA-event scaling and skew measurements."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import (
    parallel_nsa_block_mask,
    parallel_nsa_bwd,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)

from phase1.selected_attention_stages import launch_dkv, launch_dq
from phase2.profiling_matrix import ProfileCase, make_selection, validate_selection
from phase3.a1.implementation import build_reverse_query_map, launch_a1_dkv
from phase3.remediation.implementation import (
    A1_REMEDIATION_FLAG,
    parallel_nsa_bwd_a1_selected,
)


WARMUPS = 3
SAMPLES = 10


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
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        value = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del value
    return distribution(samples)


def make_inputs(case: ProfileCase):
    torch.manual_seed(case.seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, case.length, 64, 192), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, case.length, 4, 192), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, case.length, 4, 128), device=device, dtype=torch.bfloat16)
    do = torch.randn((1, case.length, 64, 128), device=device, dtype=torch.bfloat16)
    indices, counts = make_selection(case, device)
    validation = validate_selection(case, indices, counts)
    if not validation["pass"]:
        raise RuntimeError(f"selection validation failed: {validation}")
    scale = 192**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    return q, k, v, do, indices, counts, o, lse, scale, validation


def benchmark_case(case: ProfileCase) -> dict:
    q, k, v, do, indices, counts, o, lse, scale, validation = make_inputs(case)
    delta = parallel_nsa_bwd_preprocess(o, do)
    block_mask = parallel_nsa_block_mask(indices, counts, None, 64)
    reverse_map = build_reverse_query_map(
        indices, counts, 64, trusted_validated_indices=True
    )
    torch.cuda.synchronize()
    functions = {
        "baseline_total": lambda: parallel_nsa_bwd(
            q, k, v, o, lse, do, indices, counts, 64, scale
        ),
        "remediated_total": lambda: parallel_nsa_bwd_a1_selected(
            q, k, v, o, lse, do, indices, counts, 64, scale,
            variant="deferred_map", development_flag=A1_REMEDIATION_FLAG,
            trusted_validated_indices=True,
        ),
        "delta_preprocess": lambda: parallel_nsa_bwd_preprocess(o, do),
        "baseline_mask_preprocess": lambda: parallel_nsa_block_mask(
            indices, counts, None, 64
        ),
        "reverse_map_preprocess": lambda: build_reverse_query_map(
            indices, counts, 64, trusted_validated_indices=True
        ),
        "dq_group": lambda: launch_dq(
            q, k, v, lse, delta, do, indices, counts, 64, scale
        ),
        "baseline_dk_dv_group": lambda: launch_dkv(
            q, k, v, lse, delta, do, block_mask, 64, scale
        ),
        "remediated_dk_dv_group": lambda: launch_a1_dkv(
            q, k, v, lse, delta, do, reverse_map, 64, scale
        ),
    }
    timings = {name: measure(fn) for name, fn in functions.items()}
    return {
        "case_id": case.case_id, "length": case.length, "pattern": case.pattern,
        "count_mode": case.count_mode, "index_order": case.index_order,
        "seed": case.seed, "selection_validation": validation,
        "edge_count": reverse_map.edge_count,
        "persistent_map_bytes": reverse_map.persistent_bytes,
        "protocol": {"warmups": WARMUPS, "samples": SAMPLES, "cuda_events": True},
        "timings": timings,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for length in (8192, 16384, 32768, 65536):
        for pattern in ("uniform", "local", "sink"):
            case = ProfileCase(
                f"t{length // 1024}k_{pattern}_fixed_sorted", length, pattern,
                "fixed", "sorted", query_heads=64, kv_heads=4, qk_dim=192,
                value_dim=128, block_size=64, topk=16, seed=9000 + length,
            )
            row = benchmark_case(case)
            rows.append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
            print(json.dumps({
                "case_id": row["case_id"],
                "baseline_total_ms": row["timings"]["baseline_total"]["median_ms"],
                "remediated_total_ms": row["timings"]["remediated_total"]["median_ms"],
            }), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

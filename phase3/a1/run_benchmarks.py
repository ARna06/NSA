"""Gate 3 synchronized baseline-versus-A1 benchmark and workspace harness."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import torch
from native_sparse_attention.ops.parallel import (
    parallel_nsa_block_mask,
    parallel_nsa_bwd,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)

from phase1.selected_attention_stages import launch_dkv, launch_dq
from phase2.profiling_matrix import ProfileCase, make_selection, validate_selection
from phase3.a1.implementation import (
    A1_DEVELOPMENT_FLAG,
    build_reverse_query_map,
    launch_a1_dkv,
    parallel_nsa_bwd_a1,
)


WARMUP = 3
SAMPLES = 7
ROUNDS = 3


def distribution(values: list[float]) -> dict:
    tensor = torch.tensor(values, dtype=torch.float64)
    mean = statistics.fmean(values)
    return {
        "median_ms": float(tensor.quantile(0.5)),
        "p80_ms": float(tensor.quantile(0.8)),
        "p95_ms": float(tensor.quantile(0.95)),
        "min_ms": min(values), "max_ms": max(values),
        "mean_ms": mean,
        "cv_percent": 100 * statistics.stdev(values) / mean if len(values) > 1 else 0.0,
        "samples_ms": values,
    }


def measure(fn: Callable[[], object]) -> dict:
    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(SAMPLES):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    return distribution(values)


def inputs(case: ProfileCase):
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
    return q, k, v, do, indices, counts, validation


def compile_shape(length: int) -> None:
    case = ProfileCase(
        f"compile_{length}", length, "uniform", "fixed", "sorted",
        query_heads=64, kv_heads=4, qk_dim=192, value_dim=128,
        block_size=64, topk=16, seed=9000 + length,
    )
    q, k, v, do, indices, counts, _ = inputs(case)
    scale = 192**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    parallel_nsa_bwd(q, k, v, o, lse, do, indices, counts, 64, scale)
    reverse_map = build_reverse_query_map(indices, counts, validate=True)
    parallel_nsa_bwd_a1(
        q, k, v, o, lse, do, indices, counts, 64, scale,
        development_flag=A1_DEVELOPMENT_FLAG, reverse_map=reverse_map,
    )
    torch.cuda.synchronize()


def measure_workspace(fn: Callable[[], object]) -> dict:
    torch.cuda.synchronize()
    allocated_before = torch.cuda.memory_allocated()
    reserved_before = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    value = fn()
    torch.cuda.synchronize()
    result = {
        "allocated_before_bytes": allocated_before,
        "reserved_before_bytes": reserved_before,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "peak_incremental_allocated_bytes": max(0, torch.cuda.max_memory_allocated() - allocated_before),
        "peak_incremental_reserved_bytes": max(0, torch.cuda.max_memory_reserved() - reserved_before),
    }
    return result, value


def benchmark_case(case: ProfileCase) -> dict:
    q, k, v, do, indices, counts, selection_validation = inputs(case)
    scale = 192**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    delta = parallel_nsa_bwd_preprocess(o, do)
    block_mask = parallel_nsa_block_mask(indices, counts, None, 64)
    reverse_map = build_reverse_query_map(indices, counts, validate=True)
    torch.cuda.synchronize()

    functions = {
        "baseline_total": lambda: parallel_nsa_bwd(q, k, v, o, lse, do, indices, counts, 64, scale),
        "reverse_map_preprocessing": lambda: build_reverse_query_map(
            indices, counts, 64, trusted_validated_indices=True
        ),
        "dq": lambda: launch_dq(q, k, v, lse, delta, do, indices, counts, 64, scale),
        "baseline_dk_dv": lambda: launch_dkv(q, k, v, lse, delta, do, block_mask, 64, scale),
        "a1_dk_dv": lambda: launch_a1_dkv(q, k, v, lse, delta, do, reverse_map, 64, scale),
        "a1_total": lambda: parallel_nsa_bwd_a1(
            q, k, v, o, lse, do, indices, counts, 64, scale,
            development_flag=A1_DEVELOPMENT_FLAG,
            trusted_validated_indices=True,
        ),
    }
    rounds = []
    for round_index in range(ROUNDS):
        timings = {name: measure(fn) for name, fn in functions.items()}
        rounds.append({"round": round_index + 1, "timings": timings})

    combined = {}
    for name in functions:
        samples = [sample for round_ in rounds for sample in round_["timings"][name]["samples_ms"]]
        combined[name] = distribution(samples) | {
            "round_medians_ms": [round_["timings"][name]["median_ms"] for round_ in rounds]
        }

    map_workspace, map_value = measure_workspace(
        lambda: build_reverse_query_map(indices, counts, 64, trusted_validated_indices=True)
    )
    map_workspace.update({
        "persistent_bytes": map_value.persistent_bytes,
        "edge_count": map_value.edge_count,
        "offset_bytes": map_value.offsets.numel() * map_value.offsets.element_size(),
        "query_id_bytes": map_value.query_ids.numel() * map_value.query_ids.element_size(),
    })
    del map_value
    baseline_workspace, baseline_value = measure_workspace(functions["baseline_total"])
    del baseline_value
    a1_workspace, a1_value = measure_workspace(functions["a1_total"])
    del a1_value

    return {
        "case_id": case.case_id, "length": case.length, "pattern": case.pattern,
        "count_mode": case.count_mode, "index_order": case.index_order,
        "seed": case.seed, "selection_validation": selection_validation,
        "config": {"num_warps": 4, "num_stages": 3, "autotune": False},
        "protocol": {"rounds": ROUNDS, "warmups": WARMUP, "samples_per_round": SAMPLES},
        "rounds": rounds, "timings": combined,
        "workspace": {"reverse_map": map_workspace, "baseline_total": baseline_workspace, "a1_total": a1_workspace},
        "improvement_percent": 100 * (combined["baseline_total"]["median_ms"] - combined["a1_total"]["median_ms"]) / combined["baseline_total"]["median_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for length in args.lengths:
        compile_shape(length)
        for pattern in ("uniform", "local", "sink"):
            case = ProfileCase(
                f"t{length // 1024}k_{pattern}_fixed_sorted", length, pattern,
                "fixed", "sorted", query_heads=64, kv_heads=4, qk_dim=192,
                value_dim=128, block_size=64, topk=16, seed=9000 + length,
            )
            start = time.perf_counter()
            result = benchmark_case(case)
            result["wall_runtime_seconds"] = time.perf_counter() - start
            results.append(result)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
            print(json.dumps({
                "case_id": result["case_id"],
                "baseline_total_ms": result["timings"]["baseline_total"]["median_ms"],
                "a1_total_ms": result["timings"]["a1_total"]["median_ms"],
                "improvement_percent": result["improvement_percent"],
            }), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

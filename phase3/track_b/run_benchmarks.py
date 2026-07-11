"""Track B padded-kernel timing and workspace benchmark."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_bwd_preprocess, parallel_nsa_fwd

from phase1.selected_attention_stages import launch_dq
from phase2.profiling_matrix import ProfileCase, make_selection, validate_selection
from phase3.a1.implementation import build_reverse_query_map
from phase3.track_b.implementation import (
    TRACK_B_DEVELOPMENT_FLAG,
    launch_track_b_dkv,
    parallel_nsa_bwd_track_b,
)


WARMUPS, SAMPLES, ROUNDS = 3, 7, 3


def distribution(samples):
    values = torch.tensor(samples, dtype=torch.float64)
    mean = statistics.fmean(samples)
    return {
        "median_ms": float(values.quantile(0.5)), "p80_ms": float(values.quantile(0.8)),
        "p95_ms": float(values.quantile(0.95)), "min_ms": min(samples), "max_ms": max(samples),
        "cv_percent": 100 * statistics.stdev(samples) / mean, "samples_ms": samples,
    }


def measure(fn):
    for _ in range(WARMUPS):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(SAMPLES):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record(); fn(); end.record(); end.synchronize()
        samples.append(start.elapsed_time(end))
    return distribution(samples)


def measure_wall(fn):
    for _ in range(WARMUPS):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(SAMPLES):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return distribution(samples)


def make_inputs(length, gqa):
    case = ProfileCase(
        f"equal_d128_gqa{gqa}_t{length // 1024}k_uniform_fixed", length,
        "uniform", "fixed", "sorted", query_heads=4 * gqa, kv_heads=4,
        qk_dim=128, value_dim=128, block_size=64, topk=16,
        seed=19000 + length + gqa,
    )
    torch.manual_seed(case.seed)
    q = torch.randn((1, length, 4 * gqa, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, length, 4, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    do = torch.randn((1, length, 4 * gqa, 128), device="cuda", dtype=torch.bfloat16)
    indices, counts = make_selection(case, "cuda")
    validation = validate_selection(case, indices, counts)
    if not validation["pass"]:
        raise RuntimeError(validation)
    return case, q, k, v, do, indices, counts, validation


def workspace(fn):
    torch.cuda.synchronize(); before = torch.cuda.memory_allocated(); reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats(); value = fn(); torch.cuda.synchronize()
    result = {
        "peak_incremental_allocated_bytes": max(0, torch.cuda.max_memory_allocated() - before),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "reserved_before_bytes": reserved,
    }
    return result, value


def run_case(length, gqa):
    case, q, k, v, do, indices, counts, validation = make_inputs(length, gqa)
    scale = 128**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    delta = parallel_nsa_bwd_preprocess(o, do)
    reverse_map = build_reverse_query_map(indices, counts, 64, validate=True)
    functions = {
        "reverse_map_preprocessing": lambda: build_reverse_query_map(indices, counts, 64, trusted_validated_indices=True),
        "dq": lambda: launch_dq(q, k, v, lse, delta, do, indices, counts, 64, scale),
        "dk_dv": lambda: launch_track_b_dkv(q, k, v, lse, delta, do, reverse_map, 64, scale),
        "total_backward": lambda: parallel_nsa_bwd_track_b(
            q, k, v, o, lse, do, indices, counts, 64, scale,
            development_flag=TRACK_B_DEVELOPMENT_FLAG, trusted_validated_indices=True,
        ),
    }
    # Compile every launch before timing.
    for fn in functions.values(): fn()
    torch.cuda.synchronize()
    rounds = []
    for round_index in range(ROUNDS):
        rounds.append({
            "round": round_index + 1,
            "timings": {name: measure(fn) for name, fn in functions.items()},
            "total_backward_wall": measure_wall(functions["total_backward"]),
        })
    combined = {}
    for name in functions:
        raw = [sample for round_ in rounds for sample in round_["timings"][name]["samples_ms"]]
        combined[name] = distribution(raw) | {"round_medians_ms": [round_["timings"][name]["median_ms"] for round_ in rounds]}
    wall_raw = [sample for round_ in rounds for sample in round_["total_backward_wall"]["samples_ms"]]
    combined["total_backward_wall"] = distribution(wall_raw) | {
        "round_medians_ms": [round_["total_backward_wall"]["median_ms"] for round_ in rounds]
    }
    map_workspace, map_value = workspace(functions["reverse_map_preprocessing"])
    map_workspace.update({"persistent_bytes": map_value.persistent_bytes, "edge_count": map_value.edge_count})
    del map_value
    total_workspace, total_value = workspace(functions["total_backward"])
    del total_value
    return {
        "case_id": case.case_id, "length": length, "gqa_ratio": gqa,
        "selection_validation": validation, "seed": case.seed,
        "mechanism": {"padded_gqa": 16, "useful_lane_fraction": gqa / 16, "wasted_padded_fraction": 1 - gqa / 16, "num_warps": 4, "num_stages": 3, "autotune": False},
        "protocol": {"rounds": ROUNDS, "warmups": WARMUPS, "samples_per_round": SAMPLES},
        "rounds": rounds, "timings": combined,
        "workspace": {"reverse_map": map_workspace, "total_backward": total_workspace},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); results = []
    for length in (8192, 32768):
        for gqa in (1, 2, 4, 8):
            result = run_case(length, gqa); results.append(result)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
            print(json.dumps({"case_id": result["case_id"], "total_ms": result["timings"]["total_backward"]["median_ms"], "dk_dv_ms": result["timings"]["dk_dv"]["median_ms"]}), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Reproduce the original A1 64K peak with a strict warm measurement."""

from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_fwd

from phase2.profiling_matrix import ProfileCase, make_selection, validate_selection
from phase3.a1.implementation import A1_DEVELOPMENT_FLAG, parallel_nsa_bwd_a1


LENGTH = 65536


def make_inputs():
    case = ProfileCase(
        "t64k_uniform_fixed_sorted", LENGTH, "uniform", "fixed", "sorted",
        query_heads=64, kv_heads=4, qk_dim=192, value_dim=128,
        block_size=64, topk=16, seed=9000 + LENGTH,
    )
    torch.manual_seed(case.seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, LENGTH, 64, 192), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, LENGTH, 4, 192), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, LENGTH, 4, 128), device=device, dtype=torch.bfloat16)
    do = torch.randn((1, LENGTH, 64, 128), device=device, dtype=torch.bfloat16)
    indices, counts = make_selection(case, device)
    validation = validate_selection(case, indices, counts)
    if not validation["pass"]:
        raise RuntimeError(f"selection validation failed: {validation}")
    scale = 192**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    return q, k, v, do, indices, counts, o, lse, scale


def run_backward(values):
    q, k, v, do, indices, counts, o, lse, scale = values
    return parallel_nsa_bwd_a1(
        q, k, v, o, lse, do, indices, counts, 64, scale,
        development_flag=A1_DEVELOPMENT_FLAG,
        trusted_validated_indices=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = make_inputs()

    # Compile every kernel and allocation path before measuring.
    warm = run_backward(values)
    torch.cuda.synchronize()
    del warm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    rows = []
    for repetition in range(1, 4):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        reserved_before = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        result = run_backward(values)
        torch.cuda.synchronize()
        reverse_map = result[3]
        row = {
            "variant": "original_a1",
            "repetition": repetition,
            "length": LENGTH,
            "allocated_before_bytes": allocated_before,
            "reserved_before_bytes": reserved_before,
            "allocated_after_bytes": torch.cuda.memory_allocated(),
            "reserved_after_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "peak_incremental_allocated_bytes": torch.cuda.max_memory_allocated() - allocated_before,
            "peak_incremental_reserved_bytes": torch.cuda.max_memory_reserved() - reserved_before,
            "explicit_workspace_bytes": reverse_map.persistent_bytes,
            "reverse_map_offsets_bytes": reverse_map.offsets.numel() * reverse_map.offsets.element_size(),
            "reverse_map_query_ids_bytes": reverse_map.query_ids.numel() * reverse_map.query_ids.element_size(),
            "edge_count": reverse_map.edge_count,
        }
        del result, reverse_map
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        row["allocated_after_release_bytes"] = torch.cuda.memory_allocated()
        row["reserved_after_release_bytes"] = torch.cuda.memory_reserved()
        rows.append(row)
        print(row, flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

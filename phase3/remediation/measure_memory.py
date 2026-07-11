"""Post-warmup baseline/original/remediated 64K allocation measurements."""

from __future__ import annotations

import argparse
import csv
import gc
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_bwd

from phase3.remediation.implementation import (
    A1_DEVELOPMENT_FLAG,
    A1_REMEDIATION_FLAG,
    parallel_nsa_bwd_a1_selected,
)
from phase3.remediation.measure_original import make_inputs


CEILING_BYTES = 3088 * 2**20


def run(values, variant: str):
    q, k, v, do, indices, counts, o, lse, scale = values
    if variant == "baseline_fla":
        return parallel_nsa_bwd(q, k, v, o, lse, do, indices, counts, 64, scale)
    flag = A1_DEVELOPMENT_FLAG if variant == "original" else A1_REMEDIATION_FLAG
    return parallel_nsa_bwd_a1_selected(
        q, k, v, o, lse, do, indices, counts, 64, scale,
        variant=variant, development_flag=flag, trusted_validated_indices=True,
    )


def clean() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = make_inputs()

    # Compile and exercise each path before resetting statistics.
    for variant in ("baseline_fla", "original", "deferred_map"):
        warm = run(values, variant)
        torch.cuda.synchronize()
        del warm
        clean()

    rows = []
    for variant in ("baseline_fla", "original", "deferred_map"):
        for repetition in range(1, 4):
            clean()
            allocated_before = torch.cuda.memory_allocated()
            reserved_before = torch.cuda.memory_reserved()
            torch.cuda.reset_peak_memory_stats()
            result = run(values, variant)
            torch.cuda.synchronize()
            peak_allocated = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()
            reverse_map = result[3] if variant != "baseline_fla" else None
            row = {
                "variant": variant, "repetition": repetition, "length": 65536,
                "allocated_before_bytes": allocated_before,
                "reserved_before_bytes": reserved_before,
                "allocated_after_bytes": torch.cuda.memory_allocated(),
                "reserved_after_bytes": torch.cuda.memory_reserved(),
                "peak_allocated_bytes": peak_allocated,
                "peak_reserved_bytes": peak_reserved,
                "peak_incremental_allocated_bytes": peak_allocated - allocated_before,
                "peak_incremental_reserved_bytes": peak_reserved - reserved_before,
                "explicit_workspace_bytes": reverse_map.persistent_bytes if reverse_map else 0,
                "reverse_map_offsets_bytes": (
                    reverse_map.offsets.numel() * reverse_map.offsets.element_size()
                    if reverse_map else 0
                ),
                "reverse_map_query_ids_bytes": (
                    reverse_map.query_ids.numel() * reverse_map.query_ids.element_size()
                    if reverse_map else 0
                ),
                "edge_count": reverse_map.edge_count if reverse_map else 0,
                "ceiling_bytes": CEILING_BYTES,
                "ceiling_margin_bytes": CEILING_BYTES - (peak_allocated - allocated_before),
                "ceiling_pass": peak_allocated - allocated_before <= CEILING_BYTES,
            }
            del result, reverse_map
            clean()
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

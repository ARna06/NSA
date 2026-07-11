"""Derive reverse-map KV-owner degree distributions from fixed inputs."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

import torch

from phase2.profiling_matrix import ProfileCase, make_selection, validate_selection
from phase3.a1.implementation import build_reverse_query_map


def main() -> None:
    output = Path("results/phase3/remediation/counter-free-profile/owner-load-distribution.csv")
    rows = []
    for length in (8192, 16384, 32768, 65536):
        for pattern in ("uniform", "local", "sink"):
            case = ProfileCase(
                f"t{length // 1024}k_{pattern}_fixed_sorted", length, pattern,
                "fixed", "sorted", query_heads=64, kv_heads=4, qk_dim=192,
                value_dim=128, block_size=64, topk=16, seed=9000 + length,
            )
            indices, counts = make_selection(case, torch.device("cuda:0"))
            if not validate_selection(case, indices, counts)["pass"]:
                raise RuntimeError("selection validation failed")
            reverse_map = build_reverse_query_map(
                indices, counts, 64, trusted_validated_indices=True
            )
            degrees = (reverse_map.offsets[..., 1:] - reverse_map.offsets[..., :-1]).flatten().cpu().to(torch.float64)
            mean = float(degrees.mean())
            rows.append({
                "evidence": "statically derived", "length": length,
                "pattern": pattern, "owners": degrees.numel(),
                "edges": reverse_map.edge_count, "mean_edges_per_owner": mean,
                "median_edges_per_owner": float(degrees.quantile(0.5)),
                "p95_edges_per_owner": float(degrees.quantile(0.95)),
                "p99_edges_per_owner": float(degrees.quantile(0.99)),
                "max_edges_per_owner": int(degrees.max()),
                "owner_degree_cv_percent": 100 * float(degrees.std()) / mean,
                "nonempty_owner_percent": 100 * float((degrees > 0).sum()) / degrees.numel(),
                "max_to_mean_ratio": float(degrees.max()) / mean,
            })
            del indices, counts, reverse_map, degrees
            torch.cuda.empty_cache()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

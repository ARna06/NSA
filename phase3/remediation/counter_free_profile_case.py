"""Warmed NVTX ranges for baseline and deferred-map A1 Nsight timelines."""

from __future__ import annotations

import argparse

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_bwd

from phase2.profiling_matrix import ProfileCase
from phase3.a1.run_benchmarks import inputs
from phase3.remediation.implementation import (
    A1_REMEDIATION_FLAG,
    parallel_nsa_bwd_a1_selected,
)
from native_sparse_attention.ops.parallel import parallel_nsa_fwd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--pattern", choices=("uniform", "sink"), required=True)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    case = ProfileCase(
        f"counter_free_{args.length}_{args.pattern}", args.length, args.pattern,
        "fixed", "sorted", query_heads=64, kv_heads=4, qk_dim=192,
        value_dim=128, block_size=64, topk=16, seed=9000 + args.length,
    )
    q, k, v, do, indices, counts, _ = inputs(case)
    scale = 192**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)

    def baseline():
        return parallel_nsa_bwd(q, k, v, o, lse, do, indices, counts, 64, scale)

    def remediated():
        return parallel_nsa_bwd_a1_selected(
            q, k, v, o, lse, do, indices, counts, 64, scale,
            variant="deferred_map", development_flag=A1_REMEDIATION_FLAG,
            trusted_validated_indices=True,
        )

    for _ in range(3):
        baseline()
        remediated()
    torch.cuda.synchronize()
    for label, fn in (("baseline_warmed", baseline), ("remediated_a1_warmed", remediated)):
        torch.cuda.nvtx.range_push(label)
        for _ in range(args.iterations):
            value = fn()
            del value
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()

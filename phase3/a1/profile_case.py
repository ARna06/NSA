"""Capture warmed baseline and A1 NVTX ranges for Nsight Systems."""

from __future__ import annotations

import argparse

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_bwd, parallel_nsa_fwd

from phase2.profiling_matrix import ProfileCase
from phase3.a1.implementation import A1_DEVELOPMENT_FLAG, parallel_nsa_bwd_a1
from phase3.a1.run_benchmarks import compile_shape, inputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--pattern", choices=("uniform", "sink"), required=True)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    compile_shape(args.length)
    case = ProfileCase(
        f"profile_{args.length}_{args.pattern}", args.length, args.pattern,
        "fixed", "sorted", query_heads=64, kv_heads=4, qk_dim=192,
        value_dim=128, block_size=64, topk=16, seed=9000 + args.length,
    )
    q, k, v, do, indices, counts, _ = inputs(case)
    scale = 192**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    baseline = lambda: parallel_nsa_bwd(q, k, v, o, lse, do, indices, counts, 64, scale)
    a1 = lambda: parallel_nsa_bwd_a1(
        q, k, v, o, lse, do, indices, counts, 64, scale,
        development_flag=A1_DEVELOPMENT_FLAG, trusted_validated_indices=True,
    )
    for _ in range(3):
        baseline()
        a1()
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_push("phase3_baseline_warmed")
    for _ in range(args.iterations):
        baseline()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()

    torch.cuda.nvtx.range_push("phase3_a1_warmed")
    for _ in range(args.iterations):
        a1()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()

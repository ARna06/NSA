"""Warmed Track B NVTX target for Nsys/NCU."""

from __future__ import annotations

import argparse

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_fwd

from phase3.track_b.implementation import TRACK_B_DEVELOPMENT_FLAG, parallel_nsa_bwd_track_b
from phase3.track_b.run_benchmarks import make_inputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--gqa", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    _, q, k, v, do, indices, counts, _ = make_inputs(args.length, args.gqa)
    scale = 128**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    fn = lambda: parallel_nsa_bwd_track_b(
        q, k, v, o, lse, do, indices, counts, 64, scale,
        development_flag=TRACK_B_DEVELOPMENT_FLAG, trusted_validated_indices=True,
    )
    for _ in range(3): fn()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("track_b_warmed")
    for _ in range(args.iterations): fn()
    torch.cuda.nvtx.range_pop(); torch.cuda.synchronize()


if __name__ == "__main__":
    main()

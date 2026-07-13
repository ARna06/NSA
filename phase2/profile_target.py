"""Small NVTX-marked workload for Phase 2B profiler development."""

from __future__ import annotations

import argparse

import torch

from native_sparse_attention.ops.parallel import (
    parallel_nsa_block_mask,
    parallel_nsa_bwd,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)

from phase1.selected_attention_stages import launch_dkv, launch_dq
from phase2.profiling_matrix import ProfileCase, make_selection


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, choices=(2048, 4096, 8192, 16384, 32768, 65536), default=2048)
    parser.add_argument("--pattern", choices=("uniform", "local", "sink"), default="uniform")
    parser.add_argument("--count-mode", choices=("fixed", "variable"), default="fixed")
    parser.add_argument("--index-order", choices=("sorted", "unsorted"), default="sorted")
    parser.add_argument("--stage", choices=("forward", "preprocessing", "dq", "dk_dv", "backward_total"), default="dk_dv")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=1)
    args = parser.parse_args()

    case = ProfileCase(
        case_id="profile_target", length=args.length, pattern=args.pattern,
        count_mode=args.count_mode, index_order=args.index_order, role="diagnostic",
        seed=9000 + args.length,
    )
    torch.manual_seed(case.seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, case.length, case.query_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, case.length, case.kv_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, case.length, case.kv_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    upstream = torch.randn((1, case.length, case.query_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    indices, counts = make_selection(case, device)
    scale = case.qk_dim**-0.5
    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, case.block_size, scale)
    delta = parallel_nsa_bwd_preprocess(output, upstream)
    block_mask = parallel_nsa_block_mask(indices, counts, None, case.block_size)

    functions = {
        "forward": lambda: parallel_nsa_fwd(q, k, v, indices, counts, case.block_size, scale),
        "preprocessing": lambda: (
            parallel_nsa_bwd_preprocess(output, upstream),
            parallel_nsa_block_mask(indices, counts, None, case.block_size),
        ),
        "dq": lambda: launch_dq(q, k, v, lse, delta, upstream, indices, counts, case.block_size, scale),
        "dk_dv": lambda: launch_dkv(q, k, v, lse, delta, upstream, block_mask, case.block_size, scale),
        "backward_total": lambda: parallel_nsa_bwd(
            q, k, v, output, lse, upstream, indices, counts, case.block_size, scale
        ),
    }
    function = functions[args.stage]
    for _ in range(args.warmup):
        function()
    torch.cuda.synchronize(device)
    torch.cuda.nvtx.range_push(f"phase2b_{args.stage}")
    for _ in range(args.iterations):
        function()
    torch.cuda.nvtx.range_pop()
    torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()

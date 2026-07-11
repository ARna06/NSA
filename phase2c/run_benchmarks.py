"""Run oracle-gated Phase 2C backward benchmarks in one implementation environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from phase2c.common import ComparisonCase, benchmark_cases, make_inputs, measure, tensor_bytes


def requested_cases() -> list[ComparisonCase]:
    return [
        case for case in benchmark_cases()
        if (case.pattern == "uniform" and case.count_mode == "fixed") or case.length == 65536
    ]


def support(implementation: str, case: ComparisonCase) -> tuple[bool, str | None]:
    if implementation == "fsa" and case.qk_dim != case.value_dim:
        return False, "FSA requires Dqk == Dv"
    if implementation == "fla" and case.gqa_ratio < 16:
        return False, "FLA dK/dV requires GQA >= 16"
    return True, None


def peak_workspace(fn, persistent_bytes: int) -> dict:
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return {
        "persistent_bytes": persistent_bytes,
        "peak_incremental_bytes": max(0, torch.cuda.max_memory_allocated() - baseline),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def benchmark_fla(case: ComparisonCase) -> dict:
    from native_sparse_attention.ops.parallel import (
        parallel_nsa_block_mask, parallel_nsa_bwd, parallel_nsa_bwd_preprocess, parallel_nsa_fwd,
    )
    from phase1.selected_attention_stages import launch_dkv, launch_dq

    q, k, v, do, indices, counts = make_inputs(case)
    scale = case.qk_dim**-0.5
    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, case.block_size, scale)
    delta = parallel_nsa_bwd_preprocess(output, do)
    reverse_mask = parallel_nsa_block_mask(indices, counts, None, case.block_size)
    torch.cuda.synchronize()
    total = lambda: parallel_nsa_bwd(q, k, v, output, lse, do, indices, counts, case.block_size, scale)
    preprocess = lambda: (
        parallel_nsa_bwd_preprocess(output, do),
        parallel_nsa_block_mask(indices, counts, None, case.block_size),
    )
    dq = lambda: launch_dq(q, k, v, lse, delta, do, indices, counts, case.block_size, scale)
    dkdv = lambda: launch_dkv(q, k, v, lse, delta, do, reverse_mask, case.block_size, scale)
    return {
        "timing": measure(total), "preprocessing": measure(preprocess),
        "dq": measure(dq), "dk_dv": measure(dkdv),
        "workspace": peak_workspace(total, tensor_bytes((delta, reverse_mask))),
    }


def benchmark_fsa(case: ComparisonCase) -> dict:
    from fsa.ops.FSA_topk_sparse_attention import (
        _topk_sparse_attention_bwd_opt, _topk_sparse_attention_fwd_opt,
        build_block_to_token_triton,
    )

    q4, k4, v4, do4, indices, counts = make_inputs(case)
    q, k, v, do = q4[0], k4[0], v4[0], do4[0]
    topk_idx = indices[0].permute(1, 0, 2).to(torch.int32).contiguous()
    cu = torch.tensor([0, case.length], device=q.device, dtype=torch.int32)
    scale = case.qk_dim**-0.5
    output, lse, permute = _topk_sparse_attention_fwd_opt(
        q, k, v, topk_idx, case.block_size, cu, cu, case.length, case.length, scale
    )

    def prepare_reverse():
        real_num_blocks = (case.length + case.block_size - 1) // case.block_size
        num_blocks = max(real_num_blocks, case.topk)
        valid_lens_all = torch.stack([
            torch.bincount(topk_idx[head][topk_idx[head] >= 0], minlength=num_blocks)
            for head in range(case.kv_heads)
        ]).to(torch.int32)
        result = {
            "global_max_valid_tokens": valid_lens_all[:, 1:].max(),
            "num_blocks": num_blocks, "real_num_blocks": real_num_blocks,
            "valid_topk_idx_permuted_tile": [], "valid_lens_all": valid_lens_all,
            "valid_lens": [], "valid_start_indices": [],
        }
        for head in range(case.kv_heads):
            tile = torch.full((1, num_blocks, case.length), -1, dtype=torch.int32, device=q.device)
            build_block_to_token_triton(tile, topk_idx[head:head + 1], 0, num_blocks, padding_value=-1)
            selected = tile[tile != -1]
            valid_lens = valid_lens_all[head]
            starts = torch.nn.functional.pad(valid_lens.cumsum(0)[:-1], (1, 0), value=0)
            result["valid_topk_idx_permuted_tile"].append(selected)
            result["valid_lens"].append(valid_lens)
            result["valid_start_indices"].append(starts)
        return [result]

    torch.cuda.synchronize()
    total = lambda: _topk_sparse_attention_bwd_opt(
        output, do, lse, q, k, v, topk_idx, case.block_size, cu, cu,
        case.length, case.length, scale, permute,
    )
    timing = measure(total)
    preprocessing = measure(prepare_reverse)
    timing["end_to_end_including_preprocess_median_ms"] = (
        timing["end_to_end"]["median_ms"] + preprocessing["end_to_end"]["median_ms"]
    )
    return {
        "timing": timing,
        "preprocessing": preprocessing | {"native_backward_also_builds_topk_q_idx": True},
        "dq": {"separately_available": False}, "dk_dv": {"separately_available": False},
        "workspace": peak_workspace(total, tensor_bytes(permute)),
    }


def benchmark_flex(case: ComparisonCase) -> dict:
    from phase2c.flex_adapter import build_block_mask, run_flex

    q, k, v, do, indices, counts = make_inputs(case)
    q.requires_grad_(), k.requires_grad_(), v.requires_grad_()
    mask = build_block_mask(indices, counts, case.block_size)
    output = run_flex(q, k, v, mask, case.qk_dim**-0.5)
    backward = lambda: torch.autograd.grad(output, (q, k, v), do, retain_graph=True)
    torch.cuda.synchronize()
    preprocess = lambda: build_block_mask(indices, counts, case.block_size)
    preprocess_timing = measure(preprocess)
    timing = measure(backward)
    timing["end_to_end_including_preprocess_median_ms"] = (
        timing["end_to_end"]["median_ms"] + preprocess_timing["end_to_end"]["median_ms"]
    )
    return {
        "timing": timing, "preprocessing": preprocess_timing,
        "dq": {"separately_available": False}, "dk_dv": {"separately_available": False},
        "workspace": peak_workspace(backward, tensor_bytes(mask.as_tuple(flatten=False))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation", choices=("fla", "fsa", "flex"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-id")
    args = parser.parse_args()
    runner = {"fla": benchmark_fla, "fsa": benchmark_fsa, "flex": benchmark_flex}[args.implementation]
    results = []
    cases = requested_cases()
    if args.case_id is not None:
        cases = [case for case in cases if case.case_id == args.case_id]
        if not cases:
            raise ValueError(f"unknown case id: {args.case_id}")
    for case in cases:
        supported, reason = support(args.implementation, case)
        if not supported:
            result = case.payload() | {
                "implementation": args.implementation, "status": "unsupported", "reason": reason,
            }
        else:
            try:
                result = case.payload() | {
                    "implementation": args.implementation, "status": "pass", **runner(case),
                }
            except torch.OutOfMemoryError as error:
                torch.cuda.empty_cache()
                result = case.payload() | {
                    "implementation": args.implementation, "status": "oom", "reason": str(error),
                }
            except Exception as error:
                result = case.payload() | {
                    "implementation": args.implementation, "status": "error",
                    "reason": f"{type(error).__name__}: {error}",
                }
        results.append(result)
        print(json.dumps({
            "case_id": case.case_id, "implementation": args.implementation, "status": result["status"],
            "median_ms": result.get("timing", {}).get("end_to_end", {}).get("median_ms"),
        }), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
        try:
            torch.cuda.empty_cache()
        except torch.AcceleratorError:
            if len(cases) > 1:
                raise


if __name__ == "__main__":
    main()

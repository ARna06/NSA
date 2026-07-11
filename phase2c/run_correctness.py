"""Oracle-gated Phase 2C correctness comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from phase1.selected_attention_reference import selected_attention_reference
from phase2c.common import component_metrics, correctness_cases, make_inputs, passes


def oracle(case, q, k, v, do, indices, counts):
    q_ref = q.float().requires_grad_()
    k_ref = k.float().requires_grad_()
    v_ref = v.float().requires_grad_()
    output = selected_attention_reference(
        q_ref, k_ref, v_ref, indices, counts, case.block_size, case.qk_dim**-0.5
    )
    output.backward(do.float())
    return output, q_ref.grad, k_ref.grad, v_ref.grad


def run_flex(case, q, k, v, do, indices, counts):
    from phase2c.flex_adapter import build_block_mask, run_flex

    q.requires_grad_(), k.requires_grad_(), v.requires_grad_()
    mask = build_block_mask(indices, counts, case.block_size)
    output = run_flex(q, k, v, mask, case.qk_dim**-0.5)
    output.backward(do)
    return output, q.grad, k.grad, v.grad


def run_fsa(case, q, k, v, do, indices, counts):
    if case.qk_dim != case.value_dim:
        raise NotImplementedError("FSA requires Dqk == Dv")
    from fsa.ops.FSA_topk_sparse_attention import FSA_topk_sparse_attention

    q.requires_grad_(), k.requires_grad_(), v.requires_grad_()
    topk_idx = indices[0].permute(1, 0, 2).to(torch.int32).contiguous()
    cu_seqlens = torch.tensor([0, case.length], device=q.device, dtype=torch.int32)
    output = FSA_topk_sparse_attention(
        q[0], k[0], v[0], topk_idx, case.block_size, cu_seqlens, case.qk_dim**-0.5
    ).unsqueeze(0)
    output.backward(do)
    return output, q.grad, k.grad, v.grad


def run_fla(case, q, k, v, do, indices, counts):
    from native_sparse_attention.ops.parallel import (
        parallel_nsa_bwd, parallel_nsa_bwd_preprocess, parallel_nsa_fwd,
    )
    from phase1.selected_attention_stages import launch_dq

    output, lse = parallel_nsa_fwd(
        q, k, v, indices, counts, case.block_size, case.qk_dim**-0.5
    )
    delta = parallel_nsa_bwd_preprocess(output, do)
    dq = launch_dq(q, k, v, lse, delta, do, indices, counts, case.block_size, case.qk_dim**-0.5)
    if case.gqa_ratio < 16:
        return output, dq, None, None
    dq, dk, dv = parallel_nsa_bwd(
        q, k, v, output, lse, do, indices, counts, case.block_size, case.qk_dim**-0.5
    )
    return output, dq, dk, dv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation", choices=("fla", "fsa", "flex"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runner = {"fla": run_fla, "fsa": run_fsa, "flex": run_flex}[args.implementation]
    results = []
    for seed in (17, 41, 97):
        for case in correctness_cases(seed):
            q, k, v, do, indices, counts = make_inputs(case)
            reference = oracle(case, q, k, v, do, indices, counts)
            try:
                actual = runner(case, q, k, v, do, indices, counts)
                names = ("output", "dq", "dk", "dv")
                metrics = {
                    name: component_metrics(ref, value)
                    for name, ref, value in zip(names, reference, actual)
                    if value is not None
                }
                missing = [name for name, value in zip(names, actual) if value is None]
                status = "pass" if passes(metrics) and not missing else "unsupported_by_baseline"
                result = case.payload() | {
                    "implementation": args.implementation, "status": status,
                    "metrics": metrics, "unsupported_components": missing,
                }
            except NotImplementedError as error:
                result = case.payload() | {
                    "implementation": args.implementation, "status": "unsupported",
                    "reason": str(error), "metrics": {},
                }
            except Exception as error:
                result = case.payload() | {
                    "implementation": args.implementation, "status": "error",
                    "reason": f"{type(error).__name__}: {error}", "metrics": {},
                }
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
            torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

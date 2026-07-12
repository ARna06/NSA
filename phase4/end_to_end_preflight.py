"""Minimal broad-path Phase 4C preflight with call-reach instrumentation."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import torch

import native_sparse_attention.ops.parallel as parallel_module
from phase2.profiling_matrix import ProfileCase, make_selection
from phase4.dispatcher import get_last_dispatch_decision, nsa_backward_dispatch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "auto", "a1"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    length = 2048
    seed = 17
    torch.manual_seed(seed)
    q = torch.randn((1, length, 64, 192), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((1, length, 4, 192), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((1, length, 4, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    do = torch.randn((1, length, 64, 128), device="cuda", dtype=torch.bfloat16)
    gate = torch.ones((1, length, 64), device="cuda", dtype=torch.bfloat16)
    case = ProfileCase(
        "phase4c_preflight", length, "uniform", "fixed", "sorted",
        query_heads=64, kv_heads=4, qk_dim=192, value_dim=128,
        block_size=64, topk=16, seed=seed,
    )
    indices, counts = make_selection(case, "cuda")

    selected_forward_calls = 0
    original_selected_forward = parallel_module.parallel_nsa_fwd

    def tracked_selected_forward(*call_args, **call_kwargs):
        nonlocal selected_forward_calls
        selected_forward_calls += 1
        return original_selected_forward(*call_args, **call_kwargs)

    parallel_module.parallel_nsa_fwd = tracked_selected_forward
    payload = {
        "mode": args.mode,
        "seed": seed,
        "shape": {
            "batch": 1, "length": length, "Hq": 64, "Hkv": 4,
            "GQA": 16, "Dqk": 192, "Dv": 128, "block_size": 64,
            "topk": 16, "dtype": "torch.bfloat16",
        },
        "forward_completed": False,
        "backward_requested": False,
        "backward_completed": False,
    }
    try:
        with nsa_backward_dispatch(args.mode):
            output = parallel_module.parallel_nsa(
                q, k, v, None, gate, None, block_indices=indices,
                block_counts=counts, block_size=64, scale=192**-0.5,
            )
            payload["forward_completed"] = True
            payload["backward_requested"] = True
            torch.autograd.backward(output, do)
            payload["backward_completed"] = True
        payload["status"] = "pass"
    except Exception as error:
        payload.update(
            status="error",
            error_type=type(error).__name__,
            error_message=str(error),
            traceback=traceback.format_exc(),
        )
    finally:
        parallel_module.parallel_nsa_fwd = original_selected_forward

    decision = get_last_dispatch_decision()
    payload["selected_forward_calls"] = selected_forward_calls
    payload["backward_dispatch_reached"] = decision is not None
    payload["last_dispatch_decision"] = None if decision is None else {
        "path": decision.path, "mode": decision.mode,
        "reasons": list(decision.reasons),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "mode": args.mode, "status": payload["status"],
        "selected_forward_calls": selected_forward_calls,
        "backward_dispatch_reached": payload["backward_dispatch_reached"],
        "error_type": payload.get("error_type"),
    }, sort_keys=True))


if __name__ == "__main__":
    main()

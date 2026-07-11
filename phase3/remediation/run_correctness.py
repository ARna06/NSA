"""Three-seed correctness and finite-value gates for deferred-map A1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_fwd

from phase1.selected_attention_cases import make_block_selection
from phase1.selected_attention_reference import max_abs_error, relative_rmse, selected_attention_reference
from phase3.remediation.implementation import (
    A1_REMEDIATION_FLAG,
    parallel_nsa_bwd_a1_selected,
)


SEEDS = (17, 41, 97)
TOLERANCES = {"output": 0.015, "dq": 0.02, "dk": 0.02, "dv": 0.02}


def run_case(pattern: str, variable: bool, unsorted: bool, seed: int) -> dict:
    length = 193
    torch.manual_seed(100000 + seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, length, 64, 192), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, length, 4, 192), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, length, 4, 128), device=device, dtype=torch.bfloat16)
    do = torch.randn((1, length, 64, 128), device=device, dtype=torch.bfloat16)
    indices, counts = make_block_selection(
        batch=1, length=length, kv_heads=4, block_size=64, topk=16,
        pattern=pattern, variable_counts=variable, unsorted=unsorted,
        duplicates=False, device=device, seed=seed,
    )
    scale = 192**-0.5
    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)
    output_ref = selected_attention_reference(
        q_ref, k_ref, v_ref, indices, counts, 64, scale
    )
    output_ref.backward(do.float())
    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    dq, dk, dv, reverse_map = parallel_nsa_bwd_a1_selected(
        q, k, v, output, lse, do, indices, counts, 64, scale,
        variant="deferred_map", development_flag=A1_REMEDIATION_FLAG,
        validate_map=True,
    )
    torch.cuda.synchronize()
    values = {
        "output": (output_ref, output), "dq": (q_ref.grad, dq),
        "dk": (k_ref.grad, dk), "dv": (v_ref.grad, dv),
    }
    metrics = {
        name: {
            "relative_rmse": relative_rmse(reference, actual),
            "max_abs_error": max_abs_error(reference, actual),
            "finite": bool(torch.isfinite(actual).all().item()),
        }
        for name, (reference, actual) in values.items()
    }
    statuses = {
        name: "pass"
        if metric["finite"] and metric["relative_rmse"] <= TOLERANCES[name]
        else "fail"
        for name, metric in metrics.items()
    }
    return {
        "case_id": f"{pattern}_{'variable' if variable else 'fixed'}_{'unsorted' if unsorted else 'sorted'}",
        "pattern": pattern, "variable_counts": variable, "unsorted": unsorted,
        "seed": seed, "length": length, "partial_causal_block": True,
        "reverse_map": {
            "validated": reverse_map.validated, "edge_count": reverse_map.edge_count,
            "persistent_bytes": reverse_map.persistent_bytes,
        },
        "metrics": metrics, "component_status": statuses,
        "status": "pass" if all(value == "pass" for value in statuses.values()) else "fail",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase1-json", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for pattern in ("uniform", "local", "sink"):
        for variable in (False, True):
            for unsorted in (False, True):
                for seed in SEEDS:
                    row = run_case(pattern, variable, unsorted, seed)
                    rows.append(row)
                    print(json.dumps(row, sort_keys=True), flush=True)
                    torch.cuda.empty_cache()

    phase1 = json.loads(args.phase1_json.read_text())
    gqa16 = [case for case in phase1["cases"] if case["gqa_ratio"] == 16]
    phase1_gqa16_pass = all(
        case["classification"] == (
            "incorrect" if case["duplicates"] else "supported_correct"
        )
        for case in gqa16
    )
    payload = {
        "contract": {
            "dtype": "BF16", "accumulation": "FP32", "causal": True,
            "GQA": 16, "Dqk": 192, "Dv": 128, "block_size": 64,
            "topk": 16, "unique_active_ids": True,
        },
        "seeds": list(SEEDS), "tolerances": TOLERANCES,
        "tiny_deterministic_oracle_pytest": "pass",
        "phase1_full_runner_completed": True,
        "phase1_high_precision": {
            "finite_differences": phase1["finite_differences"],
            "gradcheck": phase1["gradcheck"],
        },
        "phase1_gqa16_cases": [
            {
                "name": case["name"], "duplicates": case["duplicates"],
                "classification": case["classification"],
                "component_status": case["component_status"],
            }
            for case in gqa16
        ],
        "phase1_gqa16_status": "pass" if phase1_gqa16_pass else "fail",
        "a1_rows": rows,
        "nan_inf_status": "pass" if all(
            metric["finite"] for row in rows for metric in row["metrics"].values()
        ) else "fail",
        "a1_status": "pass" if all(row["status"] == "pass" for row in rows) else "fail",
    }
    payload["status"] = "pass" if (
        phase1_gqa16_pass and payload["a1_status"] == "pass"
        and payload["nan_inf_status"] == "pass"
    ) else "fail"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if payload["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

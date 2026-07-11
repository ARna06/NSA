"""Three-seed exact-contract correctness matrix for A1."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_fwd

from phase1.selected_attention_cases import make_block_selection
from phase1.selected_attention_reference import max_abs_error, relative_rmse, selected_attention_reference
from phase3.a1.implementation import (
    A1_DEVELOPMENT_FLAG,
    build_reverse_query_map,
    parallel_nsa_bwd_a1,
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
    output_ref = selected_attention_reference(q_ref, k_ref, v_ref, indices, counts, 64, scale)
    output_ref.backward(do.float())

    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    reverse_map = build_reverse_query_map(indices, counts, validate=True)
    dq, dk, dv, _ = parallel_nsa_bwd_a1(
        q, k, v, output, lse, do, indices, counts, 64, scale,
        development_flag=A1_DEVELOPMENT_FLAG, reverse_map=reverse_map,
    )
    torch.cuda.synchronize(device)
    values = {
        "output": (output_ref, output), "dq": (q_ref.grad, dq),
        "dk": (k_ref.grad, dk), "dv": (v_ref.grad, dv),
    }
    metrics = {
        name: {
            "relative_rmse": relative_rmse(reference, actual),
            "max_abs_error": max_abs_error(reference, actual),
        }
        for name, (reference, actual) in values.items()
    }
    statuses = {
        name: "pass" if metric["relative_rmse"] <= TOLERANCES[name] else "fail"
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
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pattern in ("uniform", "local", "sink"):
        for variable in (False, True):
            for unsorted in (False, True):
                for seed in SEEDS:
                    row = run_case(pattern, variable, unsorted, seed)
                    rows.append(row)
                    print(json.dumps(row, sort_keys=True), flush=True)
                    torch.cuda.empty_cache()
    payload = {
        "contract": {
            "dtype": "BF16", "accumulation": "FP32", "causal": True,
            "GQA": 16, "Dqk": 192, "Dv": 128, "block_size": 64,
            "topk": 16, "unique_active_ids": True,
        },
        "seeds": list(SEEDS), "tolerances": TOLERANCES, "rows": rows,
        "status": "pass" if all(row["status"] == "pass" for row in rows) else "fail",
    }
    (args.output_dir / "a1-correctness.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with (args.output_dir / "a1-correctness.csv").open("w", newline="") as handle:
        fields = ["case_id", "pattern", "variable_counts", "unsorted", "seed", "status", "output", "dq", "dk", "dv", "edges", "persistent_bytes"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "case_id": row["case_id"], "pattern": row["pattern"],
                "variable_counts": row["variable_counts"], "unsorted": row["unsorted"],
                "seed": row["seed"], "status": row["status"],
                **{name: row["metrics"][name]["relative_rmse"] for name in TOLERANCES},
                "edges": row["reverse_map"]["edge_count"],
                "persistent_bytes": row["reverse_map"]["persistent_bytes"],
            })
    if payload["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

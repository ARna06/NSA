"""Three-seed Phase 1-shape correctness matrix for Track B."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_fwd

from phase1.selected_attention_cases import CORRECTNESS_CASES, make_block_selection
from phase1.selected_attention_reference import max_abs_error, relative_rmse, selected_attention_reference
from phase3.a1.implementation import build_reverse_query_map
from phase3.track_b.implementation import TRACK_B_DEVELOPMENT_FLAG, parallel_nsa_bwd_track_b


SEEDS = (17, 41, 97)
TOLERANCES = {"output": 0.015, "dq": 0.02, "dk": 0.02, "dv": 0.02}
CASES = {case.gqa_ratio: case for case in CORRECTNESS_CASES if case.gqa_ratio in (1, 2, 4, 8)}


def run(case, seed: int, variable: bool, unsorted: bool) -> dict:
    torch.manual_seed(100000 + seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, case.length, case.query_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, case.length, case.kv_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, case.length, case.kv_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    do = torch.randn((1, case.length, case.query_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    indices, counts = make_block_selection(
        batch=1, length=case.length, kv_heads=case.kv_heads,
        block_size=case.block_size, topk=case.topk, pattern=case.pattern,
        variable_counts=variable, unsorted=unsorted, duplicates=False,
        device=device, seed=seed,
    )
    scale = case.qk_dim**-0.5
    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)
    output_ref = selected_attention_reference(
        q_ref, k_ref, v_ref, indices, counts, case.block_size, scale
    )
    output_ref.backward(do.float())

    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, case.block_size, scale)
    reverse_map = build_reverse_query_map(indices, counts, case.block_size, validate=True)
    dq, dk, dv, _ = parallel_nsa_bwd_track_b(
        q, k, v, output, lse, do, indices, counts, case.block_size, scale,
        development_flag=TRACK_B_DEVELOPMENT_FLAG, reverse_map=reverse_map,
    )
    torch.cuda.synchronize(device)
    tensors = {
        "output": (output_ref, output), "dq": (q_ref.grad, dq),
        "dk": (k_ref.grad, dk), "dv": (v_ref.grad, dv),
    }
    metrics = {
        name: {"relative_rmse": relative_rmse(ref, actual), "max_abs_error": max_abs_error(ref, actual)}
        for name, (ref, actual) in tensors.items()
    }
    statuses = {name: "pass" if value["relative_rmse"] <= TOLERANCES[name] else "fail" for name, value in metrics.items()}
    gqa = case.gqa_ratio
    return {
        "case_id": f"gqa{gqa}_{'variable' if variable else 'fixed'}_{'unsorted' if unsorted else 'sorted'}",
        "phase1_shape": case.name, "gqa_ratio": gqa, "seed": seed,
        "length": case.length, "qk_dim": case.qk_dim, "value_dim": case.value_dim,
        "block_size": case.block_size, "topk": case.topk, "pattern": case.pattern,
        "partial_causal_block": case.length % case.block_size != 0,
        "variable_counts": variable, "unsorted": unsorted,
        "padded_lanes": 16, "useful_lane_fraction": gqa / 16,
        "wasted_padded_fraction": 1 - gqa / 16,
        "reverse_map_edges": reverse_map.edge_count,
        "reverse_map_persistent_bytes": reverse_map.persistent_bytes,
        "component_status": statuses, "metrics": metrics,
        "status": "pass" if all(value == "pass" for value in statuses.values()) else "fail",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for gqa in (1, 2, 4, 8):
        for variable in (False, True):
            for unsorted in (False, True):
                for seed in SEEDS:
                    row = run(CASES[gqa], seed, variable, unsorted)
                    rows.append(row)
                    print(json.dumps(row, sort_keys=True), flush=True)
                    torch.cuda.empty_cache()
    payload = {
        "mechanism": "compact reverse map plus safe GQA padding to 16 lanes",
        "seeds": list(SEEDS), "tolerances": TOLERANCES, "rows": rows,
        "status": "pass" if all(row["status"] == "pass" for row in rows) else "fail",
    }
    (args.output_dir / "correctness.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with (args.output_dir / "correctness.csv").open("w", newline="") as handle:
        fields = ["case_id", "gqa_ratio", "seed", "variable_counts", "unsorted", "status", "output", "dq", "dk", "dv", "wasted_padded_fraction"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "case_id": row["case_id"], "gqa_ratio": row["gqa_ratio"],
                "seed": row["seed"], "variable_counts": row["variable_counts"],
                "unsorted": row["unsorted"], "status": row["status"],
                **{name: row["metrics"][name]["relative_rmse"] for name in TOLERANCES},
                "wasted_padded_fraction": row["wasted_padded_fraction"],
            })
    if payload["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

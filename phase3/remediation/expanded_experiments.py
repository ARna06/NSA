"""Controlled selection and one-variable A1 diagnostic experiments."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import (
    parallel_nsa_bwd,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)

from phase1.selected_attention_reference import relative_rmse, selected_attention_reference
from phase3.a1.implementation import _launch_dq, build_reverse_query_map, launch_a1_dkv


WARMUPS = 3
SAMPLES = 10


@dataclass(frozen=True)
class Shape:
    length: int = 8192
    qk_dim: int = 192
    value_dim: int = 128
    block_size: int = 64
    topk: int = 16


def production_selector_supports(shape: Shape) -> bool:
    return (
        shape.qk_dim == 192 and shape.value_dim == 128
        and shape.block_size == 64 and shape.topk == 16
    )


def controlled_selection(shape: Shape, pattern: str, seed: int = 17):
    device = torch.device("cuda:0")
    length, block_size, topk = shape.length, shape.block_size, shape.topk
    blocks = (length + block_size - 1) // block_size
    token = torch.arange(length, device=device, dtype=torch.long)[:, None, None]
    head = torch.arange(4, device=device, dtype=torch.long)[None, :, None]
    slot = torch.arange(topk, device=device, dtype=torch.long)[None, None, :]
    available = token // block_size + 1
    counts = available.clamp_max(topk).expand(-1, 4, -1).squeeze(-1)
    if pattern == "disjoint":
        offset = (token * topk + head * 37 + seed) % available
        candidates = (offset + slot) % available
    elif pattern in ("uniform_random", "full_context_random"):
        generator = torch.Generator(device=device).manual_seed(seed)
        scores = torch.rand((length, 4, blocks), generator=generator, device=device)
        block = torch.arange(blocks, device=device)[None, None, :]
        scores.masked_fill_(block >= available, float("-inf"))
        active_width = min(topk, blocks)
        selected = scores.topk(active_width, dim=-1).indices
        candidates = torch.full(
            (length, 4, topk), -1, device=device, dtype=torch.long
        )
        candidates[..., :active_width] = selected
        del scores, block
    elif pattern == "sink_heavy":
        candidates = torch.where(slot == 0, 0, available - slot)
    elif pattern == "nearby":
        candidates = available - 1 - slot
    elif pattern == "repeated_working_set":
        candidates = slot % available
    else:
        raise ValueError(f"unknown pattern: {pattern}")
    candidates = candidates.expand(-1, 4, -1)
    active = slot < counts[..., None]
    indices = candidates.masked_fill(~active, -1).unsqueeze(0).contiguous()
    counts = counts.unsqueeze(0).contiguous()
    current = (torch.arange(length, device=device) // block_size)[None, :, None, None]
    if not bool(((indices <= current) | ~active.unsqueeze(0)).all().item()):
        raise AssertionError("controlled selection is not causal")
    sorted_ids = indices.masked_fill(~active.unsqueeze(0), blocks).sort(-1).values
    duplicate = (sorted_ids[..., 1:] == sorted_ids[..., :-1]) & active.unsqueeze(0)[..., 1:]
    if bool(duplicate.any().item()):
        raise AssertionError("controlled selection contains duplicate active IDs")
    return indices, counts


def make_inputs(shape: Shape, pattern: str, seed: int = 17):
    torch.manual_seed(100000 + seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, shape.length, 64, shape.qk_dim), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, shape.length, 4, shape.qk_dim), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, shape.length, 4, shape.value_dim), device=device, dtype=torch.bfloat16)
    do = torch.randn((1, shape.length, 64, shape.value_dim), device=device, dtype=torch.bfloat16)
    indices, counts = controlled_selection(shape, pattern, seed)
    scale = shape.qk_dim**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, shape.block_size, scale)
    return q, k, v, do, indices, counts, o, lse, scale


def generic_a1_backward(values, shape: Shape):
    q, k, v, do, indices, counts, o, lse, scale = values
    delta = parallel_nsa_bwd_preprocess(o, do)
    dq = _launch_dq(q, k, v, lse, delta, do, indices, counts, shape.block_size, scale)
    reverse_map = build_reverse_query_map(
        indices, counts, shape.block_size, trusted_validated_indices=True
    )
    dk, dv = launch_a1_dkv(
        q, k, v, lse, delta, do, reverse_map, shape.block_size, scale
    )
    return dq, dk, dv, reverse_map


def distribution(samples: list[float]) -> dict:
    values = torch.tensor(samples, dtype=torch.float64)
    mean = statistics.fmean(samples)
    return {
        "median_ms": float(values.quantile(0.5)),
        "p80_ms": float(values.quantile(0.8)),
        "p95_ms": float(values.quantile(0.95)),
        "min_ms": min(samples), "max_ms": max(samples),
        "cv_percent": 100 * statistics.stdev(samples) / mean,
        "samples_ms": samples,
    }


def measure(fn) -> dict:
    for _ in range(WARMUPS):
        value = fn()
        del value
    torch.cuda.synchronize()
    samples = []
    for _ in range(SAMPLES):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        value = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del value
    return distribution(samples)


def correctness_gate(shape: Shape) -> dict:
    tiny = Shape(193, shape.qk_dim, shape.value_dim, shape.block_size, shape.topk)
    values = make_inputs(tiny, "uniform_random", seed=41)
    q, k, v, do, indices, counts, o, _, scale = values
    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)
    o_ref = selected_attention_reference(
        q_ref, k_ref, v_ref, indices, counts, tiny.block_size, scale
    )
    o_ref.backward(do.float())
    dq, dk, dv, _ = generic_a1_backward(values, tiny)
    torch.cuda.synchronize()
    errors = {
        "output": relative_rmse(o_ref, o), "dq": relative_rmse(q_ref.grad, dq),
        "dk": relative_rmse(k_ref.grad, dk), "dv": relative_rmse(v_ref.grad, dv),
    }
    return {
        "evidence": "directly measured", "errors": errors,
        "finite": all(bool(torch.isfinite(x).all()) for x in (o, dq, dk, dv)),
        "pass": errors["output"] <= 0.015 and all(errors[x] <= 0.02 for x in ("dq", "dk", "dv")),
    }


def experiment(case_id: str, family: str, variable: str, value, shape: Shape, pattern: str) -> dict:
    gate = correctness_gate(shape)
    if not gate["pass"]:
        return {
            "case_id": case_id, "family": family, "variable": variable,
            "value": value, "shape": shape.__dict__, "pattern": pattern,
            "status": "incorrect", "correctness": gate,
        }
    values = make_inputs(shape, pattern)
    q, k, v, do, indices, counts, o, lse, scale = values
    delta = parallel_nsa_bwd_preprocess(o, do)
    reverse_map = build_reverse_query_map(
        indices, counts, shape.block_size, trusted_validated_indices=True
    )
    baseline = lambda: parallel_nsa_bwd(
        q, k, v, o, lse, do, indices, counts, shape.block_size, scale
    )
    a1 = lambda: generic_a1_backward(values, shape)
    a1_dkv = lambda: launch_a1_dkv(
        q, k, v, lse, delta, do, reverse_map, shape.block_size, scale
    )
    result = {
        "case_id": case_id, "family": family, "variable": variable,
        "value": value, "shape": shape.__dict__, "pattern": pattern,
        "status": (
            "supported_approved" if production_selector_supports(shape)
            else "supported_exploratory"
        ),
        "production_selector_supported": production_selector_supports(shape),
        "timings": {
            "baseline_total": measure(baseline), "a1_total": measure(a1),
            "a1_dk_dv_group": measure(a1_dkv),
            "reverse_map_preprocess": measure(lambda: build_reverse_query_map(
                indices, counts, shape.block_size, trusted_validated_indices=True
            )),
        },
        "valid_edges": reverse_map.edge_count,
        "persistent_map_bytes": reverse_map.persistent_bytes,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    controlled = (
        ("contention", "selection", "disjoint", "disjoint"),
        ("contention", "selection", "uniform_random", "uniform_random"),
        ("contention", "selection", "sink_heavy", "sink_heavy"),
        ("locality", "working_set", "nearby", "nearby"),
        ("locality", "working_set", "repeated", "repeated_working_set"),
        ("locality", "working_set", "full_context_random", "full_context_random"),
    )
    for family, variable, value, pattern in controlled:
        shape = Shape(length=32768)
        results.append(experiment(f"{family}_{value}", family, variable, value, shape, pattern))

    sweeps = []
    for length in (8192, 16384, 32768, 65536):
        sweeps.append(("sequence_length", length, Shape(length=length)))
    for qk_dim in (64, 128, 192):
        sweeps.append(("Dqk", qk_dim, Shape(qk_dim=qk_dim)))
    for value_dim in (64, 128, 192):
        sweeps.append(("Dv", value_dim, Shape(value_dim=value_dim)))
    for topk in (4, 8, 16):
        sweeps.append(("topk", topk, Shape(topk=topk)))
    for block_size in (32, 64):
        sweeps.append(("block_size", block_size, Shape(block_size=block_size)))
    for variable, value, shape in sweeps:
        results.append(experiment(
            f"sweep_{variable}_{value}", "one_variable_sweep", variable,
            value, shape, "uniform_random",
        ))
        args.output_dir.joinpath("expanded-experiments-raw.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps({
            "case_id": results[-1]["case_id"], "status": results[-1]["status"],
            "baseline_ms": results[-1].get("timings", {}).get("baseline_total", {}).get("median_ms"),
            "a1_ms": results[-1].get("timings", {}).get("a1_total", {}).get("median_ms"),
        }), flush=True)
        torch.cuda.empty_cache()

    controlled_rows = [row for row in results if row["family"] in ("contention", "locality")]
    with args.output_dir.joinpath("controlled-experiments.csv").open("w", newline="") as handle:
        fields = [
            "evidence", "case_id", "family", "variable", "value", "length",
            "pattern", "valid_edges", "baseline_total_ms", "a1_total_ms",
            "a1_dk_dv_ms", "map_preprocess_ms", "a1_cv_percent",
            "correctness_pass", "production_selector_supported",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in controlled_rows:
            timings = row.get("timings", {})
            writer.writerow({
                "evidence": "directly measured", "case_id": row["case_id"],
                "family": row["family"], "variable": row["variable"],
                "value": row["value"], "length": row["shape"]["length"],
                "pattern": row["pattern"], "valid_edges": row.get("valid_edges"),
                "baseline_total_ms": timings.get("baseline_total", {}).get("median_ms"),
                "a1_total_ms": timings.get("a1_total", {}).get("median_ms"),
                "a1_dk_dv_ms": timings.get("a1_dk_dv_group", {}).get("median_ms"),
                "map_preprocess_ms": timings.get("reverse_map_preprocess", {}).get("median_ms"),
                "a1_cv_percent": timings.get("a1_total", {}).get("cv_percent"),
                "correctness_pass": row["correctness"]["pass"],
                "production_selector_supported": row.get("production_selector_supported"),
            })
    with args.output_dir.joinpath("one-variable-sweeps.csv").open("w", newline="") as handle:
        fields = [
            "evidence", "case_id", "variable", "value", "length", "Dqk", "Dv",
            "topk", "block_size", "valid_edges", "baseline_total_ms", "a1_total_ms",
            "a1_dk_dv_ms", "map_preprocess_ms", "a1_cv_percent",
            "correctness_pass", "production_selector_supported", "scope",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in results:
            if row["family"] != "one_variable_sweep":
                continue
            timings, shape = row.get("timings", {}), row["shape"]
            writer.writerow({
                "evidence": "directly measured", "case_id": row["case_id"],
                "variable": row["variable"], "value": row["value"],
                "length": shape["length"], "Dqk": shape["qk_dim"],
                "Dv": shape["value_dim"], "topk": shape["topk"],
                "block_size": shape["block_size"], "valid_edges": row.get("valid_edges"),
                "baseline_total_ms": timings.get("baseline_total", {}).get("median_ms"),
                "a1_total_ms": timings.get("a1_total", {}).get("median_ms"),
                "a1_dk_dv_ms": timings.get("a1_dk_dv_group", {}).get("median_ms"),
                "map_preprocess_ms": timings.get("reverse_map_preprocess", {}).get("median_ms"),
                "a1_cv_percent": timings.get("a1_total", {}).get("cv_percent"),
                "correctness_pass": row["correctness"]["pass"],
                "production_selector_supported": row.get("production_selector_supported"),
                "scope": "approved A1" if row.get("production_selector_supported") else "exploratory component composition",
            })


if __name__ == "__main__":
    main()

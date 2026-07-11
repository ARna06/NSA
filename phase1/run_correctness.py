"""Run the three-seed selected-attention backward correctness matrix."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from native_sparse_attention.ops.parallel import (
    parallel_nsa_block_mask,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)

from phase1.selected_attention_cases import CORRECTNESS_CASES, CorrectnessCase, make_block_selection
from phase1.selected_attention_reference import max_abs_error, relative_rmse, selected_attention_reference
from phase1.selected_attention_stages import launch_dkv, launch_dq


SEEDS = (17, 41, 97)
COMPONENTS = ("output", "dq", "dk", "dv")
TOLERANCES = {"output": 0.015, "dq": 0.02, "dk": 0.02, "dv": 0.02}


def run_seed(case: CorrectnessCase, seed: int) -> dict:
    torch.manual_seed(100000 + seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, case.length, case.query_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, case.length, case.kv_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, case.length, case.kv_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    upstream = torch.randn(
        (1, case.length, case.query_heads, case.value_dim), device=device, dtype=torch.bfloat16
    )
    indices, counts = make_block_selection(
        batch=1,
        length=case.length,
        kv_heads=case.kv_heads,
        block_size=case.block_size,
        topk=case.topk,
        pattern=case.pattern,
        variable_counts=case.variable_counts,
        unsorted=case.unsorted,
        duplicates=case.duplicates,
        device=device,
        seed=seed,
    )
    scale = case.qk_dim**-0.5

    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)
    output_ref = selected_attention_reference(
        q_ref, k_ref, v_ref, indices, counts, case.block_size, scale
    )
    output_ref.backward(upstream.float())

    output_tri, lse_tri = parallel_nsa_fwd(q, k, v, indices, counts, case.block_size, scale)
    delta = parallel_nsa_bwd_preprocess(output_tri, upstream)
    block_mask = parallel_nsa_block_mask(indices, counts, None, case.block_size)
    tensors = {"output": (output_ref, output_tri)}
    errors = {}
    try:
        tensors["dq"] = (
            q_ref.grad,
            launch_dq(q, k, v, lse_tri, delta, upstream, indices, counts, case.block_size, scale),
        )
    except Exception as error:
        errors["dq"] = f"{type(error).__name__}: {error}"
    try:
        dk_tri, dv_tri = launch_dkv(
            q, k, v, lse_tri, delta, upstream, block_mask, case.block_size, scale
        )
        tensors["dk"] = (k_ref.grad, dk_tri)
        tensors["dv"] = (v_ref.grad, dv_tri)
    except Exception as error:
        message = f"{type(error).__name__}: {error}"
        errors["dk"] = message
        errors["dv"] = message
    torch.cuda.synchronize(device)

    metrics = {}
    statuses = {}
    for component in COMPONENTS:
        if component not in tensors:
            statuses[component] = "unsupported"
            continue
        reference, actual = tensors[component]
        metrics[component] = {
            "relative_rmse": relative_rmse(reference, actual),
            "max_abs_error": max_abs_error(reference, actual),
        }
        statuses[component] = (
            "pass" if metrics[component]["relative_rmse"] <= TOLERANCES[component] else "fail"
        )
    return {"seed": seed, "component_status": statuses, "component_errors": errors, "metrics": metrics}


def aggregate_case(case: CorrectnessCase, seed_results: list[dict]) -> dict:
    statuses = {}
    metrics = {}
    for component in COMPONENTS:
        component_statuses = [result["component_status"][component] for result in seed_results]
        if "error" in component_statuses:
            statuses[component] = "error"
        elif "fail" in component_statuses:
            statuses[component] = "fail"
        elif "unsupported" in component_statuses:
            statuses[component] = "unsupported"
        else:
            statuses[component] = "pass"
        samples = [
            {"seed": result["seed"]} | result["metrics"][component]
            for result in seed_results
            if component in result["metrics"]
        ]
        if samples:
            relative_values = torch.tensor([sample["relative_rmse"] for sample in samples])
            metrics[component] = {
                "seeds": samples,
                "max_relative_rmse": max(sample["relative_rmse"] for sample in samples),
                "median_relative_rmse": float(relative_values.median().item()),
                "max_abs_error": max(sample["max_abs_error"] for sample in samples),
            }

    if "error" in statuses.values():
        classification = "error"
    elif "fail" in statuses.values():
        classification = "incorrect"
    elif "unsupported" in statuses.values():
        classification = "unsupported_by_baseline"
    else:
        classification = "supported_correct"
    return case.to_dict() | {
        "partial_causal_block": case.length % case.block_size != 0,
        "classification": classification,
        "component_status": statuses,
        "metrics": metrics,
        "seed_results": seed_results,
        "tolerances": TOLERANCES,
    }


def finite_difference(dtype: torch.dtype) -> dict:
    device = torch.device("cuda:0")
    epsilon = 1e-4 if dtype == torch.float64 else 2e-3
    tolerance = 2e-5 if dtype == torch.float64 else 3e-3
    torch.manual_seed(2026)
    q = torch.randn((1, 5, 2, 3), dtype=dtype, device=device, requires_grad=True)
    k = torch.randn((1, 5, 1, 3), dtype=dtype, device=device, requires_grad=True)
    v = torch.randn((1, 5, 1, 2), dtype=dtype, device=device, requires_grad=True)
    indices = torch.tensor([[[[0, -1]], [[0, -1]], [[0, 1]], [[1, 0]], [[2, 0]]]], device=device)
    counts = torch.tensor([[[1], [1], [2], [2], [2]]], device=device)
    upstream = torch.randn((1, 5, 2, 2), dtype=dtype, device=device)

    def loss(q_value: torch.Tensor, k_value: torch.Tensor, v_value: torch.Tensor) -> torch.Tensor:
        return (selected_attention_reference(q_value, k_value, v_value, indices, counts, 2) * upstream).sum()

    loss(q, k, v).backward()
    checks = [
        ("dq", q, q.grad, (0, 3, 1, 2)),
        ("dk", k, k.grad, (0, 1, 0, 1)),
        ("dv", v, v.grad, (0, 2, 0, 0)),
    ]
    results = {}
    for name, tensor, gradient, coordinate in checks:
        plus, minus = tensor.detach().clone(), tensor.detach().clone()
        plus[coordinate] += epsilon
        minus[coordinate] -= epsilon
        plus_args = [q.detach(), k.detach(), v.detach()]
        minus_args = [q.detach(), k.detach(), v.detach()]
        argument_index = {"dq": 0, "dk": 1, "dv": 2}[name]
        plus_args[argument_index], minus_args[argument_index] = plus, minus
        numerical = (loss(*plus_args) - loss(*minus_args)) / (2 * epsilon)
        analytical = gradient[coordinate]
        absolute_error = float((numerical - analytical).abs().item())
        results[name] = {
            "analytical": float(analytical.item()),
            "numerical": float(numerical.item()),
            "absolute_error": absolute_error,
            "pass": absolute_error <= tolerance,
        }
    return {
        "dtype": str(dtype),
        "epsilon": epsilon,
        "tolerance": tolerance,
        "status": "pass" if all(item["pass"] for item in results.values()) else "fail",
        "components": results,
    }


def high_precision_gradcheck() -> dict:
    device = torch.device("cuda:0")
    torch.manual_seed(314159)
    q = torch.randn((1, 4, 2, 2), device=device, dtype=torch.float64, requires_grad=True)
    k = torch.randn((1, 4, 1, 2), device=device, dtype=torch.float64, requires_grad=True)
    v = torch.randn((1, 4, 1, 2), device=device, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor([[[[0, -1]], [[0, -1]], [[0, 1]], [[1, 0]]]], device=device)
    counts = torch.tensor([[[1], [1], [2], [2]]], device=device)
    passed = torch.autograd.gradcheck(
        lambda q_value, k_value, v_value: selected_attention_reference(
            q_value, k_value, v_value, indices, counts, 2
        ),
        (q, k, v),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
        fast_mode=True,
    )
    return {"dtype": "torch.float64", "status": "pass" if passed else "fail", "fast_mode": True}


def write_matrices(output_dir: Path, results: list[dict]) -> None:
    configuration_fields = [
        "name", "classification", "length", "query_heads", "kv_heads", "gqa_ratio",
        "qk_dim", "value_dim", "block_size", "topk", "pattern", "partial_causal_block",
        "variable_counts", "unsorted", "duplicates", "output_status", "dq_status", "dk_status",
        "dv_status", "output_max_rel_rmse", "dq_max_rel_rmse", "dk_max_rel_rmse", "dv_max_rel_rmse",
    ]
    for filename in ("configuration-status.csv", "correctness.csv"):
        with (output_dir / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=configuration_fields)
            writer.writeheader()
            for result in results:
                row = {field: result.get(field) for field in configuration_fields}
                for component in COMPONENTS:
                    row[f"{component}_status"] = result["component_status"][component]
                    row[f"{component}_max_rel_rmse"] = result.get("metrics", {}).get(component, {}).get("max_relative_rmse")
                writer.writerow(row)

    seed_fields = ["name", "seed", "component", "status", "relative_rmse", "max_abs_error", "error"]
    with (output_dir / "correctness-seeds.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=seed_fields)
        writer.writeheader()
        for result in results:
            for seed_result in result["seed_results"]:
                for component in COMPONENTS:
                    metric = seed_result["metrics"].get(component, {})
                    writer.writerow({
                        "name": result["name"],
                        "seed": seed_result["seed"],
                        "component": component,
                        "status": seed_result["component_status"][component],
                        "relative_rmse": metric.get("relative_rmse"),
                        "max_abs_error": metric.get("max_abs_error"),
                        "error": seed_result["component_errors"].get(component),
                    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase1"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for case in CORRECTNESS_CASES:
        seed_results = []
        for seed in SEEDS:
            try:
                seed_result = run_seed(case, seed)
            except Exception as error:
                seed_result = {
                    "seed": seed,
                    "component_status": {component: "error" for component in COMPONENTS},
                    "component_errors": {component: f"{type(error).__name__}: {error}" for component in COMPONENTS},
                    "metrics": {},
                }
            seed_results.append(seed_result)
        result = aggregate_case(case, seed_results)
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)

    finite_differences = [finite_difference(dtype) for dtype in (torch.float64, torch.float32)]
    gradcheck = high_precision_gradcheck()
    print(json.dumps({"finite_differences": finite_differences, "gradcheck": gradcheck}, sort_keys=True), flush=True)
    payload = {
        "seeds": list(SEEDS),
        "cases": results,
        "finite_differences": finite_differences,
        "gradcheck": gradcheck,
    }
    (args.output_dir / "correctness.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_matrices(args.output_dir, results)


if __name__ == "__main__":
    main()

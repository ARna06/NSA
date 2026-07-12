"""Run the exact dispatched-length Phase 5A correctness matrix."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from native_sparse_attention.ops.parallel import ParallelNSAFunction
from phase2.profiling_matrix import ProfileCase, make_selection, validate_selection
from phase4.dispatcher import get_last_dispatch_decision, nsa_backward_dispatch
from phase5.chunked_oracle import ChunkedOracleResult, selected_attention_chunked_reference


COMPONENTS = ("output", "dq", "dk", "dv")
TOLERANCES = {"output": 0.015, "dq": 0.02, "dk": 0.02, "dv": 0.02}
PROTECTED_PATHS = {
    "phase1_oracle": Path("phase1/selected_attention_reference.py"),
    "original_a1": Path("phase3/a1/implementation.py"),
    "remediated_a1": Path("phase3/remediation/implementation.py"),
    "dispatcher": Path("phase4/dispatcher.py"),
}
EXPECTED_HASHES = {
    "phase1_oracle": "bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a",
    "original_a1": "2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240",
    "remediated_a1": "880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1",
    "dispatcher": "f84d12b54d8db5c3f09035aa9f683603a545eb155020c36244d5c7a2064611bd",
}


@dataclass(frozen=True)
class ExactCase:
    case_id: str
    length: int
    seed: int
    pattern: str
    count_mode: str
    index_order: str
    chunk_size: int = 512


def read_dispatched_lengths(path: Path) -> list[int]:
    lengths = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["mode"] != "auto" or row["automatic_path"] != "a1":
                continue
            match = re.search(r"(?:^|,)T=(\d+)", row["condition"])
            if match:
                lengths.append(int(match.group(1)))
    lengths = sorted(set(lengths))
    if not lengths:
        raise ValueError("dispatch table contains no automatic A1 lengths")
    return lengths


def build_cases(lengths: list[int]) -> list[ExactCase]:
    patterns = (
        ("uniform", "fixed", "sorted"),
        ("local", "variable", "unsorted"),
        ("sink", "fixed", "unsorted"),
        ("uniform", "variable", "sorted"),
        ("local", "fixed", "sorted"),
        ("sink", "variable", "unsorted"),
    )
    if len(lengths) != len(patterns):
        raise ValueError(f"expected six dispatched lengths, found {lengths}")
    cases = [
        ExactCase(
            f"t{length}_{pattern}_{counts}_{order}_seed17",
            length,
            17,
            pattern,
            counts,
            order,
        )
        for length, (pattern, counts, order) in zip(lengths, patterns)
    ]
    for length in (lengths[0], lengths[len(lengths) // 2], lengths[-1]):
        base = next(case for case in cases if case.length == length)
        for seed in (41, 97):
            cases.append(ExactCase(
                f"t{length}_{base.pattern}_{base.count_mode}_{base.index_order}_seed{seed}",
                length,
                seed,
                base.pattern,
                base.count_mode,
                base.index_order,
            ))
    return cases


def make_values(case: ExactCase):
    torch.manual_seed(100000 + case.seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, case.length, 64, 192), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, case.length, 4, 192), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, case.length, 4, 128), device=device, dtype=torch.bfloat16)
    upstream = torch.randn((1, case.length, 64, 128), device=device, dtype=torch.bfloat16)
    profile_case = ProfileCase(
        case.case_id,
        case.length,
        case.pattern,
        case.count_mode,
        case.index_order,
        query_heads=64,
        kv_heads=4,
        qk_dim=192,
        value_dim=128,
        block_size=64,
        topk=16,
        seed=case.seed,
    )
    indices, counts = make_selection(profile_case, device)
    selection_validation = validate_selection(profile_case, indices, counts)
    if not selection_validation["pass"]:
        raise AssertionError(f"invalid generated selection: {selection_validation}")
    return q, k, v, upstream, indices, counts, selection_validation


def run_mode(values, mode: str) -> dict[str, Any]:
    q, k, v, upstream, indices, counts, _ = values
    q_actual = q.detach().clone().requires_grad_(True)
    k_actual = k.detach().clone().requires_grad_(True)
    v_actual = v.detach().clone().requires_grad_(True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    with nsa_backward_dispatch(mode):
        output = ParallelNSAFunction.apply(
            q_actual,
            k_actual,
            v_actual,
            indices,
            counts,
            64,
            192**-0.5,
            None,
        )
        output.backward(upstream)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    decision = get_last_dispatch_decision()
    return {
        "mode": mode,
        "dispatch": None if decision is None else {
            "path": decision.path,
            "mode": decision.mode,
            "reasons": list(decision.reasons),
            "validation_cached": decision.validation_cached,
        },
        "wall_time_seconds": elapsed,
        "tensors": {
            "output": output.detach(),
            "dq": q_actual.grad.detach(),
            "dk": k_actual.grad.detach(),
            "dv": v_actual.grad.detach(),
        },
    }


def tensor_metrics(reference: torch.Tensor, actual: torch.Tensor, chunk_elements: int = 2**24):
    reference_flat = reference.reshape(-1)
    actual_flat = actual.reshape(-1)
    error_square = 0.0
    reference_square = 0.0
    absolute_sum = 0.0
    maximum_absolute = 0.0
    actual_nan = actual_inf = reference_nan = reference_inf = 0
    for begin in range(0, reference_flat.numel(), chunk_elements):
        end = min(begin + chunk_elements, reference_flat.numel())
        reference_chunk = reference_flat[begin:end].float()
        actual_chunk = actual_flat[begin:end].float()
        difference = actual_chunk - reference_chunk
        absolute = difference.abs()
        error_square += float(difference.square().sum().item())
        reference_square += float(reference_chunk.square().sum().item())
        absolute_sum += float(absolute.sum().item())
        maximum_absolute = max(maximum_absolute, float(absolute.max().item()))
        actual_nan += int(torch.isnan(actual_chunk).sum().item())
        actual_inf += int(torch.isinf(actual_chunk).sum().item())
        reference_nan += int(torch.isnan(reference_chunk).sum().item())
        reference_inf += int(torch.isinf(reference_chunk).sum().item())
    relative_l2 = math.sqrt(error_square) / max(math.sqrt(reference_square), 1e-30)
    return {
        "relative_rmse": relative_l2,
        "relative_l2_error": relative_l2,
        "maximum_absolute_error": maximum_absolute,
        "mean_absolute_error": absolute_sum / reference_flat.numel(),
        "actual_nan_count": actual_nan,
        "actual_inf_count": actual_inf,
        "reference_nan_count": reference_nan,
        "reference_inf_count": reference_inf,
    }


def compare(reference: dict[str, torch.Tensor], actual: dict[str, torch.Tensor]):
    metrics = {}
    passed = True
    for component in COMPONENTS:
        item = tensor_metrics(reference[component], actual[component])
        item["tolerance"] = TOLERANCES[component]
        item["pass"] = (
            item["relative_rmse"] <= TOLERANCES[component]
            and not any(item[name] for name in (
                "actual_nan_count", "actual_inf_count", "reference_nan_count", "reference_inf_count"
            ))
        )
        metrics[component] = item
        passed &= item["pass"]
    return {"pass": passed, "metrics": metrics}


def reference_tensors(result: ChunkedOracleResult):
    return {"output": result.output, "dq": result.dq, "dk": result.dk, "dv": result.dv}


def run_case(case: ExactCase) -> dict[str, Any]:
    print(json.dumps({"case": case.case_id, "status": "starting"}), flush=True)
    values = make_values(case)
    q, k, v, upstream, indices, counts, selection_validation = values
    reference = selected_attention_chunked_reference(
        q,
        k,
        v,
        indices,
        counts,
        upstream,
        64,
        query_chunk_size=case.chunk_size,
        scale=192**-0.5,
    )
    reference_values = reference_tensors(reference)
    modes = {}

    baseline = run_mode(values, "baseline")
    baseline["versus_oracle"] = compare(reference_values, baseline["tensors"])
    modes["baseline"] = baseline

    a1 = run_mode(values, "a1")
    a1["versus_oracle"] = compare(reference_values, a1["tensors"])
    a1["versus_baseline"] = compare(baseline["tensors"], a1["tensors"])
    modes["a1"] = a1
    del baseline
    gc.collect()

    automatic = run_mode(values, "auto")
    automatic["versus_oracle"] = compare(reference_values, automatic["tensors"])
    automatic["versus_selected_path"] = compare(a1["tensors"], automatic["tensors"])
    modes["auto"] = automatic

    for mode in modes.values():
        del mode["tensors"]
    passed = (
        all(mode["versus_oracle"]["pass"] for mode in modes.values())
        and modes["a1"]["versus_baseline"]["pass"]
        and modes["auto"]["versus_selected_path"]["pass"]
        and modes["baseline"]["dispatch"]["path"] == "baseline"
        and modes["a1"]["dispatch"]["path"] == "a1"
        and modes["auto"]["dispatch"]["path"] == "a1"
    )
    result = {
        "case": asdict(case),
        "selection_validation": selection_validation,
        "reference": {
            "chunk_size": reference.chunk_size,
            "number_of_chunks": reference.number_of_chunks,
            "wall_time_seconds": reference.wall_time_seconds,
            "peak_allocated_bytes": reference.peak_allocated_bytes,
            "peak_reserved_bytes": reference.peak_reserved_bytes,
            "exact_requested_length": case.length,
            "shape_substitution": False,
        },
        "modes": modes,
        "pass": passed,
    }
    del automatic, a1, reference, reference_values, values
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps({
        "case": case.case_id,
        "status": "pass" if passed else "fail",
        "reference_seconds": result["reference"]["wall_time_seconds"],
    }), flush=True)
    return result


def flatten_rows(results: list[dict[str, Any]]):
    rows = []
    for result in results:
        case = result["case"]
        comparisons = []
        for mode in ("baseline", "a1", "auto"):
            comparisons.append((f"{mode}_versus_oracle", mode, result["modes"][mode]["versus_oracle"]))
        comparisons.append(("a1_versus_baseline", "a1", result["modes"]["a1"]["versus_baseline"]))
        comparisons.append((
            "auto_versus_selected_path", "auto", result["modes"]["auto"]["versus_selected_path"]
        ))
        for comparison_name, mode, comparison in comparisons:
            for component, metrics in comparison["metrics"].items():
                rows.append({
                    **case,
                    "comparison": comparison_name,
                    "mode": mode,
                    "component": component,
                    **metrics,
                    "chunk_size": result["reference"]["chunk_size"],
                    "number_of_chunks": result["reference"]["number_of_chunks"],
                    "reference_wall_time_seconds": result["reference"]["wall_time_seconds"],
                    "reference_peak_allocated_bytes": result["reference"]["peak_allocated_bytes"],
                    "reference_peak_reserved_bytes": result["reference"]["peak_reserved_bytes"],
                })
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dispatch-table", type=Path, default=Path("results/phase4/dispatch-decision-table.csv")
    )
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()

    hashes = {name: sha256(path) for name, path in PROTECTED_PATHS.items()}
    if hashes != EXPECTED_HASHES:
        raise RuntimeError(f"protected source hash mismatch: {hashes}")
    lengths = read_dispatched_lengths(args.dispatch_table)
    cases = build_cases(lengths)
    if args.case:
        selected = set(args.case)
        cases = [case for case in cases if case.case_id in selected]
        missing = selected - {case.case_id for case in cases}
        if missing:
            raise ValueError(f"unknown cases: {sorted(missing)}")

    results = [run_case(case) for case in cases]
    payload = {
        "classification": (
            "EXACT_LENGTH_VALIDATED" if len(cases) == 12 and all(item["pass"] for item in results)
            else "PARTIALLY_VALIDATED" if all(item["pass"] for item in results)
            else "CORRECTNESS_FAILURE"
        ),
        "dispatch_table": str(args.dispatch_table),
        "dispatched_lengths": lengths,
        "cases_requested": len(cases),
        "cases_passed": sum(item["pass"] for item in results),
        "seeds": [17, 41, 97],
        "tolerances": TOLERANCES,
        "protected_hashes": hashes,
        "expected_protected_hashes": EXPECTED_HASHES,
        "exact_length_substitution_used": False,
        "results": results,
    }
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_csv(args.csv, flatten_rows(results))
    print(json.dumps({
        "classification": payload["classification"],
        "cases": len(cases),
        "passed": payload["cases_passed"],
    }, sort_keys=True))
    if payload["classification"] == "CORRECTNESS_FAILURE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

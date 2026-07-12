"""Pre-registered, counter-free A1 generalization matrix.

The frozen A1 modules are imported but never modified. Shapes outside the
explicit selector contract exercise the same underlying dQ and A1 dK/dV
launches and are reported as exploratory component compositions.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import (
    parallel_nsa_block_mask,
    parallel_nsa_bwd,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)

from phase1.selected_attention_reference import relative_rmse, selected_attention_reference
from phase1.selected_attention_stages import launch_dkv, launch_dq
from phase2.profiling_matrix import ProfileCase, make_selection
from phase3.a1.implementation import build_reverse_query_map, launch_a1_dkv
from phase3.remediation.implementation import (
    A1_REMEDIATION_FLAG,
    parallel_nsa_bwd_a1_selected,
)


SEEDS = (17, 41, 97)
WARMUPS = 3
SAMPLES = 5
LENGTHS = (2048, 4096, 8192, 16384, 32768, 65536)
PATTERNS = ("uniform", "local", "sink")
COUNTS = ("fixed", "variable")
ORDERS = ("sorted", "unsorted")


@dataclass(frozen=True)
class Case:
    case_id: str
    family: str
    length: int = 8192
    gqa: int = 16
    qk_dim: int = 192
    value_dim: int = 128
    block_size: int = 64
    topk: int = 16
    pattern: str = "uniform"
    count_mode: str = "fixed"
    index_order: str = "sorted"
    batch: int = 1
    fsa_applicable: bool = False

    @property
    def query_heads(self) -> int:
        return 64

    @property
    def kv_heads(self) -> int:
        return self.query_heads // self.gqa

    @property
    def selector_supported(self) -> bool:
        return (
            self.gqa == 16
            and self.qk_dim == 192
            and self.value_dim == 128
            and self.block_size == 64
            and self.topk == 16
        )


def build_matrix() -> list[Case]:
    """Return the matrix fixed before any Phase 4 measurements."""
    cases: list[Case] = []
    for length in LENGTHS:
        for pattern in PATTERNS:
            for count_mode in COUNTS:
                for order in ORDERS:
                    cases.append(Case(
                        f"contract_t{length // 1024}k_{pattern}_{count_mode}_{order}",
                        "contract", length=length, pattern=pattern,
                        count_mode=count_mode, index_order=order,
                    ))

    for length in LENGTHS:
        cases.append(Case(
            f"batch2_t{length // 1024}k_uniform_fixed_sorted", "batch",
            length=length, batch=2,
        ))

    base = Case("base", "shape")
    shape_cases = [
        replace(base, case_id="dqk64", qk_dim=64),
        replace(base, case_id="dqk128_equald", qk_dim=128, fsa_applicable=True),
        replace(base, case_id="dv64", value_dim=64),
        replace(base, case_id="dv96", value_dim=96),
        replace(base, case_id="block32", block_size=32),
        replace(base, case_id="topk4", topk=4),
        replace(base, case_id="topk8", topk=8),
        replace(base, case_id="equald64_t8k", qk_dim=64, value_dim=64, fsa_applicable=True),
        replace(base, case_id="equald64_t32k", length=32768, qk_dim=64, value_dim=64, fsa_applicable=True),
        replace(base, case_id="equald128_t32k", length=32768, qk_dim=128, fsa_applicable=True),
    ]
    cases.extend(shape_cases)
    assert len(cases) == 88
    assert len({case.case_id for case in cases}) == len(cases)
    return cases


def profile_case(case: Case, seed: int, length: int | None = None) -> ProfileCase:
    return ProfileCase(
        case.case_id, case.length if length is None else length, case.pattern,
        case.count_mode, case.index_order, batch=1, query_heads=case.query_heads,
        kv_heads=case.kv_heads, qk_dim=case.qk_dim, value_dim=case.value_dim,
        block_size=case.block_size, topk=case.topk, seed=seed,
    )


def make_batched_selection(case: Case, seed: int, length: int | None = None):
    parts_i, parts_c = [], []
    for batch_idx in range(case.batch):
        one = profile_case(case, seed + batch_idx * 1009, length)
        indices, counts = make_selection(one, "cuda:0")
        parts_i.append(indices)
        parts_c.append(counts)
    return torch.cat(parts_i), torch.cat(parts_c)


def make_inputs(case: Case, seed: int, length: int | None = None):
    actual_length = case.length if length is None else length
    torch.manual_seed(100000 + seed)
    device = torch.device("cuda:0")
    q = torch.randn(
        (case.batch, actual_length, case.query_heads, case.qk_dim),
        device=device, dtype=torch.bfloat16,
    )
    k = torch.randn(
        (case.batch, actual_length, case.kv_heads, case.qk_dim),
        device=device, dtype=torch.bfloat16,
    )
    v = torch.randn(
        (case.batch, actual_length, case.kv_heads, case.value_dim),
        device=device, dtype=torch.bfloat16,
    )
    do = torch.randn(
        (case.batch, actual_length, case.query_heads, case.value_dim),
        device=device, dtype=torch.bfloat16,
    )
    indices, counts = make_batched_selection(case, seed, actual_length)
    scale = case.qk_dim**-0.5
    output, lse = parallel_nsa_fwd(
        q, k, v, indices, counts, case.block_size, scale,
    )
    return q, k, v, do, indices, counts, output, lse, scale


def run_a1(values, case: Case):
    q, k, v, do, indices, counts, output, lse, scale = values
    if case.selector_supported:
        return parallel_nsa_bwd_a1_selected(
            q, k, v, output, lse, do, indices, counts, case.block_size, scale,
            variant="deferred_map", development_flag=A1_REMEDIATION_FLAG,
            trusted_validated_indices=True,
        )
    delta = parallel_nsa_bwd_preprocess(output, do)
    dq = launch_dq(
        q, k, v, lse, delta, do, indices, counts, case.block_size, scale,
    )
    reverse_map = build_reverse_query_map(
        indices, counts, case.block_size, trusted_validated_indices=True,
    )
    dk, dv = launch_a1_dkv(
        q, k, v, lse, delta, do, reverse_map, case.block_size, scale,
    )
    return dq, dk, dv, reverse_map


def run_baseline(values, case: Case):
    q, k, v, do, indices, counts, output, lse, scale = values
    return parallel_nsa_bwd(
        q, k, v, output, lse, do, indices, counts, case.block_size, scale,
    )


def distribution(samples: list[float]) -> dict:
    tensor = torch.tensor(samples, dtype=torch.float64)
    mean = statistics.fmean(samples)
    return {
        "median_ms": float(tensor.quantile(0.50)),
        "p95_ms": float(tensor.quantile(0.95)),
        "mean_ms": mean,
        "variance_ms2": statistics.variance(samples) if len(samples) > 1 else 0.0,
        "cv_percent": 100 * statistics.stdev(samples) / mean if len(samples) > 1 else 0.0,
        "min_ms": min(samples), "max_ms": max(samples), "samples_ms": samples,
    }


def measure(fn) -> dict:
    for _ in range(WARMUPS):
        value = fn()
        del value
    torch.cuda.synchronize()
    samples = []
    for _ in range(SAMPLES):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        value = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del value
    return distribution(samples)


def tensor_bytes(value) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, (tuple, list)):
        return sum(tensor_bytes(item) for item in value)
    return 0


def measure_memory(fn) -> dict:
    warm = fn()
    del warm
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base_allocated = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    record = {
        "base_allocated_bytes": base_allocated,
        "base_reserved_bytes": base_reserved,
        "peak_incremental_allocated_bytes": torch.cuda.max_memory_allocated() - base_allocated,
        "peak_incremental_reserved_bytes": torch.cuda.max_memory_reserved() - base_reserved,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
    del result
    return record


def correctness(case: Case, seed: int) -> dict:
    # The unchanged Phase 1 oracle is intentionally Python-loop based. Use the
    # established partial-block gate while preserving every non-length axis.
    oracle_length = 193 if case.block_size == 64 else 97
    values = make_inputs(case, seed, oracle_length)
    q, k, v, do, indices, counts, output, _, scale = values
    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)
    output_ref = selected_attention_reference(
        q_ref, k_ref, v_ref, indices, counts, case.block_size, scale,
    )
    output_ref.backward(do.float())
    dq, dk, dv, _ = run_a1(values, case)
    torch.cuda.synchronize()
    errors = {
        "output": relative_rmse(output_ref, output),
        "dq": relative_rmse(q_ref.grad, dq),
        "dk": relative_rmse(k_ref.grad, dk),
        "dv": relative_rmse(v_ref.grad, dv),
    }
    finite = {
        "output": bool(torch.isfinite(output).all()),
        "dq": bool(torch.isfinite(dq).all()),
        "dk": bool(torch.isfinite(dk).all()),
        "dv": bool(torch.isfinite(dv).all()),
    }
    passed = (
        errors["output"] <= 0.015
        and all(errors[name] <= 0.02 for name in ("dq", "dk", "dv"))
        and all(finite.values())
    )
    return {
        "oracle": "unchanged phase1.selected_attention_reference",
        "oracle_length": oracle_length,
        "requested_length": case.length,
        "length_evidence": "shape-equivalent partial-causal gate",
        "errors": errors, "finite": finite, "pass": passed,
    }


def benchmark(case: Case, seed: int) -> dict:
    values = make_inputs(case, seed)
    q, k, v, do, indices, counts, output, lse, scale = values
    delta = parallel_nsa_bwd_preprocess(output, do)
    block_mask = parallel_nsa_block_mask(indices, counts, None, case.block_size)
    reverse_map = build_reverse_query_map(
        indices, counts, case.block_size, trusted_validated_indices=True,
    )
    result = {
        "baseline_total": measure(lambda: run_baseline(values, case)),
        "a1_total": measure(lambda: run_a1(values, case)),
        "accounting": {
            "baseline_delta_and_mask_inside_total": True,
            "a1_delta_and_reverse_map_inside_total": True,
        },
        "workspace": {
            "baseline_explicit_bytes": tensor_bytes((delta, block_mask)),
            "a1_explicit_persistent_bytes": reverse_map.persistent_bytes,
            "baseline_memory": measure_memory(lambda: run_baseline(values, case)),
            "a1_memory": measure_memory(lambda: run_a1(values, case)),
        },
        "edge_count": reverse_map.edge_count,
    }
    actual = run_a1(values, case)
    result["actual_length_finite"] = {
        "dq": bool(torch.isfinite(actual[0]).all()),
        "dk": bool(torch.isfinite(actual[1]).all()),
        "dv": bool(torch.isfinite(actual[2]).all()),
    }
    del actual
    return result


def run_one(case: Case, seed: int, output: Path) -> None:
    payload = asdict(case) | {
        "selector_supported": case.selector_supported,
        "seed": seed,
        "protocol": {"warmups": WARMUPS, "samples": SAMPLES, "cuda_events": True},
    }
    try:
        signature = asdict(replace(case, case_id="oracle", family="oracle", length=0))
        digest = hashlib.sha256(
            json.dumps([signature, seed], sort_keys=True).encode()
        ).hexdigest()[:24]
        cache_path = output.parent / "correctness-cache" / f"{digest}.json"
        if cache_path.exists():
            gate = json.loads(cache_path.read_text())
        else:
            gate = correctness(case, seed)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n")
        gate = gate | {"requested_length": case.length}
        payload["correctness"] = gate
        if not gate["pass"]:
            payload["status"] = "incorrect"
        else:
            payload["benchmark"] = benchmark(case, seed)
            payload["status"] = "measured"
    except torch.OutOfMemoryError as error:
        payload.update(status="oom", reason=str(error))
        torch.cuda.empty_cache()
    except Exception as error:
        payload.update(status="unsupported", reason=f"{type(error).__name__}: {error}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"case_id": case.case_id, "seed": seed, "status": payload["status"]}))


def aggregate(raw_dir: Path, output_dir: Path) -> None:
    cases = build_matrix()
    raw = {}
    for path in raw_dir.glob("*.json"):
        item = json.loads(path.read_text())
        raw[(item["case_id"], item["seed"])] = item

    correctness_rows, rows = [], []
    for case in cases:
        seeded = [raw.get((case.case_id, seed)) for seed in SEEDS]
        present = [item for item in seeded if item is not None]
        gates = [item["correctness"] for item in present if "correctness" in item]
        correctness_rows.append({
            "case": asdict(case), "selector_supported": case.selector_supported,
            "seeds_requested": list(SEEDS), "seeds_present": [item["seed"] for item in present],
            "seed_results": gates,
            "pass": len(gates) == len(SEEDS) and all(gate["pass"] for gate in gates),
        })
        statuses = [item["status"] for item in present]
        measured = [item for item in present if item["status"] == "measured"]
        baseline_samples = [
            sample for item in measured
            for sample in item["benchmark"]["baseline_total"]["samples_ms"]
        ]
        a1_samples = [
            sample for item in measured
            for sample in item["benchmark"]["a1_total"]["samples_ms"]
        ]
        if "incorrect" in statuses:
            classification = "incorrect"
        elif "oom" in statuses:
            classification = "OOM"
        elif len(measured) != len(SEEDS):
            classification = "unsupported"
        else:
            base_median = statistics.median(baseline_samples)
            a1_median = statistics.median(a1_samples)
            improvement = 100 * (base_median - a1_median) / base_median
            if improvement >= 5:
                classification = "supported and faster"
            elif improvement > -5:
                classification = "supported but neutral"
            else:
                classification = "supported but slower"
        base_dist = distribution(baseline_samples) if baseline_samples else {}
        a1_dist = distribution(a1_samples) if a1_samples else {}
        memory = [item["benchmark"]["workspace"] for item in measured]
        rows.append(asdict(case) | {
            "selector_supported": case.selector_supported,
            "classification": classification,
            "seeds_completed": len(present),
            "correctness_pass": len(gates) == len(SEEDS) and all(gate["pass"] for gate in gates),
            "baseline_median_ms": base_dist.get("median_ms"),
            "baseline_p95_ms": base_dist.get("p95_ms"),
            "baseline_variance_ms2": base_dist.get("variance_ms2"),
            "a1_median_ms": a1_dist.get("median_ms"),
            "a1_p95_ms": a1_dist.get("p95_ms"),
            "a1_variance_ms2": a1_dist.get("variance_ms2"),
            "improvement_percent": (
                100 * (base_dist["median_ms"] - a1_dist["median_ms"]) / base_dist["median_ms"]
                if base_dist else None
            ),
            "a1_explicit_workspace_bytes_max": max(
                (entry["a1_explicit_persistent_bytes"] for entry in memory), default=None,
            ),
            "a1_peak_incremental_allocated_bytes_max": max(
                (entry["a1_memory"]["peak_incremental_allocated_bytes"] for entry in memory), default=None,
            ),
            "a1_peak_incremental_reserved_bytes_max": max(
                (entry["a1_memory"]["peak_incremental_reserved_bytes"] for entry in memory), default=None,
            ),
            "a1_peak_allocated_bytes_max": max(
                (entry["a1_memory"]["peak_allocated_bytes"] for entry in memory), default=None,
            ),
            "a1_peak_reserved_bytes_max": max(
                (entry["a1_memory"]["peak_reserved_bytes"] for entry in memory), default=None,
            ),
            "baseline_peak_incremental_allocated_bytes_max": max(
                (entry["baseline_memory"]["peak_incremental_allocated_bytes"] for entry in memory), default=None,
            ),
            "baseline_peak_incremental_reserved_bytes_max": max(
                (entry["baseline_memory"]["peak_incremental_reserved_bytes"] for entry in memory), default=None,
            ),
            "baseline_peak_allocated_bytes_max": max(
                (entry["baseline_memory"]["peak_allocated_bytes"] for entry in memory), default=None,
            ),
            "baseline_peak_reserved_bytes_max": max(
                (entry["baseline_memory"]["peak_reserved_bytes"] for entry in memory), default=None,
            ),
            "fsa_status": "pending" if case.fsa_applicable else "not semantically applicable",
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "correctness.json").write_text(json.dumps({
        "oracle_sha256": "bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a",
        "seeds": list(SEEDS), "thresholds": {"output": 0.015, "dq": 0.02, "dk": 0.02, "dv": 0.02},
        "rows": correctness_rows,
    }, indent=2, sort_keys=True) + "\n")
    fields = list(rows[0])
    with (output_dir / "generalization.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "matrix.json").write_text(json.dumps({
        "registered_before_measurement": True,
        "design": "contract factorial plus predeclared one-variable and FSA-applicable cases",
        "seeds": list(SEEDS), "warmups": WARMUPS, "samples_per_seed": SAMPLES,
        "cases": [asdict(case) for case in cases],
    }, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "cases": len(rows),
        "classifications": {name: sum(row["classification"] == name for row in rows) for name in sorted({row["classification"] for row in rows})},
    }))


def orchestrate(output_dir: Path) -> None:
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = output_dir / "matrix.json"
    if not matrix_path.exists():
        matrix_path.write_text(json.dumps({
            "registered_before_measurement": True,
            "created_before_raw_results": True,
            "seeds": list(SEEDS), "warmups": WARMUPS, "samples_per_seed": SAMPLES,
            "cases": [asdict(case) for case in build_matrix()],
        }, indent=2, sort_keys=True) + "\n")
    for case in build_matrix():
        for seed in SEEDS:
            output = raw_dir / f"{case.case_id}-seed{seed}.json"
            if output.exists():
                continue
            command = [
                sys.executable, "-m", "phase4.run_generalization",
                "--output-dir", str(output_dir), "--case-id", case.case_id,
                "--seed", str(seed), "--raw-output", str(output),
            ]
            completed = subprocess.run(command, env=os.environ.copy(), text=True)
            if completed.returncode != 0 and not output.exists():
                output.write_text(json.dumps({
                    **asdict(case), "selector_supported": case.selector_supported,
                    "seed": seed, "status": "unsupported",
                    "reason": f"isolated process exit {completed.returncode}",
                }, indent=2, sort_keys=True) + "\n")
    aggregate(raw_dir, output_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase4"))
    parser.add_argument("--case-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--raw-output", type=Path)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    if args.aggregate_only:
        aggregate(args.output_dir / "raw", args.output_dir)
        return
    if args.case_id:
        case = next(case for case in build_matrix() if case.case_id == args.case_id)
        if args.seed is None or args.raw_output is None:
            parser.error("--case-id requires --seed and --raw-output")
        run_one(case, args.seed, args.raw_output)
        return
    orchestrate(args.output_dir)


if __name__ == "__main__":
    main()

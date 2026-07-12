"""Run the pre-registered equal-D Phase 4 cases in the isolated FSA env."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from phase1.selected_attention_reference import selected_attention_reference
from phase2c.common import ComparisonCase, component_metrics, make_inputs
from phase2c.run_benchmarks import benchmark_fsa
from phase2c.run_correctness import run_fsa


SEEDS = (17, 41, 97)


@dataclass(frozen=True)
class FsaCase:
    case_id: str
    length: int
    qk_dim: int
    value_dim: int
    gqa: int = 16
    pattern: str = "uniform"
    count_mode: str = "fixed"
    block_size: int = 64
    topk: int = 16
    batch: int = 1

    @property
    def kv_heads(self) -> int:
        return 4


def fsa_cases() -> list[FsaCase]:
    return [
        FsaCase("dqk128_equald", 8192, 128, 128),
        FsaCase("equald64_t8k", 8192, 64, 64),
        FsaCase("equald64_t32k", 32768, 64, 64),
        FsaCase("equald128_t32k", 32768, 128, 128),
    ]


def comparison_case(case, seed: int, length: int | None = None) -> ComparisonCase:
    return ComparisonCase(
        case.case_id, case.length if length is None else length, case.gqa,
        case.qk_dim, case.value_dim, case.pattern, case.count_mode,
        kv_heads=case.kv_heads, block_size=case.block_size, topk=case.topk,
        seed=seed,
    )


def correctness(case, seed: int) -> dict:
    tiny = comparison_case(case, seed, 193)
    q, k, v, do, indices, counts = make_inputs(tiny)
    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)
    output_ref = selected_attention_reference(
        q_ref, k_ref, v_ref, indices, counts, tiny.block_size,
        tiny.qk_dim**-0.5,
    )
    output_ref.backward(do.float())
    actual = run_fsa(tiny, q, k, v, do, indices, counts)
    metrics = {
        name: component_metrics(reference, value)
        for name, reference, value in zip(
            ("output", "dq", "dk", "dv"),
            (output_ref, q_ref.grad, k_ref.grad, v_ref.grad), actual,
        )
    }
    finite = {
        name: bool(torch.isfinite(value).all())
        for name, value in zip(("output", "dq", "dk", "dv"), actual)
    }
    return {
        "oracle": "unchanged phase1.selected_attention_reference",
        "oracle_length": 193,
        "metrics": metrics,
        "finite": finite,
        "pass": all(value["relative_rmse"] <= (0.015 if name == "output" else 0.02)
                    for name, value in metrics.items()) and all(finite.values()),
    }


def run_one(case, seed: int, output: Path) -> None:
    payload = {
        "case_id": case.case_id, "seed": seed,
        "shape": {
            "length": case.length, "GQA": case.gqa, "Dqk": case.qk_dim,
            "Dv": case.value_dim, "block_size": case.block_size,
            "topk": case.topk, "batch": case.batch,
        },
        "implementation": "Flash Sparse Attention",
        "commit": "7ff144fd7ff485dc4220d439f31cc1708b64fef3",
        "compatibility_patch": "results/phase2/comparison/fsa-compatibility.patch",
    }
    try:
        gate = correctness(case, seed)
        payload["correctness"] = gate
        if not gate["pass"]:
            payload["status"] = "incorrect"
        else:
            payload["benchmark"] = benchmark_fsa(comparison_case(case, seed))
            payload["status"] = "measured"
    except torch.OutOfMemoryError as error:
        payload.update(status="oom", reason=str(error))
    except Exception as error:
        payload.update(status="unsupported", reason=f"{type(error).__name__}: {error}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"case_id": case.case_id, "seed": seed, "status": payload["status"]}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase4/raw/fsa"))
    parser.add_argument("--case-id")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--raw-output", type=Path)
    args = parser.parse_args()
    cases = fsa_cases()
    if args.case_id:
        case = next(case for case in cases if case.case_id == args.case_id)
        if args.seed is None or args.raw_output is None:
            parser.error("--case-id requires --seed and --raw-output")
        run_one(case, args.seed, args.raw_output)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for case in cases:
        for seed in SEEDS:
            output = args.output_dir / f"{case.case_id}-seed{seed}.json"
            command = [
                sys.executable, "-m", "phase4.run_fsa_comparator",
                "--case-id", case.case_id, "--seed", str(seed),
                "--raw-output", str(output),
            ]
            completed = subprocess.run(command, env=os.environ.copy())
            if completed.returncode and not output.exists():
                output.write_text(json.dumps({
                    "case_id": case.case_id, "seed": seed,
                    "status": "unsupported",
                    "reason": f"isolated process exit {completed.returncode}",
                }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

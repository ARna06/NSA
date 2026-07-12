"""Oracle-gated validation matrix for the Triton mean-pooling helper."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from compatibility.mean_pooling_reference import mean_pooling_reference
from fla.ops.utils import mean_pooling
from phase1.selected_attention_reference import max_abs_error, relative_rmse


SEEDS = (17, 41, 97)


@dataclass(frozen=True)
class Case:
    name: str
    dtype: str
    batch: int
    length: int
    heads: int
    dimension: int
    chunk_size: int
    offsets: tuple[int, ...] | None = None


CASES = (
    Case("bf16_scalar_full", "bfloat16", 1, 1, 1, 1, 1),
    Case("bf16_partial_63", "bfloat16", 1, 63, 4, 192, 64),
    Case("bf16_full_64", "bfloat16", 1, 64, 4, 128, 64),
    Case("bf16_partial_65", "bfloat16", 1, 65, 4, 192, 64),
    Case("bf16_partial_129_b32", "bfloat16", 1, 129, 4, 128, 32),
    Case("bf16_batch2_partial", "bfloat16", 2, 130, 4, 128, 64),
    Case("fp32_partial_65", "float32", 1, 65, 4, 96, 64),
    Case("fp32_paper_length", "float32", 1, 2048, 4, 192, 64),
    Case("bf16_varlen_boundaries", "bfloat16", 1, 130, 4, 128, 64, (0, 1, 65, 130)),
    Case("fp32_varlen_partials", "float32", 1, 127, 2, 64, 32, (0, 63, 127)),
)


def dtype_for(case: Case) -> torch.dtype:
    return {"bfloat16": torch.bfloat16, "float32": torch.float32}[case.dtype]


def run(case: Case, seed: int) -> dict:
    torch.manual_seed(seed)
    dtype = dtype_for(case)
    x = torch.randn(
        (case.batch, case.length, case.heads, case.dimension),
        device="cuda", dtype=dtype,
    )
    offsets = None if case.offsets is None else torch.tensor(
        case.offsets, device="cuda", dtype=torch.int64,
    )
    actual_x = x.detach().clone().requires_grad_(True)
    reference_x = x.detach().clone().requires_grad_(True)
    actual = mean_pooling(actual_x, case.chunk_size, offsets)
    reference = mean_pooling_reference(reference_x, case.chunk_size, offsets)
    torch.manual_seed(1000 + seed)
    upstream = torch.randn_like(reference)
    (actual_dx,) = torch.autograd.grad(actual, actual_x, upstream)
    (reference_dx,) = torch.autograd.grad(reference, reference_x, upstream)
    output_rmse = relative_rmse(reference, actual)
    gradient_rmse = relative_rmse(reference_dx, actual_dx)
    threshold = 0.005 if dtype == torch.bfloat16 else 1e-5
    finite = all(
        bool(torch.isfinite(value).all())
        for value in (actual, reference, actual_dx, reference_dx)
    )
    return {
        "seed": seed,
        "output_shape": list(actual.shape),
        "output": {
            "relative_rmse": output_rmse,
            "max_abs_error": max_abs_error(reference, actual),
        },
        "input_gradient": {
            "relative_rmse": gradient_rmse,
            "max_abs_error": max_abs_error(reference_dx, actual_dx),
        },
        "threshold": threshold,
        "finite": finite,
        "pass": finite and output_rmse <= threshold and gradient_rmse <= threshold,
    }


def high_precision_oracle_checks() -> dict:
    torch.manual_seed(123)
    fixed = torch.randn((2, 5, 2, 3), dtype=torch.float64, requires_grad=True)
    variable = torch.randn((1, 7, 2, 3), dtype=torch.float64, requires_grad=True)
    offsets = torch.tensor([0, 2, 7], dtype=torch.int64)
    return {
        "fixed_partial_fp64_gradcheck": bool(torch.autograd.gradcheck(
            lambda value: mean_pooling_reference(value, 3),
            (fixed,), eps=1e-6, atol=1e-7, rtol=1e-5, fast_mode=True,
        )),
        "variable_partial_fp64_gradcheck": bool(torch.autograd.gradcheck(
            lambda value: mean_pooling_reference(value, 3, offsets),
            (variable,), eps=1e-6, atol=1e-7, rtol=1e-5, fast_mode=True,
        )),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for case in CASES:
        seed_results = [run(case, seed) for seed in SEEDS]
        row = asdict(case) | {
            "partial_final_block": any(
                ((right - left) % case.chunk_size) != 0
                for left, right in (
                    zip(case.offsets, case.offsets[1:])
                    if case.offsets is not None else ((0, case.length),)
                )
            ),
            "seed_results": seed_results,
            "pass": all(result["pass"] for result in seed_results),
        }
        rows.append(row)
        print(json.dumps({"case": case.name, "pass": row["pass"]}), flush=True)
    payload = {
        "contract": {
            "input_layout": "[B,T,H,D] contiguous",
            "output_layout": "[B,ceil(T/chunk),H,D] or packed total chunks",
            "reduction_axis": "tokens within each contiguous nonoverlapping chunk",
            "accumulation": "FP32 for BF16/FP32; FP64 for oracle gradcheck",
            "output_dtype": "same as input",
            "partial_block": "divide by valid tokens only",
            "variable_lengths": "chunks restart at every cu_seqlens boundary",
            "causal_semantics": "not applicable; pooling never mixes sequence boundaries",
            "backward": "broadcast dO/valid-token-count to each input token",
        },
        "seeds": list(SEEDS),
        "oracle_high_precision": high_precision_oracle_checks(),
        "rows": rows,
        "passed": all(row["pass"] for row in rows),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if not payload["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Deterministic Phase 2 profiling matrix and unique-index generator."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class ProfileCase:
    case_id: str
    length: int
    pattern: str
    count_mode: str
    index_order: str
    role: str = "headline"
    batch: int = 1
    query_heads: int = 64
    kv_heads: int = 4
    qk_dim: int = 192
    value_dim: int = 128
    block_size: int = 64
    topk: int = 16
    dtype: str = "bfloat16"
    seed: int = 0


def build_matrix() -> tuple[list[ProfileCase], list[ProfileCase]]:
    headline = []
    for length in (8192, 16384, 32768, 65536):
        for pattern in ("uniform", "local", "sink"):
            for count_mode in ("fixed", "variable"):
                for index_order in ("sorted", "unsorted"):
                    case_id = f"t{length // 1024}k_{pattern}_{count_mode}_{index_order}"
                    headline.append(ProfileCase(
                        case_id=case_id,
                        length=length,
                        pattern=pattern,
                        count_mode=count_mode,
                        index_order=index_order,
                        seed=9000 + length,
                    ))
    diagnostics = [
        ProfileCase("diag_t2k_uniform_fixed_sorted", 2048, "uniform", "fixed", "sorted", "diagnostic", seed=11048),
        ProfileCase("diag_t4k_uniform_fixed_sorted", 4096, "uniform", "fixed", "sorted", "diagnostic", seed=13096),
    ]
    return headline, diagnostics


def make_selection(case: ProfileCase, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate causal, unique active block IDs for every query/KV-head row."""
    token = torch.arange(case.length, device=device, dtype=torch.long)[:, None, None]
    head = torch.arange(case.kv_heads, device=device, dtype=torch.long)[None, :, None]
    slot = torch.arange(case.topk, device=device, dtype=torch.long)[None, None, :]
    available = token // case.block_size + 1
    maximum_count = available.clamp_max(case.topk)
    if case.count_mode == "fixed":
        counts = maximum_count
    elif case.count_mode == "variable":
        counts = 1 + ((token * 3 + head * 5 + case.seed) % maximum_count)
    else:
        raise ValueError(f"unknown count mode: {case.count_mode}")

    if case.pattern == "uniform":
        offset = (token * 17 + head * 29 + case.seed) % available
        candidates = (offset + slot) % available
    elif case.pattern == "local":
        candidates = available - 1 - slot
    elif case.pattern == "sink":
        candidates = torch.where(slot == 0, 0, available - slot)
    else:
        raise ValueError(f"unknown selection pattern: {case.pattern}")

    candidates = candidates.expand(-1, case.kv_heads, -1)
    active = slot < counts
    if case.index_order == "sorted":
        sentinel = torch.full_like(candidates, (case.length + case.block_size - 1) // case.block_size)
        candidates = torch.where(active, candidates, sentinel).sort(dim=-1).values
    elif case.index_order == "unsorted":
        source_slot = (slot + 1) % counts
        candidates = torch.gather(candidates, -1, source_slot.expand(-1, case.kv_heads, -1))
    else:
        raise ValueError(f"unknown index order: {case.index_order}")
    indices = candidates.masked_fill(~active, -1).unsqueeze(0).contiguous()
    counts = counts.expand(-1, case.kv_heads, -1).squeeze(-1).unsqueeze(0).contiguous()
    return indices, counts


def validate_selection(case: ProfileCase, indices: torch.Tensor, counts: torch.Tensor) -> dict:
    rows = indices.squeeze(0)
    row_counts = counts.squeeze(0)
    slot = torch.arange(case.topk, device=rows.device)[None, None, :]
    active = slot < row_counts[..., None]
    current_block = (torch.arange(case.length, device=rows.device) // case.block_size)[:, None, None]
    causal = bool(((rows >= 0) & (rows <= current_block) | ~active).all().item())
    equal = rows[..., :, None] == rows[..., None, :]
    active_pairs = active[..., :, None] & active[..., None, :]
    diagonal = torch.eye(case.topk, device=rows.device, dtype=torch.bool)
    unique = not bool((equal & active_pairs & ~diagonal).any().item())
    if case.index_order == "sorted":
        ordered = bool(((rows[..., 1:] >= rows[..., :-1]) | ~active[..., 1:]).all().item())
    else:
        descent = (rows[..., 1:] < rows[..., :-1]) & active[..., 1:]
        ordered = bool(descent.any().item())
    return {
        "causal_active_ids": causal,
        "unique_active_ids": unique,
        "order_property": ordered,
        "minimum_count": int(row_counts.min().item()),
        "maximum_count": int(row_counts.max().item()),
        "pass": causal and unique and ordered,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase2/profiling-setup"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    headline, diagnostics = build_matrix()
    all_cases = headline + diagnostics
    validations = {}
    for case in all_cases:
        indices, counts = make_selection(case, "cpu")
        validations[case.case_id] = validate_selection(case, indices, counts)
        if not validations[case.case_id]["pass"]:
            raise RuntimeError(f"selection validation failed for {case.case_id}: {validations[case.case_id]}")

    payload = {
        "contract": {
            "dtype": "bfloat16",
            "fixed_indices": True,
            "unique_active_block_ids": True,
            "duplicates_excluded": True,
            "causal": True,
            "query_heads": 64,
            "kv_heads": 4,
            "gqa_ratio": 16,
            "qk_dim": 192,
            "value_dim": 128,
            "block_size": 64,
            "topk": 16,
        },
        "headline_count": len(headline),
        "diagnostic_count": len(diagnostics),
        "headline": [asdict(case) | {"validation": validations[case.case_id]} for case in headline],
        "diagnostics": [asdict(case) | {"validation": validations[case.case_id]} for case in diagnostics],
    }
    (args.output_dir / "profiling-matrix.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    with (args.output_dir / "profiling-matrix.csv").open("w", newline="") as handle:
        fields = list(asdict(all_cases[0])) + ["causal_active_ids", "unique_active_ids", "order_property"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in all_cases:
            validation = validations[case.case_id]
            writer.writerow(asdict(case) | {
                "causal_active_ids": validation["causal_active_ids"],
                "unique_active_ids": validation["unique_active_ids"],
                "order_property": validation["order_property"],
            })
    print(json.dumps({"headline": len(headline), "diagnostics": len(diagnostics), "validated": len(validations)}))


if __name__ == "__main__":
    main()

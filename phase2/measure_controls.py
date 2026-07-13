"""Measure Phase 2B selection controls without changing the FLA kernels."""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import (
    parallel_nsa_block_mask,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)

from phase1.benchmark_selected_backward import latency_distribution
from phase1.selected_attention_stages import launch_dkv, launch_dq
from phase2.profiling_matrix import ProfileCase, make_selection, validate_selection


def concentration(case: ProfileCase, indices: torch.Tensor, counts: torch.Tensor) -> dict:
    slots = torch.arange(case.topk, device=indices.device)[None, None, None, :]
    active = slots < counts[..., None]
    active_ids = indices[active]
    hits = torch.bincount(active_ids, minlength=case.length // case.block_size).double().cpu()
    nonzero = hits[hits > 0]
    mean = float(hits.mean().item())
    return {
        "active_hits": int(active_ids.numel()),
        "blocks_with_hits": int(nonzero.numel()),
        "hit_mean": mean,
        "hit_p50": float(hits.quantile(0.50).item()),
        "hit_p95": float(hits.quantile(0.95).item()),
        "hit_max": int(hits.max().item()),
        "hit_cv": float(hits.std().item() / mean) if mean else 0.0,
        "max_to_mean": float(hits.max().item() / mean) if mean else 0.0,
        "sink_block_share": float(hits[0].item() / active_ids.numel()),
    }


def measure(case: ProfileCase) -> dict:
    torch.manual_seed(case.seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, case.length, case.query_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, case.length, case.kv_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, case.length, case.kv_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    upstream = torch.randn((1, case.length, case.query_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    indices, counts = make_selection(case, device)
    scale = case.qk_dim**-0.5
    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, case.block_size, scale)
    delta = parallel_nsa_bwd_preprocess(output, upstream)
    block_mask = parallel_nsa_block_mask(indices, counts, None, case.block_size)
    torch.cuda.synchronize(device)

    timings = {
        "dq": latency_distribution(
            lambda: launch_dq(q, k, v, lse, delta, upstream, indices, counts, case.block_size, scale), 3, 10
        ),
        "block_mask": latency_distribution(
            lambda: parallel_nsa_block_mask(indices, counts, None, case.block_size), 3, 10
        ),
        "dk_dv": latency_distribution(
            lambda: launch_dkv(q, k, v, lse, delta, upstream, block_mask, case.block_size, scale), 3, 10
        ),
    }
    for timing in timings.values():
        mean = statistics.fmean(timing["samples_ms"])
        timing["cv_percent"] = 100 * statistics.stdev(timing["samples_ms"]) / mean
    result = asdict(case) | {
        "selection_validation": validate_selection(case, indices, counts),
        "concentration": concentration(case, indices, counts),
        "timings": timings,
    }
    del q, k, v, upstream, indices, counts, output, lse, delta, block_mask
    torch.cuda.empty_cache()
    return result


def main() -> None:
    output_dir = Path("results/phase2/profiles")
    cases = [
        ProfileCase(
            f"t{length // 1024}k_{pattern}_fixed_sorted", length, pattern, "fixed", "sorted",
            seed=9000 + length,
        )
        for length in (8192, 32768, 65536)
        for pattern in ("uniform", "local", "sink")
    ]
    cases.extend([
        ProfileCase("t64k_uniform_variable_sorted", 65536, "uniform", "variable", "sorted", seed=74536),
        ProfileCase("t64k_uniform_fixed_unsorted", 65536, "uniform", "fixed", "unsorted", seed=74536),
    ])
    results = []
    for case in cases:
        result = measure(case)
        results.append(result)
        print(json.dumps({
            "case": case.case_id,
            "dq_ms": result["timings"]["dq"]["median_ms"],
            "dk_dv_ms": result["timings"]["dk_dv"]["median_ms"],
            "hit_cv": result["concentration"]["hit_cv"],
        }), flush=True)
    (output_dir / "selection-controls.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    with (output_dir / "selection-controls.csv").open("w", newline="") as handle:
        fields = [
            "case_id", "length", "pattern", "count_mode", "index_order", "active_hits",
            "hit_cv", "max_to_mean", "sink_block_share", "dq_median_ms", "dk_dv_median_ms",
            "block_mask_median_ms", "dq_cv_percent", "dk_dv_cv_percent",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            concentration_result = result["concentration"]
            timings = result["timings"]
            writer.writerow({
                "case_id": result["case_id"], "length": result["length"], "pattern": result["pattern"],
                "count_mode": result["count_mode"], "index_order": result["index_order"],
                "active_hits": concentration_result["active_hits"], "hit_cv": concentration_result["hit_cv"],
                "max_to_mean": concentration_result["max_to_mean"],
                "sink_block_share": concentration_result["sink_block_share"],
                "dq_median_ms": timings["dq"]["median_ms"],
                "dk_dv_median_ms": timings["dk_dv"]["median_ms"],
                "block_mask_median_ms": timings["block_mask"]["median_ms"],
                "dq_cv_percent": timings["dq"]["cv_percent"],
                "dk_dv_cv_percent": timings["dk_dv"]["cv_percent"],
            })


if __name__ == "__main__":
    main()

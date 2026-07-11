"""Stage-level baseline benchmark for the unchanged FLA selected kernel."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from native_sparse_attention.ops.parallel import (
    parallel_nsa_block_mask,
    parallel_nsa_bwd,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)

from phase1.selected_attention_stages import launch_dkv, launch_dq


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    length: int
    query_heads: int
    kv_heads: int
    qk_dim: int
    value_dim: int
    block_size: int
    topk: int
    pattern: str = "uniform"
    warmup: int = 5
    repeats: int = 20


BASELINE_CASES = [
    BenchmarkCase("baseline_uniform_2k", 2048, 64, 4, 128, 128, 64, 16, "uniform"),
    BenchmarkCase("baseline_local_2k", 2048, 64, 4, 128, 128, 64, 16, "local"),
    BenchmarkCase("baseline_sink_2k", 2048, 64, 4, 128, 128, 64, 16, "sink"),
]

PAPER_CASES = [
    BenchmarkCase(f"paper_target_{length // 1024}k", length, 64, 4, 192, 128, 64, 16, "uniform", 3, 10)
    for length in (8192, 16384, 32768, 65536)
]

UNSUPPORTED_CASES = [
    BenchmarkCase("unsupported_gqa4_2k", 2048, 16, 4, 128, 128, 64, 16, "uniform", 3, 10),
]


def make_benchmark_selection(case: BenchmarkCase, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized unique-within-row fixed selections for benchmark setup."""
    token = torch.arange(case.length, device=device, dtype=torch.long)[:, None, None]
    head = torch.arange(case.kv_heads, device=device, dtype=torch.long)[None, :, None]
    slot = torch.arange(case.topk, device=device, dtype=torch.long)[None, None, :]
    available = token // case.block_size + 1
    active = slot < available
    if case.pattern == "uniform":
        offset = (token * 17 + head * 29) % available
        indices = (offset + slot) % available
    elif case.pattern == "local":
        indices = available - 1 - slot
    elif case.pattern == "sink":
        indices = torch.where(slot == 0, 0, available - slot)
    else:
        raise ValueError(f"unknown selection pattern: {case.pattern}")
    indices = indices.masked_fill(~active, -1).unsqueeze(0)
    counts = available.clamp_max(case.topk).expand(-1, case.kv_heads, -1).squeeze(-1).unsqueeze(0)
    return indices.contiguous(), counts.contiguous()


def latency_distribution(fn: Callable[[], object], warmup: int, repeats: int) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    values = torch.tensor(samples, dtype=torch.float64)
    return {
        "median_ms": float(values.quantile(0.50).item()),
        "p80_ms": float(values.quantile(0.80).item()),
        "p95_ms": float(values.quantile(0.95).item()),
        "min_ms": float(values.min().item()),
        "max_ms": float(values.max().item()),
        "samples_ms": samples,
    }


def benchmark_case(case: BenchmarkCase) -> dict:
    if case.query_heads % case.kv_heads:
        raise ValueError("query_heads must be divisible by kv_heads")
    device = torch.device("cuda:0")
    torch.manual_seed(9000 + case.length)
    q = torch.randn((1, case.length, case.query_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, case.length, case.kv_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, case.length, case.kv_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    upstream = torch.randn((1, case.length, case.query_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    indices, counts = make_benchmark_selection(case, device)
    scale = case.qk_dim**-0.5

    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, case.block_size, scale)
    delta = parallel_nsa_bwd_preprocess(output, upstream)
    block_mask = parallel_nsa_block_mask(indices, counts, None, case.block_size)
    torch.cuda.synchronize(device)

    group_size = case.query_heads // case.kv_heads
    dkv_supported = group_size >= 16
    functions = {
        "forward": lambda: parallel_nsa_fwd(q, k, v, indices, counts, case.block_size, scale),
        "preprocessing": lambda: (
            parallel_nsa_bwd_preprocess(output, upstream),
            parallel_nsa_block_mask(indices, counts, None, case.block_size),
        ),
        "dq": lambda: launch_dq(q, k, v, lse, delta, upstream, indices, counts, case.block_size, scale),
    }
    if dkv_supported:
        functions["dk_dv"] = lambda: launch_dkv(
            q, k, v, lse, delta, upstream, block_mask, case.block_size, scale
        )
        functions["backward_total"] = lambda: parallel_nsa_bwd(
            q, k, v, output, lse, upstream, indices, counts, case.block_size, scale
        )
    timings = {
        name: latency_distribution(fn, case.warmup, case.repeats)
        for name, fn in functions.items()
    }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    output_memory, lse_memory = parallel_nsa_fwd(q, k, v, indices, counts, case.block_size, scale)
    if dkv_supported:
        parallel_nsa_bwd(
            q, k, v, output_memory, lse_memory, upstream, indices, counts, case.block_size, scale
        )
        peak_scope = "forward+total_backward"
    else:
        delta_memory = parallel_nsa_bwd_preprocess(output_memory, upstream)
        launch_dq(q, k, v, lse_memory, delta_memory, upstream, indices, counts, case.block_size, scale)
        peak_scope = "forward+preprocessing+dq"
    torch.cuda.synchronize(device)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)

    return asdict(case) | {
        "status": "supported" if dkv_supported else "unsupported_by_baseline",
        "stage_status": {
            "forward": "supported",
            "preprocessing": "supported",
            "dq": "supported",
            "dk_dv": "supported" if dkv_supported else "unsupported",
            "backward_total": "supported" if dkv_supported else "unsupported",
        },
        "unsupported_reason": None if dkv_supported else "dK/dV tl.dot reduction requires GQA group size >= 16",
        "timings": timings,
        "peak_allocated_mib": peak_allocated / 1024**2,
        "peak_reserved_mib": peak_reserved / 1024**2,
        "peak_scope": peak_scope,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("baseline", "paper", "unsupported", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase1"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    suites = {"baseline": BASELINE_CASES, "paper": PAPER_CASES, "unsupported": UNSUPPORTED_CASES}
    cases = suites[args.suite] if args.suite != "all" else BASELINE_CASES + PAPER_CASES + UNSUPPORTED_CASES

    results = []
    for case in cases:
        try:
            result = benchmark_case(case)
        except Exception as error:
            result = asdict(case) | {"status": "error", "error": f"{type(error).__name__}: {error}"}
        results.append(result)
        print(json.dumps(result, sort_keys=True), flush=True)

    output_stem = f"benchmark-{args.suite}"
    (args.output_dir / f"{output_stem}.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    with (args.output_dir / f"{output_stem}.csv").open("w", newline="") as handle:
        fieldnames = [
            "name", "status", "forward_ms", "backward_total_ms", "dq_ms", "dk_dv_ms",
            "preprocessing_ms", "peak_allocated_mib", "peak_reserved_mib", "error",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            timings = result.get("timings", {})
            writer.writerow({
                "name": result["name"],
                "status": result["status"],
                "forward_ms": timings.get("forward", {}).get("median_ms"),
                "backward_total_ms": timings.get("backward_total", {}).get("median_ms"),
                "dq_ms": timings.get("dq", {}).get("median_ms"),
                "dk_dv_ms": timings.get("dk_dv", {}).get("median_ms"),
                "preprocessing_ms": timings.get("preprocessing", {}).get("median_ms"),
                "peak_allocated_mib": result.get("peak_allocated_mib"),
                "peak_reserved_mib": result.get("peak_reserved_mib"),
                "error": result.get("error") or result.get("unsupported_reason"),
            })


if __name__ == "__main__":
    main()

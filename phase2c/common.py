"""Shared contracts and measurement utilities for Phase 2C."""

from __future__ import annotations

import math
import statistics
import time
from dataclasses import asdict, dataclass
from typing import Callable

import torch

from phase1.selected_attention_reference import max_abs_error, relative_rmse
from phase2.profiling_matrix import ProfileCase, make_selection


@dataclass(frozen=True)
class ComparisonCase:
    case_id: str
    length: int
    gqa_ratio: int
    qk_dim: int
    value_dim: int
    pattern: str
    count_mode: str
    kv_heads: int = 4
    block_size: int = 64
    topk: int = 16
    seed: int = 17

    @property
    def query_heads(self) -> int:
        return self.kv_heads * self.gqa_ratio

    def profile_case(self) -> ProfileCase:
        return ProfileCase(
            self.case_id, self.length, self.pattern, self.count_mode, "sorted",
            query_heads=self.query_heads, kv_heads=self.kv_heads, qk_dim=self.qk_dim,
            value_dim=self.value_dim, block_size=self.block_size, topk=self.topk,
            seed=self.seed,
        )

    def payload(self) -> dict:
        return asdict(self) | {"query_heads": self.query_heads}


def make_inputs(case: ComparisonCase, device: str = "cuda:0") -> tuple[torch.Tensor, ...]:
    torch.manual_seed(case.seed)
    q = torch.randn((1, case.length, case.query_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, case.length, case.kv_heads, case.qk_dim), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, case.length, case.kv_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    do = torch.randn((1, case.length, case.query_heads, case.value_dim), device=device, dtype=torch.bfloat16)
    indices, counts = make_selection(case.profile_case(), device)
    return q, k, v, do, indices, counts


def tensor_bytes(value: object) -> int:
    seen: set[int] = set()

    def visit(item: object) -> int:
        if isinstance(item, torch.Tensor):
            pointer = item.data_ptr()
            if pointer in seen:
                return 0
            seen.add(pointer)
            return item.numel() * item.element_size()
        if isinstance(item, dict):
            return sum(visit(child) for child in item.values())
        if isinstance(item, (tuple, list)):
            return sum(visit(child) for child in item)
        return 0

    return visit(value)


def distribution(samples: list[float]) -> dict:
    ordered = torch.tensor(samples, dtype=torch.float64)
    mean = statistics.fmean(samples)
    return {
        "median_ms": float(ordered.quantile(0.50)),
        "p80_ms": float(ordered.quantile(0.80)),
        "p95_ms": float(ordered.quantile(0.95)),
        "min_ms": min(samples), "max_ms": max(samples),
        "cv_percent": 100 * statistics.stdev(samples) / mean if len(samples) > 1 else 0.0,
        "samples_ms": samples,
    }


def measure(fn: Callable[[], object], warmup: int = 3, repeats: int = 7) -> dict:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    wall_samples, device_samples = [], []
    for _ in range(repeats):
        start_event, end_event = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        start_event.record()
        fn()
        end_event.record()
        end_event.synchronize()
        wall_samples.append((time.perf_counter() - wall_start) * 1000)
        device_samples.append(start_event.elapsed_time(end_event))
    return {"end_to_end": distribution(wall_samples), "kernel_only": distribution(device_samples)}


def component_metrics(reference: torch.Tensor, actual: torch.Tensor) -> dict:
    return {"max_abs_error": max_abs_error(reference, actual), "relative_rmse": relative_rmse(reference, actual)}


def passes(metrics: dict) -> bool:
    return all(value["relative_rmse"] <= 0.02 for value in metrics.values())


def benchmark_cases() -> list[ComparisonCase]:
    cases = []
    for length in (8192, 16384, 32768, 65536):
        for pattern in ("uniform", "local", "sink"):
            for count_mode in ("fixed", "variable"):
                cases.append(ComparisonCase(
                    f"paper_t{length // 1024}k_{pattern}_{count_mode}", length, 16, 192, 128,
                    pattern, count_mode, seed=9000 + length,
                ))
    for gqa in (1, 2, 4, 8, 16):
        for length in (8192, 16384, 32768, 65536):
            for pattern in ("uniform", "local", "sink"):
                for count_mode in ("fixed", "variable"):
                    cases.append(ComparisonCase(
                        f"equal_d128_gqa{gqa}_t{length // 1024}k_{pattern}_{count_mode}",
                        length, gqa, 128, 128, pattern, count_mode, seed=19000 + length + gqa,
                    ))
    return cases


def correctness_cases(seed: int) -> list[ComparisonCase]:
    specs = []
    for gqa in (1, 2, 4, 8, 16):
        for pattern in ("uniform", "local", "sink"):
            for counts in ("fixed", "variable"):
                specs.append((f"equal_d128_gqa{gqa}_{pattern}_{counts}", gqa, 128, 128, pattern, counts))
    for pattern in ("uniform", "local", "sink"):
        for counts in ("fixed", "variable"):
            specs.append((f"paper_gqa16_{pattern}_{counts}", 16, 192, 128, pattern, counts))
    return [
        ComparisonCase(name, 129, gqa, qk, value, pattern, counts, kv_heads=1, topk=4, seed=seed)
        for name, gqa, qk, value, pattern, counts in specs
    ]

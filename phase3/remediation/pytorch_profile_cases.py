"""PyTorch profiler traces for warmed baseline and approved-shape A1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_bwd
from torch.profiler import ProfilerActivity, profile

from phase3.remediation.expanded_experiments import Shape, generic_a1_backward, make_inputs


def summarize(prof) -> list[dict]:
    rows = []
    for item in prof.key_averages(group_by_input_shape=True):
        rows.append({
            "name": item.key, "calls": item.count,
            "self_cpu_time_total_us": item.self_cpu_time_total,
            "cpu_time_total_us": item.cpu_time_total,
            "self_device_time_total_us": getattr(item, "self_device_time_total", 0.0),
            "device_time_total_us": getattr(item, "device_time_total", 0.0),
            "cpu_memory_usage_bytes": item.cpu_memory_usage,
            "device_memory_usage_bytes": getattr(item, "device_memory_usage", 0),
            "input_shapes": item.input_shapes,
        })
    return sorted(rows, key=lambda row: row["self_device_time_total_us"], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shape = Shape(length=8192)
    summaries = []
    for pattern in ("uniform_random", "sink_heavy"):
        values = make_inputs(shape, pattern)
        q, k, v, do, indices, counts, o, lse, scale = values
        functions = {
            "baseline": lambda: parallel_nsa_bwd(
                q, k, v, o, lse, do, indices, counts, 64, scale
            ),
            "remediated_a1": lambda: generic_a1_backward(values, shape),
        }
        for path, fn in functions.items():
            for _ in range(3):
                value = fn()
                del value
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                record_shapes=True, profile_memory=True, with_stack=False,
            ) as prof:
                value = fn()
                torch.cuda.synchronize()
                del value
            trace = args.output_dir / f"t8k-{pattern}-{path}.json"
            prof.export_chrome_trace(str(trace))
            rows = summarize(prof)
            summary = {
                "evidence": "directly measured", "path": path,
                "pattern": pattern, "length": shape.length,
                "compilation_excluded": True, "trace": trace.name,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "events": rows,
            }
            summaries.append(summary)
            (args.output_dir / "pytorch-profiler-summary.json").write_text(
                json.dumps(summaries, indent=2, sort_keys=True) + "\n"
            )
            (args.output_dir / f"t8k-{pattern}-{path}-table.txt").write_text(
                prof.key_averages(group_by_input_shape=True).table(
                    sort_by="self_cuda_time_total", row_limit=80
                )
            )
            print(json.dumps({
                "path": path, "pattern": pattern,
                "trace": str(trace), "events": len(rows),
            }), flush=True)
        del values
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

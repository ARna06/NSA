"""Build machine-readable Phase 2B scaling and control summaries."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path("results/phase2/profiles")
LENGTHS = (8192, 16384, 32768, 65536)
PHASE1 = {
    "dk_dv": (12.187, 24.816, 63.366, 206.249),
    "dq": (6.959, 14.220, 28.864, 59.700),
    "preprocessing": (0.722, 1.418, 2.819, 5.653),
}


def scaling_rows() -> list[dict]:
    rows = []
    for stage, timings in PHASE1.items():
        for index, (length, timing) in enumerate(zip(LENGTHS, timings)):
            rows.append({
                "stage": stage,
                "length": length,
                "median_ms": timing,
                "ratio_from_previous": None if index == 0 else timing / timings[index - 1],
                "effective_exponent_from_previous": None if index == 0 else math.log2(timing / timings[index - 1]),
                "ratio_from_8k": timing / timings[0],
            })
    return rows


def telemetry_summary() -> dict:
    with (ROOT / "gpu-state/control-run-telemetry.csv").open() as handle:
        rows = list(csv.DictReader(handle, skipinitialspace=True))
    numeric = (
        "temperature.gpu", "power.draw [W]", "clocks.current.sm [MHz]",
        "clocks.current.memory [MHz]", "utilization.gpu [%]", "utilization.memory [%]",
    )
    result = {"samples": len(rows), "sample_period_ms": 200}
    for key in numeric:
        values = sorted(float(row[key].strip()) for row in rows)
        result[key] = {"min": values[0], "median": values[len(values) // 2], "max": values[-1]}
    for key in list(rows[0])[8:]:
        result[key] = sorted({row[key].strip() for row in rows})
    return result


def main() -> None:
    rows = scaling_rows()
    with (ROOT / "component-scaling.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    nsys = json.loads((ROOT / "nsys-warmed-timeline.json").read_text())
    controls = json.loads((ROOT / "selection-controls.json").read_text())
    summary = {
        "contract": {
            "dtype": "bfloat16", "fixed_indices": True, "unique_active_block_ids": True,
            "causal": True, "query_heads": 64, "kv_heads": 4, "gqa_ratio": 16,
            "qk_dim": 192, "value_dim": 128, "block_size": 64, "topk": 16,
        },
        "phase1_scaling": rows,
        "nsys": [{
            "length": result["length"], "gpu_span_ms_for_5_iterations": result["gpu_span_ms"],
            "total_gpu_gap_us": result["total_gpu_gap_us"],
            "max_gpu_gap_us": result["max_gpu_gap_us"],
            "cpu_submission_ms": result["nvtx_cpu_submission_ms"],
            "post_submission_synchronize_ms": result["post_nvtx_synchronize_ms"],
            "stage_medians_ms": {stage: data["median_ms"] for stage, data in result["stages"].items()},
        } for result in nsys],
        "selection_controls": [{
            "case_id": result["case_id"], "length": result["length"], "pattern": result["pattern"],
            "count_mode": result["count_mode"], "index_order": result["index_order"],
            "concentration": result["concentration"],
            "dq_median_ms": result["timings"]["dq"]["median_ms"],
            "dk_dv_median_ms": result["timings"]["dk_dv"]["median_ms"],
            "block_mask_median_ms": result["timings"]["block_mask"]["median_ms"],
        } for result in controls],
        "compile_resources": {
            "dq": {"registers_per_thread": 242, "dynamic_shared_bytes": 61440, "spill_load_bytes": 0, "spill_store_bytes": 0},
            "dk_dv_8k": {"registers_per_thread": 255, "dynamic_shared_bytes": 61440, "stack_bytes": 168, "spill_load_bytes": 164, "spill_store_bytes": 172},
            "dk_dv_64k": {"registers_per_thread": 255, "dynamic_shared_bytes": 61440, "stack_bytes": 168, "spill_load_bytes": 164, "spill_store_bytes": 172},
            "ptx_difference": "reverse-mask compile-time stride constants only",
            "atomic_instructions": 0,
        },
        "telemetry": telemetry_summary(),
        "ncu": {
            "status": "blocked",
            "error": "ERR_NVGPUCTRPERM",
            "driver_policy": "RmProfilingAdminOnly=1",
            "report_created": False,
        },
    }
    (ROOT / "phase2b-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

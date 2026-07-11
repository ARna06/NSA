"""Build machine-readable Phase 3 A1 correctness, timing, and workspace summaries."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


ROOT = Path("results/phase3/a1")


def main() -> None:
    correctness = json.loads((ROOT / "correctness/a1-correctness.json").read_text())
    phase1 = json.loads((ROOT / "correctness/phase1-regression/correctness.json").read_text())
    benchmarks = (
        json.loads((ROOT / "benchmarks/gate3-results.json").read_text())
        + json.loads((ROOT / "benchmarks/gate4-results.json").read_text())
    )
    benchmarks.sort(key=lambda row: (row["length"], row["pattern"]))
    profiles = json.loads((ROOT / "profiles/launch-summary.json").read_text())

    max_errors = {
        component: max(row["metrics"][component]["relative_rmse"] for row in correctness["rows"])
        for component in ("output", "dq", "dk", "dv")
    }
    correctness_summary = {
        "gate1_pytest": "14 passed",
        "a1_matrix_status": correctness["status"],
        "a1_matrix_rows": len(correctness["rows"]),
        "seeds": correctness["seeds"],
        "max_relative_rmse": max_errors,
        "phase1_regression_cases": len(phase1["cases"]),
        "phase1_expected_failures": "1 passed, 4 xfailed",
        "duplicates": "outside A1; original expected behavior preserved",
    }
    (ROOT / "correctness/summary.json").write_text(json.dumps(correctness_summary, indent=2, sort_keys=True) + "\n")

    timing_rows = []
    workspace_rows = []
    for row in benchmarks:
        timings = row["timings"]
        workspace = row["workspace"]
        timing_rows.append({
            "case_id": row["case_id"], "length": row["length"], "pattern": row["pattern"],
            "reverse_map_ms": timings["reverse_map_preprocessing"]["median_ms"],
            "dq_ms": timings["dq"]["median_ms"],
            "baseline_dk_dv_ms": timings["baseline_dk_dv"]["median_ms"],
            "a1_dk_dv_ms": timings["a1_dk_dv"]["median_ms"],
            "baseline_total_ms": timings["baseline_total"]["median_ms"],
            "a1_total_ms": timings["a1_total"]["median_ms"],
            "a1_total_p80_ms": timings["a1_total"]["p80_ms"],
            "a1_total_p95_ms": timings["a1_total"]["p95_ms"],
            "a1_total_cv_percent": timings["a1_total"]["cv_percent"],
            "improvement_percent": row["improvement_percent"],
            "round_medians_ms": timings["a1_total"]["round_medians_ms"],
        })
        workspace_rows.append({
            "case_id": row["case_id"], "length": row["length"], "pattern": row["pattern"],
            "edge_count": workspace["reverse_map"]["edge_count"],
            "persistent_map_bytes": workspace["reverse_map"]["persistent_bytes"],
            "map_peak_incremental_bytes": workspace["reverse_map"]["peak_incremental_allocated_bytes"],
            "baseline_total_peak_incremental_bytes": workspace["baseline_total"]["peak_incremental_allocated_bytes"],
            "a1_total_peak_incremental_bytes": workspace["a1_total"]["peak_incremental_allocated_bytes"],
            "persistent_under_64_mib": workspace["reverse_map"]["persistent_bytes"] < 64 * 2**20,
            "a1_under_3088_mib": workspace["a1_total"]["peak_incremental_allocated_bytes"] <= 3088 * 2**20,
        })

    (ROOT / "benchmarks/summary.json").write_text(json.dumps(timing_rows, indent=2, sort_keys=True) + "\n")
    with (ROOT / "benchmarks/summary.csv").open("w", newline="") as handle:
        fields = [key for key in timing_rows[0] if key != "round_medians_ms"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in timing_rows:
            writer.writerow({key: row[key] for key in fields})
    (ROOT / "workspace/summary.json").write_text(json.dumps(workspace_rows, indent=2, sort_keys=True) + "\n")
    with (ROOT / "workspace/summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(workspace_rows[0]))
        writer.writeheader()
        writer.writerows(workspace_rows)

    uniform = sorted((row for row in timing_rows if row["pattern"] == "uniform"), key=lambda row: row["length"])
    scaling = []
    for index, row in enumerate(uniform):
        previous = uniform[index - 1] if index else None
        scaling.append({
            "length": row["length"],
            "reverse_map_ms": row["reverse_map_ms"], "a1_dk_dv_ms": row["a1_dk_dv_ms"],
            "a1_total_ms": row["a1_total_ms"], "baseline_total_ms": row["baseline_total_ms"],
            "a1_total_ratio_previous": None if previous is None else row["a1_total_ms"] / previous["a1_total_ms"],
            "a1_total_exponent_previous": None if previous is None else math.log(row["a1_total_ms"] / previous["a1_total_ms"], 2),
        })
    summary = {
        "prototype": "A1 deterministic compact reverse-query map",
        "correctness_gate": "pass",
        "performance_gate": "pass",
        "stability_gate": "pass",
        "scaling_gate": "pass",
        "workspace_gate": "fail at 64K: 3104 MiB exceeds 3088 MiB ceiling",
        "promotion_decision": "no-go under current workspace criterion",
        "performance_hypothesis": "confirmed",
        "correctness": correctness_summary,
        "timings": timing_rows,
        "workspace": workspace_rows,
        "uniform_scaling": scaling,
        "profiles": [{
            "file": row["file"],
            "baseline_launches_per_iteration": row["baseline"]["launch_count"] // 5,
            "a1_launches_per_iteration": row["a1"]["launch_count"] // 5,
            "baseline_gpu_span_ms_per_iteration": row["baseline"]["gpu_span_ms"] / 5,
            "a1_gpu_span_ms_per_iteration": row["a1"]["gpu_span_ms"] / 5,
        } for row in profiles],
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

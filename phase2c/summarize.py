"""Create Phase 2C comparison tables from raw JSON results."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path("results/phase2/comparison")
IMPLEMENTATIONS = ("fla", "fsa", "flex")


def main() -> None:
    correctness = {name: json.loads((ROOT / f"correctness-{name}.json").read_text()) for name in IMPLEMENTATIONS}
    benchmarks = {name: json.loads((ROOT / f"benchmarks-{name}.json").read_text()) for name in IMPLEMENTATIONS}

    correctness_rows = []
    grouped = defaultdict(list)
    for implementation, results in correctness.items():
        for result in results:
            key = (
                implementation, result["case_id"], result["gqa_ratio"], result["qk_dim"],
                result["value_dim"], result["pattern"], result["count_mode"],
            )
            grouped[key].append(result)
    for key, results in grouped.items():
        statuses = Counter(result["status"] for result in results)
        row = {
            "implementation": key[0], "case_id": key[1], "gqa_ratio": key[2],
            "qk_dim": key[3], "value_dim": key[4], "pattern": key[5], "count_mode": key[6],
            "seeds": len(results), "statuses": json.dumps(dict(statuses), sort_keys=True),
        }
        for component in ("output", "dq", "dk", "dv"):
            metrics = [result["metrics"][component] for result in results if component in result.get("metrics", {})]
            row[f"{component}_max_abs"] = max((item["max_abs_error"] for item in metrics), default=None)
            row[f"{component}_max_rrmse"] = max((item["relative_rmse"] for item in metrics), default=None)
        correctness_rows.append(row)
    with (ROOT / "correctness-comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(correctness_rows[0]))
        writer.writeheader(); writer.writerows(correctness_rows)

    latency_rows, memory_rows = [], []
    for implementation, results in benchmarks.items():
        for result in results:
            timing = result.get("timing", {})
            preprocessing = result.get("preprocessing", {})
            latency_rows.append({
                "implementation": implementation, "case_id": result["case_id"], "status": result["status"],
                "reason": result.get("reason"), "length": result["length"], "gqa_ratio": result["gqa_ratio"],
                "qk_dim": result["qk_dim"], "value_dim": result["value_dim"], "pattern": result["pattern"],
                "count_mode": result["count_mode"],
                "end_to_end_ms": timing.get(
                    "end_to_end_including_preprocess_median_ms",
                    timing.get("end_to_end", {}).get("median_ms"),
                ),
                "kernel_only_ms": timing.get("kernel_only", {}).get("median_ms"),
                "preprocessing_ms": preprocessing.get("end_to_end", {}).get("median_ms"),
                "dq_ms": result.get("dq", {}).get("end_to_end", {}).get("median_ms"),
                "dk_dv_ms": result.get("dk_dv", {}).get("end_to_end", {}).get("median_ms"),
            })
            workspace = result.get("workspace", {})
            memory_rows.append({
                "implementation": implementation, "case_id": result["case_id"], "status": result["status"],
                "length": result["length"], "gqa_ratio": result["gqa_ratio"],
                "qk_dim": result["qk_dim"], "value_dim": result["value_dim"],
                "persistent_workspace_mib": workspace.get("persistent_bytes", 0) / 2**20 if workspace else None,
                "peak_incremental_mib": workspace.get("peak_incremental_bytes", 0) / 2**20 if workspace else None,
                "peak_allocated_mib": workspace.get("peak_allocated_bytes", 0) / 2**20 if workspace else None,
                "peak_reserved_mib": workspace.get("peak_reserved_bytes", 0) / 2**20 if workspace else None,
            })
    for filename, rows in (("latency-comparison.csv", latency_rows), ("memory-comparison.csv", memory_rows)):
        with (ROOT / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    summary = {
        "correctness_status": {
            name: dict(Counter(item["status"] for item in results)) for name, results in correctness.items()
        },
        "benchmark_status": {
            name: dict(Counter(item["status"] for item in results)) for name, results in benchmarks.items()
        },
        "correctness_max_relative_rmse": {
            name: max(
                metric["relative_rmse"] for result in results for metric in result.get("metrics", {}).values()
            ) for name, results in correctness.items()
        },
        "rows": {"correctness": len(correctness_rows), "latency": len(latency_rows), "memory": len(memory_rows)},
    }
    (ROOT / "phase2c-summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

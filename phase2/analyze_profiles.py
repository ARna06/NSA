"""Extract warmed launch timelines and gaps from Nsight Systems SQLite exports."""

from __future__ import annotations

import csv
import json
import sqlite3
import statistics
from pathlib import Path


LENGTHS = (8192, 32768, 65536)


def classify(name: str, ordinal: int) -> str:
    if name == "parallel_nsa_bwd_kernel_preprocess":
        return "delta_preprocess"
    if name == "parallel_nsa_bwd_kernel_dq":
        return "dq"
    if name == "parallel_nsa_kernel_mask":
        return "block_mask"
    if name == "parallel_nsa_bwd_kernel_dkv":
        return "dk_dv"
    if name == "vectorized_elementwise_kernel":
        return "block_mask_zero_fill"
    if name == "reduce_kernel":
        return "dq_reduce" if ordinal % 7 == 2 else "dk_reduce"
    return name


def analyze_database(path: Path, length: int) -> dict:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    nvtx = connection.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text='phase2b_backward_total'"
    ).fetchone()
    rows = connection.execute(
        """
        SELECT k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ,
               k.registersPerThread,k.dynamicSharedMemory,k.localMemoryPerThread,
               r.start AS cpuStart,r.end AS cpuEnd,s.value AS name
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN CUPTI_ACTIVITY_KIND_KERNEL k USING(correlationId)
        JOIN StringIds s ON s.id=k.shortName
        WHERE r.start>=? AND r.start<=?
        ORDER BY k.start
        """,
        (nvtx["start"], nvtx["end"]),
    ).fetchall()
    sync = connection.execute(
        """
        SELECT r.start,r.end,s.value AS name
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        WHERE r.start>=? AND s.value LIKE 'cudaDeviceSynchronize%'
        ORDER BY r.start LIMIT 1
        """,
        (nvtx["end"],),
    ).fetchone()
    launches = []
    previous_gpu_end = None
    previous_cpu_end = None
    for ordinal, row in enumerate(rows):
        launch = dict(row)
        launch["ordinal"] = ordinal
        launch["iteration"] = ordinal // 7
        launch["stage"] = classify(row["name"], ordinal)
        launch["duration_ms"] = (row["end"] - row["start"]) / 1e6
        launch["gpu_gap_before_us"] = 0.0 if previous_gpu_end is None else max(0, row["start"] - previous_gpu_end) / 1e3
        launch["cpu_launch_duration_us"] = (row["cpuEnd"] - row["cpuStart"]) / 1e3
        launch["cpu_gap_before_us"] = 0.0 if previous_cpu_end is None else max(0, row["cpuStart"] - previous_cpu_end) / 1e3
        previous_gpu_end = row["end"]
        previous_cpu_end = row["cpuEnd"]
        launches.append(launch)
    if len(launches) != 35:
        raise RuntimeError(f"expected 35 warmed launches for T={length}, found {len(launches)}")

    stages = {}
    for stage in dict.fromkeys(launch["stage"] for launch in launches):
        items = [launch for launch in launches if launch["stage"] == stage]
        stages[stage] = {
            "instances": len(items),
            "median_ms": statistics.median(item["duration_ms"] for item in items),
            "min_ms": min(item["duration_ms"] for item in items),
            "max_ms": max(item["duration_ms"] for item in items),
            "grid": [items[0]["gridX"], items[0]["gridY"], items[0]["gridZ"]],
            "block": [items[0]["blockX"], items[0]["blockY"], items[0]["blockZ"]],
            "registers_per_thread": items[0]["registersPerThread"],
            "dynamic_shared_bytes": items[0]["dynamicSharedMemory"],
            "local_memory_per_thread": items[0]["localMemoryPerThread"],
        }
    return {
        "length": length,
        "nvtx_cpu_submission_ms": (nvtx["end"] - nvtx["start"]) / 1e6,
        "post_nvtx_synchronize_ms": (sync["end"] - sync["start"]) / 1e6,
        "gpu_span_ms": (launches[-1]["end"] - launches[0]["start"]) / 1e6,
        "total_gpu_gap_us": sum(launch["gpu_gap_before_us"] for launch in launches),
        "max_gpu_gap_us": max(launch["gpu_gap_before_us"] for launch in launches),
        "total_cpu_launch_time_us": sum(launch["cpu_launch_duration_us"] for launch in launches),
        "total_cpu_gap_us": sum(launch["cpu_gap_before_us"] for launch in launches),
        "stages": stages,
        "launches": launches,
    }


def main() -> None:
    root = Path("results/phase2/profiles")
    results = [
        analyze_database(root / f"nsys-{length // 1024}k-backward.sqlite", length)
        for length in LENGTHS
    ]
    (root / "nsys-warmed-timeline.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    with (root / "nsys-warmed-launches.csv").open("w", newline="") as handle:
        fields = [
            "length", "iteration", "ordinal", "stage", "name", "duration_ms",
            "gpu_gap_before_us", "cpu_launch_duration_us", "cpu_gap_before_us",
            "gridX", "gridY", "gridZ", "blockX", "registersPerThread",
            "dynamicSharedMemory", "localMemoryPerThread",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for launch in result["launches"]:
                writer.writerow({field: launch.get(field, result["length"] if field == "length" else None) for field in fields})
    print(json.dumps([{
        "length": result["length"], "launches": len(result["launches"]),
        "gpu_span_ms": result["gpu_span_ms"], "total_gpu_gap_us": result["total_gpu_gap_us"],
    } for result in results]))


if __name__ == "__main__":
    main()

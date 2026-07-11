"""Extract launch counts and timelines from Phase 3 Nsys SQLite exports."""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
from pathlib import Path


def analyze_range(connection: sqlite3.Connection, label: str) -> dict:
    connection.row_factory = sqlite3.Row
    nvtx = connection.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start LIMIT 1", (label,)
    ).fetchone()
    if nvtx is None:
        raise RuntimeError(f"missing NVTX range {label}")
    rows = connection.execute(
        """
        SELECT k.start,k.end,k.gridX,k.gridY,k.gridZ,k.blockX,
               k.registersPerThread,k.dynamicSharedMemory,s.value AS name
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN CUPTI_ACTIVITY_KIND_KERNEL k USING(correlationId)
        JOIN StringIds s ON s.id=k.shortName
        WHERE r.start>=? AND r.start<=?
        ORDER BY k.start
        """,
        (nvtx["start"], nvtx["end"]),
    ).fetchall()
    grouped = {}
    for row in rows:
        duration = (row["end"] - row["start"]) / 1e6
        item = grouped.setdefault(row["name"], {"durations_ms": [], "grid": [row["gridX"], row["gridY"], row["gridZ"]], "block_x": row["blockX"], "registers_per_thread": row["registersPerThread"], "dynamic_shared_bytes": row["dynamicSharedMemory"]})
        item["durations_ms"].append(duration)
    kernels = {}
    for name, item in grouped.items():
        durations = item.pop("durations_ms")
        kernels[name] = item | {
            "instances": len(durations), "median_ms": statistics.median(durations),
            "min_ms": min(durations), "max_ms": max(durations),
        }
    gaps = [max(0, rows[i]["start"] - rows[i - 1]["end"]) / 1e3 for i in range(1, len(rows))]
    return {
        "label": label, "launch_count": len(rows),
        "gpu_span_ms": (rows[-1]["end"] - rows[0]["start"]) / 1e6,
        "total_gpu_gap_us": sum(gaps), "max_gpu_gap_us": max(gaps, default=0),
        "kernels": kernels,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-dir", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for path in sorted(args.profile_dir.glob("*.sqlite")):
        connection = sqlite3.connect(path)
        results.append({
            "file": path.name,
            "baseline": analyze_range(connection, "phase3_baseline_warmed"),
            "a1": analyze_range(connection, "phase3_a1_warmed"),
        })
    output = args.profile_dir / "launch-summary.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps([{"file": row["file"], "baseline_launches": row["baseline"]["launch_count"], "a1_launches": row["a1"]["launch_count"]} for row in results]))


if __name__ == "__main__":
    main()

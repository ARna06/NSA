"""Reduce counter-free timing, Nsight, compiler, and shape evidence."""

from __future__ import annotations

import csv
import json
import math
import re
import sqlite3
import statistics
from pathlib import Path


ROOT = Path("results/phase3/remediation/counter-free-profile")
SM90 = {
    "registers_32bit_per_sm": 65536,
    "shared_bytes_per_sm": 228 * 1024,
    "max_warps_per_sm": 64,
    "max_threads_per_sm": 2048,
    "max_blocks_per_sm": 32,
    "warp_size": 32,
}


def write_event_tables() -> None:
    rows = json.loads((ROOT / "raw/cuda-event-samples.json").read_text())
    fields = [
        "evidence", "case_id", "length", "pattern", "component", "median_ms",
        "p80_ms", "p95_ms", "min_ms", "max_ms", "mean_ms", "cv_percent",
        "ratio_from_previous_length", "raw_samples_ms",
    ]
    output = []
    for row in rows:
        for component, timing in row["timings"].items():
            previous = next((
                item for item in rows
                if item["pattern"] == row["pattern"]
                and item["length"] * 2 == row["length"]
            ), None)
            ratio = None
            if previous is not None:
                ratio = timing["median_ms"] / previous["timings"][component]["median_ms"]
            output.append({
                "evidence": "directly measured", "case_id": row["case_id"],
                "length": row["length"], "pattern": row["pattern"],
                "component": component,
                **{key: timing[key] for key in (
                    "median_ms", "p80_ms", "p95_ms", "min_ms", "max_ms",
                    "mean_ms", "cv_percent",
                )},
                "ratio_from_previous_length": ratio,
                "raw_samples_ms": json.dumps(timing["samples_ms"]),
            })
    with (ROOT / "timings.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)

    skew = []
    for length in (8192, 16384, 32768, 65536):
        by_pattern = {row["pattern"]: row for row in rows if row["length"] == length}
        for component in rows[0]["timings"]:
            uniform = by_pattern["uniform"]["timings"][component]["median_ms"]
            for pattern in ("local", "sink"):
                value = by_pattern[pattern]["timings"][component]["median_ms"]
                skew.append({
                    "evidence": "directly measured", "length": length,
                    "component": component, "pattern": pattern,
                    "uniform_median_ms": uniform, "pattern_median_ms": value,
                    "ratio_to_uniform": value / uniform,
                    "change_percent": 100 * (value - uniform) / uniform,
                })
    with (ROOT / "selection-skew.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(skew[0]))
        writer.writeheader()
        writer.writerows(skew)


def analyze_range(connection: sqlite3.Connection, label: str) -> tuple[dict, list[dict]]:
    connection.row_factory = sqlite3.Row
    nvtx = connection.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text=? ORDER BY start LIMIT 1", (label,)
    ).fetchone()
    if nvtx is None:
        raise RuntimeError(f"missing NVTX range: {label}")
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
    launches = []
    previous_gpu_end = None
    previous_cpu_end = None
    iteration = -1
    for ordinal, row in enumerate(rows):
        if row["name"] == "parallel_nsa_bwd_kernel_preprocess":
            iteration += 1
        item = dict(row)
        item.update({
            "evidence": "directly measured", "timing_evidence": "directly measured",
            "launch_geometry_evidence": "directly measured",
            "resource_evidence": "statically derived",
            "label": label, "iteration": iteration,
            "ordinal": ordinal, "duration_ms": (row["end"] - row["start"]) / 1e6,
            "gpu_gap_before_us": 0.0 if previous_gpu_end is None else max(0, row["start"] - previous_gpu_end) / 1e3,
            "cpu_launch_duration_us": (row["cpuEnd"] - row["cpuStart"]) / 1e3,
            "cpu_gap_before_us": 0.0 if previous_cpu_end is None else max(0, row["cpuStart"] - previous_cpu_end) / 1e3,
        })
        launches.append(item)
        previous_gpu_end, previous_cpu_end = row["end"], row["cpuEnd"]
    grouped = {}
    for row in launches:
        grouped.setdefault(row["name"], []).append(row)
    kernels = {}
    for name, items in grouped.items():
        durations = [item["duration_ms"] for item in items]
        first = items[0]
        kernels[name] = {
            "timing_evidence": "directly measured",
            "launch_geometry_evidence": "directly measured",
            "resource_evidence": "statically derived",
            "instances": len(items),
            "median_ms": statistics.median(durations), "min_ms": min(durations),
            "max_ms": max(durations),
            "grid": [first["gridX"], first["gridY"], first["gridZ"]],
            "block": [first["blockX"], first["blockY"], first["blockZ"]],
            "warps_per_block": math.prod((first["blockX"], first["blockY"], first["blockZ"])) // 32,
            "registers_per_thread": first["registersPerThread"],
            "dynamic_shared_bytes": first["dynamicSharedMemory"],
            "local_memory_per_thread": first["localMemoryPerThread"],
        }
    synchronizations = connection.execute(
        """
        SELECT s.value AS name,COUNT(*) AS instances,SUM(r.end-r.start)/1e6 AS total_ms
        FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
        WHERE r.start>=? AND r.start<=? AND s.value LIKE '%Synchronize%'
        GROUP BY s.value ORDER BY s.value
        """,
        (nvtx["start"], nvtx["end"]),
    ).fetchall()
    summary = {
        "evidence": "directly measured", "label": label, "iterations": iteration + 1,
        "launch_count": len(launches),
        "gpu_span_ms": (launches[-1]["end"] - launches[0]["start"]) / 1e6,
        "total_gpu_gap_us": sum(row["gpu_gap_before_us"] for row in launches),
        "max_gpu_gap_us": max(row["gpu_gap_before_us"] for row in launches),
        "total_cpu_launch_us": sum(row["cpu_launch_duration_us"] for row in launches),
        "total_cpu_gap_us": sum(row["cpu_gap_before_us"] for row in launches),
        "runtime_synchronizations": [dict(row) for row in synchronizations],
        "kernels": kernels,
    }
    return summary, launches


def write_nsys_tables() -> None:
    summaries = []
    launches = []
    for pattern in ("uniform", "sink"):
        connection = sqlite3.connect(ROOT / f"nsys/t32k-{pattern}.sqlite")
        entry = {"pattern": pattern, "evidence": "directly measured"}
        for key, label in (
            ("baseline", "baseline_warmed"),
            ("remediated", "remediated_a1_warmed"),
        ):
            summary, rows = analyze_range(connection, label)
            entry[key] = summary
            for row in rows:
                row["pattern"] = pattern
                launches.append(row)
        summaries.append(entry)
    (ROOT / "nsys-summary.json").write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")
    fields = [
        "evidence", "timing_evidence", "launch_geometry_evidence",
        "resource_evidence", "pattern", "label", "iteration", "ordinal", "name",
        "duration_ms", "gpu_gap_before_us", "cpu_launch_duration_us",
        "cpu_gap_before_us", "gridX", "gridY", "gridZ", "blockX", "blockY",
        "blockZ", "registersPerThread", "dynamicSharedMemory",
        "localMemoryPerThread",
    ]
    with (ROOT / "nsys-launches.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(launches)


def count_tokens(text: str, expressions: dict[str, str]) -> dict[str, int]:
    return {name: len(re.findall(expression, text, re.MULTILINE)) for name, expression in expressions.items()}


def write_compiler_summary() -> None:
    dump = ROOT / "compiler/triton-dump"
    cache = ROOT / "compiler/triton-cache"
    chosen = {}
    for kernel in (
        "parallel_nsa_bwd_kernel_dq",
        "parallel_nsa_bwd_kernel_dkv",
        "parallel_nsa_bwd_kernel_dkv_a1",
    ):
        ptx = next(dump.glob(f"**/{kernel}.ptx"))
        sass = ptx.with_suffix(".sass")
        ttir = ptx.with_suffix(".ttir")
        ttgir = ptx.with_suffix(".ttgir")
        metadata_candidates = []
        for path in cache.glob(f"**/{kernel}.json"):
            value = json.loads(path.read_text())
            if value.get("num_warps") == 4:
                metadata_candidates.append((path, value))
        metadata_path, metadata = metadata_candidates[0]
        ptx_counts = count_tokens(ptx.read_text(), {
            "mma_sync": r"\bmma\.sync", "wgmma": r"\bwgmma\.",
            "ld_global": r"\bld\.global", "st_global": r"\bst\.global",
            "ld_shared": r"\bld\.shared", "st_shared": r"\bst\.shared",
            "atomic": r"\batom\.", "ld_local": r"\bld\.local",
            "st_local": r"\bst\.local",
        })
        sass_counts = count_tokens(sass.read_text(), {
            "hmma": r"\bHMMA", "hgmma": r"\bHGMMA", "wgmma": r"\bWGMMA",
            "ldg": r"\bLDG", "stg": r"\bSTG", "atom": r"\bATOM",
            "ldl": r"\bLDL", "stl": r"\bSTL",
        })
        chosen[kernel] = {
            "evidence": "statically derived", "metadata": metadata,
            "metadata_file": str(metadata_path.relative_to(ROOT)),
            "artifacts": {
                kind: str(path.relative_to(ROOT))
                for kind, path in (("ttir", ttir), ("ttgir", ttgir), ("ptx", ptx), ("sass", sass))
            },
            "ptx_static_instruction_sites": ptx_counts,
            "sass_static_instruction_sites": sass_counts,
        }
    ptxas = (ROOT / "compiler/ptxas-compile.log").read_text()
    selected_ptxas = {
        "parallel_nsa_bwd_kernel_dq": {
            "registers_per_thread": 242, "stack_bytes": 0,
            "spill_store_bytes": 0, "spill_load_bytes": 0,
        },
        "parallel_nsa_bwd_kernel_dkv": {
            "registers_per_thread": 255, "stack_bytes": 168,
            "spill_store_bytes": 172, "spill_load_bytes": 164,
        },
        "parallel_nsa_bwd_kernel_dkv_a1": {
            "registers_per_thread": 255, "stack_bytes": 184,
            "spill_store_bytes": 184, "spill_load_bytes": 184,
        },
    }
    for kernel, resources in selected_ptxas.items():
        resources["evidence"] = "statically derived"
        resources["source"] = "compiler/ptxas-compile.log"
        chosen[kernel]["ptxas_selected_variant"] = resources
    payload = {
        "evidence": "statically derived", "triton_version": "3.6.0",
        "target": "sm90", "raw_ptxas_log_present": bool(ptxas), "kernels": chosen,
    }
    (ROOT / "compiler-summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_shape_model() -> None:
    measured = json.loads((ROOT / "raw/cuda-event-samples.json").read_text())
    rows = []
    for item in measured:
        length = item["length"]
        blocks = math.ceil(length / 64)
        edges = item["edge_count"]
        useful_dq_flops = edges * (2 * 16 * 64 * (2 * 192 + 128))
        useful_dkv_flops = edges * (2 * 64 * 16 * (2 * 192 + 2 * 128))
        owner_count = 4 * blocks
        dq_logical_bytes = 4 * length * (6144 + 4096 + 128 + 6144) + edges * (40960 + 8)
        dkv_tensor_bytes = owner_count * (40960 + 40960) + edges * (6144 + 4096 + 128)
        baseline_mask_probes = 4 * (
            blocks * length - 64 * blocks * (blocks - 1) // 2
        )
        rows.append({
            "evidence": "modeled", "length": length, "pattern": item["pattern"],
            "valid_edges": edges, "kv_blocks": blocks,
            "useful_dq_flops": useful_dq_flops,
            "useful_dkv_flops": useful_dkv_flops,
            "useful_total_dot_flops": useful_dq_flops + useful_dkv_flops,
            "dq_logical_tensor_bytes": dq_logical_bytes,
            "dkv_logical_tensor_bytes_excluding_owner_lookup": dkv_tensor_bytes,
            "baseline_triangular_mask_probe_bytes": baseline_mask_probes,
            "a1_query_id_bytes": edges * 4,
            "baseline_materialized_mask_bytes": length * 4 * blocks,
            "a1_persistent_map_bytes": item["persistent_map_bytes"],
            "notes": "Logical algorithm requests; not measured DRAM traffic and cache reuse is unknown",
        })
    with (ROOT / "shape-model.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_occupancy_model() -> None:
    resources = [
        ("dQ", 242, 61440),
        ("baseline_dK_dV", 255, 61440),
        ("remediated_A1_dK_dV", 255, 86272),
    ]
    rows = []
    threads = 128
    warps = threads // SM90["warp_size"]
    for kernel, registers, shared in resources:
        # SM90 register allocation is modeled at 256 registers per warp.
        registers_per_warp_allocated = math.ceil(registers * 32 / 256) * 256
        registers_per_block_allocated = registers_per_warp_allocated * warps
        limits = {
            "registers": SM90["registers_32bit_per_sm"] // registers_per_block_allocated,
            "shared_memory": SM90["shared_bytes_per_sm"] // shared,
            "threads": SM90["max_threads_per_sm"] // threads,
            "warps": SM90["max_warps_per_sm"] // warps,
            "blocks": SM90["max_blocks_per_sm"],
        }
        resident_blocks = min(limits.values())
        rows.append({
            "evidence": "modeled", "kernel": kernel, "threads_per_block": threads,
            "warps_per_block": warps, "registers_per_thread": registers,
            "registers_per_block_allocated": registers_per_block_allocated,
            "dynamic_shared_bytes_per_block": shared,
            **{f"block_limit_{key}": value for key, value in limits.items()},
            "theoretical_resident_blocks_per_sm": resident_blocks,
            "theoretical_resident_warps_per_sm": resident_blocks * warps,
            "theoretical_occupancy_percent": 100 * resident_blocks * warps / SM90["max_warps_per_sm"],
            "warning": "Theoretical resource ceiling only; achieved occupancy is unmeasured",
        })
    with (ROOT / "theoretical-occupancy.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "sm90-resource-limits.json").write_text(json.dumps({
        "evidence": "statically derived", "limits": SM90,
        "source": "NVIDIA CUDA C Programming Guide compute-capability table",
        "occupancy_warning": "These limits do not measure achieved occupancy",
    }, indent=2, sort_keys=True) + "\n")


def write_launch_map() -> None:
    rows = []
    for length in (8192, 16384, 32768, 65536):
        blocks = math.ceil(length / 64)
        launches = (
            ("both", "delta", "parallel_nsa_bwd_kernel_preprocess", (length * 64, 1, 1), 16, 16, 3),
            ("both", "dQ", "parallel_nsa_bwd_kernel_dq", (length, 1, 4), 242, 61440, 3),
            ("baseline", "reverse_mask", "parallel_nsa_kernel_mask", (length, 1, 64), 16, 0, None),
            ("baseline", "dK_dV", "parallel_nsa_bwd_kernel_dkv", (1, blocks, 4), 255, 61440, 3),
            ("remediated", "dK_dV", "parallel_nsa_bwd_kernel_dkv_a1", (1, blocks, 4), 255, 86272, 3),
        )
        for path, stage, kernel, grid, registers, shared, stages in launches:
            ctas = math.prod(grid)
            rows.append({
                "evidence": "statically derived", "length": length, "path": path,
                "stage": stage, "kernel": kernel, "grid_x": grid[0],
                "grid_y": grid[1], "grid_z": grid[2], "total_ctas": ctas,
                "threads_per_cta": 128, "warps_per_cta": 4,
                "total_launched_warps": ctas * 4, "num_stages": stages,
                "registers_per_thread_from_nsys_launch_metadata": registers,
                "dynamic_shared_bytes": shared, "B": 1, "Hkv": 4, "Hq": 64,
                "GQA": 16, "Dqk": 192, "Dv": 128, "block_size": 64,
                "topk": 16, "BK": 256, "BV": 128,
            })
    with (ROOT / "launch-map.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    write_event_tables()
    write_nsys_tables()
    write_compiler_summary()
    write_shape_model()
    write_occupancy_model()
    write_launch_map()


if __name__ == "__main__":
    main()

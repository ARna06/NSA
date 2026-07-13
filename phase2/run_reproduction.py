"""Run isolated paper-target reproductions with an idle-state gate per case."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


LENGTHS = (8192, 16384, 32768, 65536)
STAGES = ("forward", "preprocessing", "dq", "dk_dv", "backward_total")


def command_output(command: list[str]) -> str:
    return subprocess.run(command, check=True, text=True, capture_output=True).stdout


def capture_idle_state(output: Path, label: str) -> None:
    for attempt in range(30):
        processes = command_output([
            "nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"
        ]).strip()
        summary = command_output([
            "nvidia-smi", "-i", "0",
            "--query-gpu=timestamp,index,name,pstate,temperature.gpu,power.draw,clocks.gr,clocks.mem,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ]).strip()
        utilization = int(summary.split(",")[-2].strip())
        if not processes and utilization == 0:
            break
        time.sleep(1)
    else:
        raise RuntimeError(f"GPU 0 was not idle before {label}: processes={processes!r}, summary={summary!r}")
    details = command_output(["nvidia-smi", "-i", "0", "-q", "-d", "PERFORMANCE,CLOCK,POWER,TEMPERATURE"])
    output.write_text(
        f"label={label}\ncompute_processes={processes or '<none>'}\nsummary={summary}\n\n{details}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase2/profiling-setup"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output_dir = (root / args.output_dir).resolve() if not args.output_dir.is_absolute() else args.output_dir
    reproduction_dir = output_dir / "reproduction"
    state_dir = output_dir / "gpu-state"
    reproduction_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    conda = shutil.which("conda")
    if conda is None:
        raise RuntimeError("conda executable not found")
    commands = []
    results = []
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "0"

    for length in LENGTHS:
        capture_idle_state(state_dir / f"pre-t{length // 1024}k.txt", f"paper_target_{length // 1024}k")
        result_path = reproduction_dir / f"t{length // 1024}k.json"
        command = [
            conda, "run", "-n", "research", "python", "-m", "phase2.measure_reproduction_case",
            "--length", str(length), "--output", str(result_path),
        ]
        commands.append("CUDA_VISIBLE_DEVICES=0 " + " ".join(command))
        completed = subprocess.run(command, cwd=root, env=environment, text=True, capture_output=True)
        (reproduction_dir / f"t{length // 1024}k-raw.txt").write_text(
            "$ " + commands[-1] + "\n" + completed.stdout + completed.stderr
        )
        if completed.returncode:
            raise RuntimeError(f"measurement failed for T={length}: {completed.stderr}")
        results.append(json.loads(result_path.read_text()))
        capture_idle_state(state_dir / f"post-t{length // 1024}k.txt", f"post_paper_target_{length // 1024}k")

    baseline = json.loads((root / "results/phase1/benchmark-paper.json").read_text())
    baseline_by_length = {case["length"]: case for case in baseline}
    comparisons = []
    for result in results:
        stage_comparison = {}
        for stage in STAGES:
            before = baseline_by_length[result["length"]]["timings"][stage]["median_ms"]
            after = result["timings"][stage]["median_ms"]
            stage_comparison[stage] = {
                "phase1_median_ms": before,
                "phase2a_median_ms": after,
                "delta_percent": 100 * (after - before) / before,
                "within_10_percent": abs(after - before) / before <= 0.10,
            }
        comparisons.append({
            "name": result["name"],
            "length": result["length"],
            "stages": stage_comparison,
            "all_stages_within_10_percent": all(item["within_10_percent"] for item in stage_comparison.values()),
        })

    payload = {"results": results, "comparisons": comparisons}
    (output_dir / "reproduced-timings.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (output_dir / "commands.log").write_text("\n".join(commands) + "\n")
    with (output_dir / "reproduced-timings.csv").open("w", newline="") as handle:
        fields = ["name", "length", "stage", "median_ms", "p80_ms", "p95_ms", "min_ms", "max_ms", "cv_percent", "phase1_median_ms", "delta_percent"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        comparison_by_length = {item["length"]: item for item in comparisons}
        for result in results:
            for stage in STAGES:
                timing = result["timings"][stage]
                comparison = comparison_by_length[result["length"]]["stages"][stage]
                writer.writerow({
                    "name": result["name"], "length": result["length"], "stage": stage,
                    "median_ms": timing["median_ms"], "p80_ms": timing["p80_ms"],
                    "p95_ms": timing["p95_ms"], "min_ms": timing["min_ms"],
                    "max_ms": timing["max_ms"], "cv_percent": timing["coefficient_of_variation_percent"],
                    "phase1_median_ms": comparison["phase1_median_ms"], "delta_percent": comparison["delta_percent"],
                })
    print(json.dumps({"cases": len(results), "all_within_10_percent": all(item["all_stages_within_10_percent"] for item in comparisons)}))


if __name__ == "__main__":
    main()

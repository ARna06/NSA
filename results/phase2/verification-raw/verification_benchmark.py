"""Independent Phase 2 timing rerun using the unchanged Phase 1 harness."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
from dataclasses import replace
from pathlib import Path

import torch

from phase1.benchmark_selected_backward import BenchmarkCase, benchmark_case, make_benchmark_selection


OUTPUT = Path("results/phase2/verification-raw/benchmark-rerun.json")


def gpu_state() -> dict[str, str]:
    query = subprocess.run(
        [
            "nvidia-smi", "-i", "0",
            "--query-gpu=temperature.gpu,pstate,power.draw,clocks.current.graphics,clocks.current.memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    processes = subprocess.run(
        [
            "nvidia-smi", "-i", "0",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {"gpu": query, "compute_processes": processes}


def aggregate(rounds: list[dict]) -> dict:
    stages = ("forward", "preprocessing", "dq", "dk_dv", "backward_total")
    output = {}
    for stage in stages:
        values = [round_["timings"][stage]["median_ms"] for round_ in rounds]
        mean = statistics.fmean(values)
        output[stage] = {
            "round_medians_ms": values,
            "median_of_round_medians_ms": statistics.median(values),
            "mean_of_round_medians_ms": mean,
            "coefficient_of_variation_percent": (
                100 * statistics.stdev(values) / mean if len(values) > 1 and mean else 0.0
            ),
        }
    return output


def main() -> None:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_name(0) == "NVIDIA H100 NVL"

    base = BenchmarkCase(
        name="verification",
        length=8192,
        query_heads=64,
        kv_heads=4,
        qk_dim=192,
        value_dim=128,
        block_size=64,
        topk=16,
        warmup=3,
        repeats=7,
    )
    cases = [
        replace(base, name=f"t{length // 1024}k_{pattern}", length=length, pattern=pattern)
        for length in (8192, 32768)
        for pattern in ("uniform", "sink")
    ]

    # Compile every shape and stage before any recorded round.
    compile_warmups = []
    for case in cases:
        warm = benchmark_case(replace(case, warmup=1, repeats=1))
        compile_warmups.append({"case": case.name, "status": warm["status"]})
        torch.cuda.synchronize(0)

    results = []
    for case in cases:
        indices, counts = make_benchmark_selection(case, torch.device("cuda:0"))
        slot = torch.arange(case.topk, device="cuda")[None, None, None, :]
        active = slot < counts[..., None]
        pair = indices[..., :, None] == indices[..., None, :]
        active_pair = active[..., :, None] & active[..., None, :]
        diagonal = torch.eye(case.topk, dtype=torch.bool, device="cuda")
        unique = not bool((pair & active_pair & ~diagonal).any().item())
        causal = bool(((indices <= (torch.arange(case.length, device="cuda")[None, :, None, None] // case.block_size)) | ~active).all().item())
        del indices, counts
        torch.cuda.empty_cache()

        rounds = []
        states = []
        for round_index in range(3):
            states.append({"round": round_index, **gpu_state()})
            result = benchmark_case(case)
            torch.cuda.synchronize(0)
            rounds.append(result)
        results.append(
            {
                "case": case.name,
                "length": case.length,
                "pattern": case.pattern,
                "selection": {"unique_active_ids": unique, "causal": causal},
                "gpu_state_before_rounds": states,
                "rounds": rounds,
                "aggregate": aggregate(rounds),
            }
        )

    payload = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": torch.cuda.get_device_name(0),
        "warmup_policy": "one unrecorded full benchmark per shape/pattern, then 3 warmups before each 7-sample stage distribution",
        "synchronization_policy": "torch.cuda.synchronize after warmup; CUDA event end.synchronize for every sample; explicit synchronize after every round",
        "preprocessing_accounting": "reported separately; backward_total also includes FLA delta and reverse-mask preprocessing",
        "compile_warmups": compile_warmups,
        "results": results,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"cases": [item["case"] for item in results], "status": "complete"}))


if __name__ == "__main__":
    main()

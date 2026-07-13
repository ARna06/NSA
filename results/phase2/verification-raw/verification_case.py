"""Run one isolated verification benchmark case in a fresh CUDA process."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from phase1.benchmark_selected_backward import BenchmarkCase, benchmark_case


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--pattern", choices=("uniform", "sink"), required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"
    assert torch.cuda.device_count() == 1
    case = BenchmarkCase(
        name=f"t{args.length // 1024}k_{args.pattern}_round{args.round}",
        length=args.length,
        query_heads=64,
        kv_heads=4,
        qk_dim=192,
        value_dim=128,
        block_size=64,
        topk=16,
        pattern=args.pattern,
        warmup=3,
        repeats=7,
    )
    compile_warmup = None
    if args.pattern == "sink":
        uniform = BenchmarkCase(
            name=f"t{args.length // 1024}k_uniform_compile_warmup",
            length=args.length,
            query_heads=64,
            kv_heads=4,
            qk_dim=192,
            value_dim=128,
            block_size=64,
            topk=16,
            pattern="uniform",
            warmup=1,
            repeats=1,
        )
        compile_warmup = benchmark_case(uniform)["status"]
        torch.cuda.synchronize(0)
    result = benchmark_case(case)
    result.update(
        {
            "round": args.round,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "device": torch.cuda.get_device_name(0),
            "warmup_excluded": True,
            "synchronization": "warmups synchronized; each CUDA event end synchronized",
            "preprocessing_accounting": "separate stage; also included in backward_total",
            "compile_warmup": compile_warmup,
        }
    )
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"case": case.name, "status": result["status"]}))


if __name__ == "__main__":
    main()

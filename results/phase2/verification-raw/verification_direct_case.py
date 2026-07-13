"""Isolated warmed timing with index data swapped only after compilation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from native_sparse_attention.ops.parallel import (
    parallel_nsa_block_mask,
    parallel_nsa_bwd,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)
from phase1.benchmark_selected_backward import BenchmarkCase, latency_distribution, make_benchmark_selection
from phase1.selected_attention_stages import launch_dkv, launch_dq


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--pattern", choices=("uniform", "sink"), required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0"

    case = BenchmarkCase(
        name=f"t{args.length // 1024}k_{args.pattern}_round{args.round}",
        length=args.length, query_heads=64, kv_heads=4, qk_dim=192,
        value_dim=128, block_size=64, topk=16, pattern=args.pattern,
        warmup=3, repeats=7,
    )
    device = torch.device("cuda:0")
    torch.manual_seed(9000 + case.length)
    q = torch.randn((1, case.length, 64, 192), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, case.length, 4, 192), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, case.length, 4, 128), device=device, dtype=torch.bfloat16)
    do = torch.randn((1, case.length, 64, 128), device=device, dtype=torch.bfloat16)
    uniform = BenchmarkCase(**{**case.__dict__, "name": "compile_uniform", "pattern": "uniform"})
    indices, counts = make_benchmark_selection(uniform, device)
    scale = 192**-0.5

    # Compile/autotune every launch using valid uniform IDs before selecting target data.
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    delta = parallel_nsa_bwd_preprocess(o, do)
    mask = parallel_nsa_block_mask(indices, counts, None, 64)
    launch_dq(q, k, v, lse, delta, do, indices, counts, 64, scale)
    launch_dkv(q, k, v, lse, delta, do, mask, 64, scale)
    parallel_nsa_bwd(q, k, v, o, lse, do, indices, counts, 64, scale)
    torch.cuda.synchronize(device)

    target_indices, target_counts = make_benchmark_selection(case, device)
    indices.copy_(target_indices)
    counts.copy_(target_counts)
    del target_indices, target_counts
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    delta = parallel_nsa_bwd_preprocess(o, do)
    mask = parallel_nsa_block_mask(indices, counts, None, 64)
    torch.cuda.synchronize(device)

    timings = {
        "forward": latency_distribution(lambda: parallel_nsa_fwd(q, k, v, indices, counts, 64, scale), 3, 7),
        "preprocessing": latency_distribution(lambda: (parallel_nsa_bwd_preprocess(o, do), parallel_nsa_block_mask(indices, counts, None, 64)), 3, 7),
        "dq": latency_distribution(lambda: launch_dq(q, k, v, lse, delta, do, indices, counts, 64, scale), 3, 7),
        "dk_dv": latency_distribution(lambda: launch_dkv(q, k, v, lse, delta, do, mask, 64, scale), 3, 7),
        "backward_total": latency_distribution(lambda: parallel_nsa_bwd(q, k, v, o, lse, do, indices, counts, 64, scale), 3, 7),
    }
    payload = {
        **case.__dict__, "round": args.round, "status": "supported", "timings": timings,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"], "device": torch.cuda.get_device_name(0),
        "warmup_excluded": True,
        "compile_policy": "all launches compiled/autotuned with identical-shape uniform unique IDs before target indices were copied into existing buffers",
        "synchronization": "compile and stage warmups synchronized; each CUDA event end synchronized",
        "preprocessing_accounting": "separate stage; also included in backward_total",
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"case": case.name, "status": "supported"}))


if __name__ == "__main__":
    main()

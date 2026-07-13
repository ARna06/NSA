"""Generate tensor-footprint and work-scaling launch maps for the paper target."""

from __future__ import annotations

import csv
import json
from pathlib import Path


LENGTHS = (8192, 16384, 32768, 65536)


def tensor(shape: list[int], element_bytes: int) -> dict:
    elements = 1
    for dimension in shape:
        elements *= dimension
    return {"shape": shape, "element_bytes": element_bytes, "bytes": elements * element_bytes}


def launch_map(length: int) -> dict:
    blocks = length // 64
    common = {"B": 1, "H": 4, "HQ": 64, "G": 16, "K": 192, "V": 128, "BS": 64, "BK": 256, "BV": 128}
    tensors = {
        "q": tensor([1, length, 64, 192], 2),
        "k": tensor([1, length, 4, 192], 2),
        "v": tensor([1, length, 4, 128], 2),
        "o": tensor([1, length, 64, 128], 2),
        "do": tensor([1, length, 64, 128], 2),
        "lse": tensor([1, length, 64], 4),
        "delta": tensor([1, length, 64], 4),
        "block_indices": tensor([1, length, 4, 16], 8),
        "block_counts": tensor([1, length, 4], 8),
        "block_mask": tensor([1, length, 4, blocks], 1),
        "dq_temp": tensor([1, 1, length, 64, 192], 2),
        "dq": tensor([1, length, 64, 192], 2),
        "dk_temp": tensor([1, 1, length, 4, 192], 2),
        "dk": tensor([1, length, 4, 192], 2),
        "dv": tensor([1, length, 4, 128], 2),
    }
    launches = [
        {
            "order": 1, "stage": "delta_preprocess", "kernel": "parallel_nsa_bwd_kernel_preprocess",
            "grid": [length * 64, 1, 1], "warps": 4, "stages": 3,
            "registers_per_thread": 16, "dynamic_shared_bytes": 16,
            "inputs": ["o", "do"], "outputs": ["delta"], "constants": {"B": 128, "V": 128},
        },
        {
            "order": 2, "stage": "dq", "kernel": "parallel_nsa_bwd_kernel_dq",
            "grid": [length, 1, 4], "warps": 4, "stages": 3,
            "registers_per_thread": 242, "dynamic_shared_bytes": 61440,
            "runtime_parameters": {"T": length}, "ptxas_spill_load_bytes": 0, "ptxas_spill_store_bytes": 0,
            "inputs": ["q", "k", "v", "lse", "delta", "do", "block_indices", "block_counts"],
            "outputs": ["dq_temp"], "constants": common | {"S": 16, "USE_OFFSETS": False, "USE_BLOCK_COUNTS": True},
        },
        {
            "order": 3, "stage": "dq_reduce", "kernel": "at::native::reduce_kernel",
            "grid": [length * 24, 1, 1], "warps": 4, "stages": None,
            "registers_per_thread": 54, "dynamic_shared_bytes": 0,
            "inputs": ["dq_temp"], "outputs": ["dq"], "constants": {"reduction_extent": 1},
        },
        {
            "order": 4, "stage": "block_mask_zero_fill", "kernel": "at::native::vectorized_elementwise_kernel",
            "grid": [tensors["block_mask"]["bytes"] // 2048, 1, 1], "warps": 4, "stages": None,
            "registers_per_thread": 16, "dynamic_shared_bytes": 0,
            "inputs": [], "outputs": ["block_mask"], "constants": {"fill": False},
        },
        {
            "order": 5, "stage": "block_mask", "kernel": "parallel_nsa_kernel_mask",
            "grid": [length, 1, 64], "warps": 4, "stages": 3,
            "registers_per_thread": 16, "dynamic_shared_bytes": 0,
            "inputs": ["block_indices", "block_counts"], "outputs": ["block_mask"],
            "constants": {"T": length, "H": 4, "S": 16, "BS": 64, "NS": blocks, "USE_BLOCK_COUNTS": True},
        },
        {
            "order": 6, "stage": "dk_dv", "kernel": "parallel_nsa_bwd_kernel_dkv",
            "grid": [1, blocks, 4], "warps": 4, "stages": 3,
            "registers_per_thread": 255, "dynamic_shared_bytes": 61440,
            "runtime_parameters": {"T": length}, "ptxas_stack_bytes": 168,
            "ptxas_spill_load_bytes": 164, "ptxas_spill_store_bytes": 172,
            "inputs": ["q", "k", "v", "lse", "delta", "do", "block_mask"],
            "outputs": ["dk_temp", "dv"], "constants": common | {"M": blocks, "USE_OFFSETS": False},
        },
        {
            "order": 7, "stage": "dk_reduce", "kernel": "at::native::reduce_kernel",
            "grid": [length * 3 // 2, 1, 1], "warps": 4, "stages": None,
            "registers_per_thread": 54, "dynamic_shared_bytes": 0,
            "inputs": ["dk_temp"], "outputs": ["dk"], "constants": {"reduction_extent": 1},
        },
    ]
    for launch in launches:
        launch["input_bytes"] = sum(tensors[name]["bytes"] for name in launch["inputs"])
        launch["output_bytes"] = sum(tensors[name]["bytes"] for name in launch["outputs"])
    # The first 15 causal blocks have fewer than 16 active selections.
    active_block_hits = 4 * (length * 16 - 64 * sum(range(1, 16)))
    dq_selected_iterations = active_block_hits
    dkv_scan_iterations = 128 * blocks * (blocks + 1)
    return {
        "length": length,
        "num_blocks": blocks,
        "tensors": tensors,
        "launches": launches,
        "work_model": {
            "dq_selected_block_iterations": dq_selected_iterations,
            "dkv_mask_scan_iterations": dkv_scan_iterations,
            "dkv_active_block_hits": active_block_hits,
            "scan_to_active_ratio": dkv_scan_iterations / active_block_hits,
        },
    }


def main() -> None:
    root = Path("results/phase2/profiles")
    results = [launch_map(length) for length in LENGTHS]
    (root / "launch-map.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    with (root / "launch-map.csv").open("w", newline="") as handle:
        fields = [
            "length", "order", "stage", "kernel", "grid", "warps", "stages",
            "registers_per_thread", "dynamic_shared_bytes", "input_bytes", "output_bytes",
            "inputs", "outputs", "runtime_parameters", "constants",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for launch in result["launches"]:
                writer.writerow({
                    "length": result["length"], "order": launch["order"], "stage": launch["stage"],
                    "kernel": launch["kernel"], "grid": "x".join(map(str, launch["grid"])),
                    "warps": launch["warps"], "stages": launch["stages"],
                    "registers_per_thread": launch["registers_per_thread"],
                    "dynamic_shared_bytes": launch["dynamic_shared_bytes"],
                    "input_bytes": launch["input_bytes"], "output_bytes": launch["output_bytes"],
                    "inputs": ";".join(launch["inputs"]), "outputs": ";".join(launch["outputs"]),
                    "runtime_parameters": json.dumps(launch.get("runtime_parameters", {}), sort_keys=True),
                    "constants": json.dumps(launch["constants"], sort_keys=True),
                })
    print(json.dumps([result["work_model"] | {"length": result["length"]} for result in results]))


if __name__ == "__main__":
    main()

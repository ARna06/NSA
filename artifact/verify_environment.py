#!/usr/bin/env python3
"""Fail-fast validation for the frozen Phase 6 H100 environment."""

from __future__ import annotations

import platform
import subprocess
import sys

import datasets
import einops
import ninja
import pytest
import torch
import transformers
import triton


EXPECTED = {
    "python": (3, 11),
    "torch": "2.11.0+cu128",
    "triton": "3.6.0",
    "torch_cuda": "12.8",
    "transformers": "4.48.3",
    "datasets": "5.0.0",
    "einops": "0.8.2",
    "ninja": "1.13.0",
    "pytest": "9.1.1",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"ENVIRONMENT_ERROR: {message}")


def main() -> None:
    require(sys.version_info[:2] == EXPECTED["python"], f"Python {sys.version.split()[0]} != 3.11.x")
    actual = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "einops": einops.__version__,
        "ninja": ninja.__version__,
        "pytest": pytest.__version__,
    }
    for name, expected in EXPECTED.items():
        if name != "python":
            require(actual[name] == expected, f"{name} {actual[name]!r} != {expected!r}")
    require(torch.cuda.is_available(), "CUDA is unavailable")
    require(torch.cuda.device_count() == 1, "set CUDA_VISIBLE_DEVICES to exactly one H100")
    capability = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    require(capability == (9, 0), f"compute capability {capability} is not SM90")
    require("H100" in name, f"GPU {name!r} is not an H100")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    require(driver == "570.124.06", f"driver {driver} != 570.124.06")
    print({
        "status": "ENVIRONMENT_VERIFIED",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        **actual,
        "driver": driver,
        "gpu": name,
        "capability": capability,
    })


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fail-fast validation for the frozen Phase 6 H100 environment."""

from __future__ import annotations

import platform
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import datasets
import einops
import ninja
import numpy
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
    "numpy": "2.4.6",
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
        "numpy": numpy.__version__,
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
    os_release = Path("/etc/os-release").read_text()
    require('PRETTY_NAME="Rocky Linux 8.9 (Green Obsidian)"' in os_release, "OS is not Rocky Linux 8.9")
    gcc_output = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]
    require("8.5.0" in gcc_output, f"GCC is not 8.5.0: {gcc_output}")
    nvcc = os.environ.get("NVCC") or shutil.which("nvcc")
    require(nvcc is not None and Path(nvcc).is_file(), "set NVCC to the CUDA 12.8 nvcc executable")
    nvcc_output = subprocess.check_output([nvcc, "--version"], text=True)
    nvcc_match = re.search(r"release ([0-9.]+), V([0-9.]+)", nvcc_output)
    require(nvcc_match is not None, "could not parse nvcc version")
    require(nvcc_match.groups() == ("12.8", "12.8.93"), f"nvcc is not 12.8.93: {nvcc_match.groups()}")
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
        "gcc": gcc_output,
        "nvcc": nvcc_match.group(2),
    })


if __name__ == "__main__":
    main()

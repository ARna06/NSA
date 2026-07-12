# Phase 6 Environment Lock

## Validated Platform

- Rocky Linux 8.9, x86_64, glibc 2.28
- Python 3.11.15
- PyTorch 2.11.0+cu128
- Triton 3.6.0
- PyTorch CUDA runtime 12.8
- CUDA toolkit/nvcc 12.8.93
- GCC 8.5.0
- NVIDIA driver 570.124.06
- NVIDIA H100 NVL, compute capability 9.0 (SM90)

This lock describes the validated H100 environment. It does not claim
Blackwell support or validation.

## Python Lock

`artifact/requirements-lock.txt` pins every direct runtime/test dependency
used by the artifact. PyTorch `2.11.0+cu128` must be installed from the
organization's approved CUDA 12.8 wheel index; the artifact does not embed
binary wheels. Dependency reconstruction then installs the bundled NSA source
editable with `--no-deps --no-build-isolation`.

`artifact/verify_environment.py` rejects mismatched Python, PyTorch, Triton,
CUDA runtime, direct packages, driver, device count, GPU family, or compute
capability.

## Required Invocation State

```bash
export CUDA_VISIBLE_DEVICES=1
export PYTHON_BIN=/path/to/python3.11
export NVCC=/path/to/cuda-12.8/bin/nvcc
export TRITON_CACHE_DIR=/new/empty/directory
unset GIT_ALTERNATE_OBJECT_DIRECTORIES
```

The clean-room run uses physical device 1, exposed as logical `cuda:0`.
Compilation and benchmark warmups populate only the new cache.

## Hardware Counter Limitation

The installed driver sets protected NVIDIA performance counters to
administrator-only. No achieved occupancy, measured tensor-core utilization,
cache-hit, or warp-stall result is part of the artifact acceptance criteria.
The artifact relies on correctness, synchronized CUDA-event latency, workspace
accounting, raw samples, and dispatch behavior.

## Important Packaging Hashes

Bundle and implementation hashes are in `artifact-hashes.json`. The
reconstruction and final-verification scripts validate them before tests.

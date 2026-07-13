# H100 NSA Selected-Backward Research: Phase 0

Date: 2026-07-11 (Asia/Kolkata)

## Repository

The outer `ARna06/NSA` repository remains at clean tracked commit `4b95fab`.
The selected FLA implementation was cloned without replacing it:

- Path: `fla-native-sparse-attention/`
- Upstream: `https://github.com/fla-org/native-sparse-attention.git`
- Commit: `bd67af5` on `main` (2025-03-19)
- Submodules: initialized recursively at their pinned commits
- FLA worktree: clean after setup and execution
- Kernel modifications: none

The unrelated outer `.vscode/` directory was left untouched.

## Environment

- Host: Rocky Linux 8.9, kernel 4.18.0-513.5.1.el8_9
- GPUs: 2x NVIDIA H100 NVL; 95,830 MiB reported per GPU
- Driver: 570.124.06; driver-supported CUDA: 12.8
- Topology: GPU0-GPU1 NV12; GPU0 CPU affinity 0-15,64-79, NUMA 0
- Conda environment: `research`, Python 3.11.15
- PyTorch: 2.11.0+cu128; CUDA runtime 12.8; cuDNN 9.19.0
- Triton: 3.6.0
- nvcc: 12.8.93 from the installed CUDA 12.8 module
- Default GCC: 8.5.0; installed compiler module also provides GCC 11.4.0

Raw captures are under `results/environment/`.

## CUDA Verification

With `CUDA_VISIBLE_DEVICES=0`, PyTorch saw one H100 NVL with compute capability
9.0. A 2048x2048 BF16 matmul completed and synchronized; finite gradients were
produced for both inputs.

- Allocated after matmul: 56 MiB
- Allocated after backward: 104 MiB
- Peak allocated: 136 MiB
- Peak reserved: 186 MiB

## Dependencies

The README, `pyproject.toml`, and `setup.py` were read. The project was installed
editable into `research`. Missing declared runtime dependencies and pytest were
installed. `pip check` reports no broken requirements.

The unconstrained `transformers>=4.45.0` initially resolved to 5.13.0, which is
incompatible with the pinned FLA submodule (`bitnet` model registration collision).
Transformers was pinned to 4.48.3, after which project imports succeeded.

Final relevant versions: Transformers 4.48.3, Datasets 5.0.0, Einops 0.8.2,
Ninja 1.13.0, pytest 9.1.1.

## Code Map

See `results/code-map.md`. The selected path is implemented in one Triton module:
forward at line 472; backward preprocessing, dQ, and dK/dV at lines 587, 617,
and 724; PyTorch reference code is in `ops/naive.py`.

## Correctness

See `results/baseline/test-results.md` and its raw logs.

- `tests/test_nsa.py`: 52 collected, 52 failed, 0 passed; 32.18 seconds
- `tests/test_nsa_with_compression.py`: 0 collected, 1 collection error; 3.36 seconds

The first suite uses an obsolete `parallel_nsa` signature without required
`g_cmp`. The second imports a removed or renamed API. These are checkout-internal
test/API inconsistencies, not numerical H100 failures; the Triton selected kernel
was not reached by the first suite.

## Baseline Benchmark

See `results/baseline/benchmark-results.md` and `fla-benchmark-nsa-raw.txt`.
The unchanged benchmark failed in 2.86 seconds because its undeclared
`flash_attn` dependency is absent, so warm-up and timing were not reached.
FlashAttention source installation also exposed the default GCC 8.5 incompatibility
with PyTorch 2.11. No benchmark parameters were changed.

## Failures and Ambiguities

1. Current `main` has tests and a benchmark that do not match its public NSA API.
2. Project metadata lacks an upper Transformers bound needed by this pinned FLA revision.
3. FlashAttention is required by the benchmark but undeclared and has no available prebuilt wheel for this exact PyTorch 2.11/CUDA 12.8 combination.
4. No valid correctness or performance baseline exists yet, so kernel optimization would be premature.

## Recommended Phase 1 Scope

1. Establish a coherent upstream revision or minimally reconcile only the test and benchmark harnesses with the current `parallel_nsa` API.
2. Pin a reproducible dependency set, including Transformers and a working FlashAttention build using GCC 11.4.
3. Re-run both correctness suites unchanged in coverage and obtain clean forward/backward numerical results.
4. Run the existing benchmark after warm-up and preserve its raw timing table.
5. Only then profile selected backward and define optimization targets; do not rewrite kernels before these gates pass.

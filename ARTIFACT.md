# H100 A1 Selected-Backward Research Artifact

This artifact reproduces the frozen A1 selected-attention backward research
prototype on NVIDIA H100 SM90. It does not claim production readiness,
Blackwell support, or support outside the conservative Phase 4 dispatch
predicate.

## Validated Contract

- BF16 inputs with FP32 accumulation
- causal fixed-index selected attention
- unique active block IDs
- batch 1, Hq64/Hkv4 (GQA16)
- Dqk192, Dv128, block size 64, top-k 16
- exact dispatch lengths 2K, 4K, 8K, 16K, 32K, and 64K
- NVIDIA H100 NVL, SM90

Duplicate active blocks, GQA1/2/4/8, batch 2, and shapes outside the recorded
predicate use the unchanged FLA fallback or fail clearly as documented.

## Inputs

A portable release consists of the outer source tree plus:

- `artifact/bundles/native-sparse-attention-135cf9a.bundle`
- `artifact/bundles/flash-linear-attention-1db7dea.bundle`
- a Python 3.11 environment matching `artifact/requirements-lock.txt`

The Git bundles are self-contained and include the exact local commits that
are unavailable from their configured public remotes. Their projects are MIT
licensed and retain their license files and full histories.

## Setup

Expose exactly one H100 and point to the pinned interpreter:

```bash
export CUDA_VISIBLE_DEVICES=1
export PYTHON_BIN=/path/to/python3.11
export NVCC=/path/to/cuda-12.8/bin/nvcc
export TRITON_CACHE_DIR=/new/empty/triton-cache
unset GIT_ALTERNATE_OBJECT_DIRECTORIES
```

Verify the binary environment, reconstruct dependencies, and verify hashes:

```bash
PYTHON_BIN="$PYTHON_BIN" artifact/run.sh environment
PYTHON_BIN="$PYTHON_BIN" artifact/run.sh reconstruct
PYTHON_BIN="$PYTHON_BIN" artifact/run.sh verify
```

Reconstruction fails if a bundle hash, Git commit, submodule gitlink, package
version, driver, GPU family, or source hash differs from the frozen artifact.

## Entry Points

```bash
# Small independent correctness smoke test
artifact/run.sh smoke

# Shared mean-pooling compatibility suite
artifact/run.sh compatibility

# Full Phase 1 plus 36-row A1 correctness regression
artifact/run.sh a1-correctness

# Conservative dispatcher verification
artifact/run.sh dispatcher

# Chunked-oracle equivalence tests
artifact/run.sh exact-unit

# One complete 64K O/dQ/dK/dV oracle comparison
artifact/run.sh exact-64k

# All exact lengths and seeds, including three 64K cases
artifact/run.sh exact-full

# Canonical Phase 4C end-to-end benchmark
artifact/run.sh benchmark

# Final source and bundle integrity verification
artifact/run.sh verify
```

Set `PYTHON_BIN` on every command when the pinned interpreter is not the shell
default. `artifact/run.sh` sets the required `PYTHONPATH` and uses the supplied
empty `TRITON_CACHE_DIR`.

## Expected Gates

- compatibility oracle: 3 passed
- compatibility matrix: 30/30 seeded rows
- A1 correctness: 36/36 rows
- focused Phase 3 tests: 17 passed, 4 expected xfailed
- dispatcher: 32 passed
- chunked-oracle equivalence: 7 passed
- complete exact-length matrix: 12/12, `EXACT_LENGTH_VALIDATED`
- remediated 64K workspace: 3,238,002,688 incremental allocated bytes

Timing is not required to be bitwise identical. Raw post-warm-up samples,
variance, preprocessing, and workspace must be reported. The verified GPU 0
and GPU 1 results are under `results/phase5/`.

## Evidence And Limitations

Dependency provenance is in `results/phase6/dependency-manifest.json` and
`dependency-audit.md`. Environment details are in `environment-lock.md`.
Clean-room commands and results are in `results/phase6/clean-room-raw/` and
`clean-room-verification.{md,json}`.

NVIDIA hardware performance counters are protected in the validated
environment. The artifact makes no achieved-occupancy, tensor-core
utilization, cache-hit, or warp-stall claim.

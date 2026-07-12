# Phase 5B Independent Reproduction

## Classification

`REPRODUCED_WITH_VARIANCE`

The frozen Phase 4 research prototype reproduced on physical CUDA device 1
from detached clean worktrees. Correctness is identical to device 0, the
remediated A1 workspace measurement is byte-identical, and every eligible
performance row retains the A1 benefit. Cross-device eligible end-to-end
medians differ by at most 2.32% for complete step and 2.82% for selected
backward, so the result is labeled with variance rather than as numerically
identical performance.

No implementation, dispatcher, oracle, selected-attention kernel, or pooling
helper was modified.

## Reproduction Source

| Repository | Frozen commit |
|---|---|
| Outer research checkpoint | `e0f60b81d8fd175c218b9c645c2c4b3b331f0496` |
| Nested native-sparse-attention | `135cf9ab3aaa61e0b047679d51a79ecf714e8293` |
| FLA mean-pooling helper | `1db7dea53b612c70f9389a5e0d1833e76fda1f2b` |
| Original FLA baseline | `bd67af59b90afa34b25f61d2922e612d10dba3bd` |

The clean outer worktree was `/tmp/nsa-phase5b-reproduction`. The nested NSA
repository was installed editable into an isolated overlay at
`/tmp/nsa-phase5b-venv`. Dependency resolution was disabled so the recorded
PyTorch/Triton/CUDA stack was not changed.

Phase 5A was produced after the Phase 4 freeze and is not part of `e0f60b8`.
Its four oracle/runner files were therefore copied into the clean worktree as
an explicitly declared verification payload. Source and destination SHA-256
checksums match.

## Environment

| Item | Reproduced value |
|---|---|
| Python | 3.11.15 |
| PyTorch | 2.11.0+cu128 |
| Triton | 3.6.0 |
| CUDA runtime | 12.8 |
| nvcc | 12.8.93 |
| GCC | 8.5.0 |
| Driver | 570.124.06 |
| GPU | NVIDIA H100 NVL, physical device 1 |
| GPU UUID | `GPU-98c03cc1-551e-e94b-a341-8321bb8db979` |

Every GPU command set `CUDA_VISIBLE_DEVICES=1`. Code consequently sees its
isolated physical GPU as logical `cuda:0`, as expected.

## Correctness Results

| Gate | GPU 1 reproduction |
|---|---|
| Phase 1 full runner | 2 supported/correct, 4 unsupported small-GQA, 2 documented duplicate failures |
| Phase 1 high precision | FP64 gradcheck pass; FP64/FP32 finite differences pass |
| Compatibility oracle | 3 passed |
| Compatibility seeded matrix | 10 cases x 3 seeds, 30/30 pass |
| Upstream mean pooling | 80 passed, 176 deselected |
| Phase 3 A1 matrix | 36/36 pass; all finite |
| Phase 3 focused suite | 17 passed, 4 expected xfailed |
| Dispatcher | 32 passed |
| Chunked-oracle equivalence | 7 passed |
| Exact dispatched lengths | 12/12, `EXACT_LENGTH_VALIDATED` |
| Phase 4C correctness | 3 single-step seeds, 3 stability steps, 3 negative controls pass |

The exact-length case IDs, dispatch paths, and every stored O/dQ/dK/dV error
scalar are identical between GPU 0 and GPU 1. Maximum relative RMSE on both:

| Component | Maximum relative RMSE |
|---|---:|
| O | 0.2720% |
| dQ | 0.2886% |
| dK | 0.3414% |
| dV | 0.2983% |

All remain well below the unchanged 1.5% output and 2.0% gradient thresholds.

## Workspace

The frozen definition remains post-compilation peak incremental allocated
bytes above persistent inputs and saved forward state. Reserved memory remains
separate.

| Variant at 64K | GPU 0, three runs | GPU 1, three runs | Ceiling result |
|---|---:|---:|---|
| Original FLA | 3,238,002,688 each | 3,238,002,688 each | pass |
| Original A1 | 3,254,673,920 each | 3,254,673,920 each | expected fail |
| Remediated A1 | 3,238,002,688 each | 3,238,002,688 each | pass |

The original `3,238,002,688`-byte ceiling passes in 3/3 GPU 1 runs with zero
cross-device difference.

## Phase 3 Timing

Each GPU result comprises three independent processes. Each process uses three
warmups followed by ten synchronized CUDA-event samples for every length and
selection pattern.

- GPU 1 baseline median deltas versus GPU 0: -0.79% to -0.03%.
- GPU 1 A1 median deltas versus GPU 0: -0.36% to +2.79%.
- Maximum GPU 1 cross-process CV: 1.12% baseline and 0.45% A1.
- A1 remains faster for all 12 uniform/local/sink rows at 8K-64K.

All run medians, CV values, sample counts, and percent deltas are in
`reproduction-timings.csv`.

## End-To-End Timing

The canonical Phase 4C protocol used three warmups, ten alternating
baseline/automatic samples for eligible inputs, and five for the unsupported
control.

| T | GPU 0 baseline/auto | GPU 0 speedup | GPU 1 baseline/auto | GPU 1 speedup | GPU 1 A1 hit |
|---:|---:|---:|---:|---:|---:|
| 2K | 7.609 / 6.482 ms | 1.174x | 7.691 / 6.453 ms | 1.192x | 100% |
| 16K | 53.067 / 37.690 ms | 1.408x | 51.837 / 37.348 ms | 1.388x | 100% |
| 64K | 321.998 / 142.234 ms | 2.264x | 322.214 / 142.042 ms | 2.268x | 100% |
| 12K unsupported | 39.539 / 39.457 ms | fallback | 38.678 / 39.266 ms | fallback | 0% |

Eligible complete-step median differences between devices are at most 2.32%.
Peak allocated, peak reserved, and explicit A1 workspace medians are identical
between devices at every measured length. The unsupported 12K row stays on
FLA; its small order-sensitive timing reversal is not an A1 performance result.

## Clean-Tree Audit

The protected hashes in the reproduction tree match the frozen manifest:

| Component | SHA-256 |
|---|---|
| Phase 1 oracle | `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a` |
| Original A1 | `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240` |
| Remediated A1 | `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1` |
| Dispatcher | `f84d12b54d8db5c3f09035aa9f683603a545eb155020c36244d5c7a2064611bd` |
| NSA integration | `9d032c5167dce989117d694fd66847b2e2e029ca54fc3a2a95590faff670b8a2` |
| Mean pooling | `f19ce94dd86eaf1f8f892318277b1fa5250a7909b048918864632193ae8c0208` |

The only untracked outer-worktree content after execution is:

- the declared nested NSA worktree;
- the declared Phase 5A verification payload;
- generated `__pycache__` and `.pytest_cache` directories.

The initial Triton cache was empty. All required kernels compiled from source,
so no pre-existing compiler cache was required.

## Packaging Limitation

The documented recursive submodule command did not by itself reproduce two
recorded gitlinks: the Phase 4 nested NSA integration and FLA compatibility
commits are local commits not advertised by their declared public remotes.
The mismatch was detected before installation and the exact declared commits
were fetched from the original local Git object stores. The small mean-pooling
patch is also preserved as a tracked outer artifact.

This does not affect the GPU 1 correctness or timing result, but a third-party
checkout on another machine needs those commits published or bundled. It is a
source-packaging limitation, not a hidden runtime-file or cache dependency.

## Logs

The exact setup and execution sequence is in
`results/phase5/reproduction-raw/commands.log`. Combined stdout/stderr for
every substantive test and benchmark is retained as numbered logs in the same
directory. The initial upstream-pooling invocation from the outer directory
is recorded as a command-location error; the corrected invocation from the
FLA helper repository passed all 80 selected tests.

Machine-readable results are in `reproduction.json` and the 87-row
`reproduction-timings.csv`.

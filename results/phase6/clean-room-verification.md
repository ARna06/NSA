# Phase 6 Clean-Room Verification

## Classification

`PORTABLE_REPRODUCTION_SUCCESS`

The frozen H100 A1 research prototype was reconstructed in a new directory
without access to an existing repository object store, Git alternates, an
existing compiler cache, or an undeclared local file. The clean-room run
reproduced complete Phase 5 correctness, workspace, Phase 3 timing, dispatcher,
and end-to-end coverage.

No A1 kernel, dispatcher, fallback, oracle, threshold, benchmark shape, or
measured result was changed during packaging.

## Portable Release

| Artifact | Size | SHA-256 |
|---|---:|---|
| Final outer source bundle through `6bf9675` | 4.0 MiB | `397c166951ae83d298136db187238d0beffe3778c1d2858b3e572ad9937d77fc` |
| NSA bundle through `135cf9a` | 121 KiB | `8275ea33e492ef04be5e6fed58c85244d6abc43118d32fad3df57a5b310d912d` |
| FLA bundle through `1db7dea` | 3.1 MiB | `a564cc2a1fec3298969c11cebae775e30b8784bcbbfe0317b51d10013d72432f` |

All three bundles report complete histories. NSA and FLA retain their MIT
license files and provenance. The public remotes were not used to substitute
the two unavailable revisions.

## Isolation Proof

The outer source was cloned from its release bundle with `--no-local` into
`/tmp/nsa-phase6-cleanroom-69b35d7`, outside every existing repository. The
NSA and FLA repositories were then cloned exclusively from the packaged
dependency bundles.

- `GIT_ALTERNATE_OBJECT_DIRECTORIES` was unset for reconstruction and tests.
- No `objects/info/alternates` file exists in the outer or nested clones.
- NSA has an independent 474-object pack.
- FLA has an independent 9,725-object pack.
- The Triton cache directory was newly created and initially empty.
- Editable installation resolves `native_sparse_attention` from the
  clean-room repository.
- Optional Flame, TorchTitan, and evaluation submodules were not initialized
  because no artifact entry point imports or executes them.

Generated `__pycache__`, `.pytest_cache`, and Triton-cache files appeared only
after execution and are not artifact inputs.

## Environment

The strict environment verifier passed on:

- Rocky Linux 8.9 x86_64
- Python 3.11.15
- PyTorch 2.11.0+cu128
- Triton 3.6.0
- CUDA runtime 12.8 and driver 570.124.06
- NVIDIA H100 NVL, physical device 1, SM90

The final checkpoint additionally fails on an incorrect Rocky Linux release,
GCC, nvcc, or NumPy version. Its minimum clean-room suite passed compatibility,
36/36 A1 rows, the focused Phase 3 tests, all dispatcher tests, oracle
equivalence, one complete 64K case, and the canonical end-to-end benchmark.
The full matrix below ran on its parent `69b35d7`; `6bf9675` changes only this
environment verifier and documentation, with zero implementation diff.

The artifact does not claim Blackwell validation. Protected GPU performance
counters remain unavailable.

## Correctness

| Gate | Clean-room result |
|---|---|
| Compatibility independent oracle | 3 passed |
| Compatibility seeded matrix | 30/30 passed |
| Phase 1 | frozen supported/unsupported/duplicate classifications reproduced |
| Phase 1 high precision | gradcheck and finite differences pass |
| A1 correctness | 36/36 passed, all finite |
| Phase 3 focused suite | 17 passed, 4 expected xfailed |
| Dispatcher | 32 passed |
| Chunked-oracle equivalence | 7 passed |
| Exact dispatched-length matrix | 12/12, `EXACT_LENGTH_VALIDATED` |

The full exact-length matrix includes three complete 64K seeds. Every stored
O/dQ/dK/dV metric scalar is bit-identical to the verified Phase 5 result; the
maximum scalar difference is zero.

## Source Integrity

| Component | Clean-room SHA-256 |
|---|---|
| Phase 1 oracle | `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a` |
| Original A1 | `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240` |
| Remediated A1 | `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1` |
| Dispatcher | `f84d12b54d8db5c3f09035aa9f683603a545eb155020c36244d5c7a2064611bd` |
| Track B | `788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee` |
| NSA integration | `9d032c5167dce989117d694fd66847b2e2e029ca54fc3a2a95590faff670b8a2` |
| Mean pooling | `f19ce94dd86eaf1f8f892318277b1fa5250a7909b048918864632193ae8c0208` |
| Dispatch table | `b4ea02555d8b0cc466da4bcb17b11ef730818a645040a45fe0b964408820fa56` |

Hash verification passed before and after all GPU execution.

## Workspace

The unchanged definition is post-compilation peak incremental allocated bytes
above persistent inputs and saved forward state.

| 64K variant | Three clean-room measurements | Result |
|---|---:|---|
| Original FLA | 3,238,002,688 each | pass |
| Original A1 | 3,254,673,920 each | expected ceiling failure |
| Remediated A1 | 3,238,002,688 each | pass |

The remediated result differs from Phase 5 by zero bytes.

## Performance

Phase 3 was repeated in three independent processes. Each case used three
warmups and ten synchronized CUDA-event samples.

- all 12 uniform/local/sink rows retain the A1 speedup;
- maximum median delta from Phase 5 is 1.55% baseline and 1.24% A1;
- maximum clean-room cross-process CV is 0.71% baseline and 0.31% A1.

The canonical end-to-end workload used three warmups and ten alternating
baseline/automatic samples:

| T | Baseline step | Automatic step | Speedup | Automatic A1 hit |
|---:|---:|---:|---:|---:|
| 2K | 7.641 ms | 6.454 ms | 1.184x | 100% |
| 16K | 52.347 ms | 37.447 ms | 1.398x | 100% |
| 64K | 322.493 ms | 142.124 ms | 2.269x | 100% |
| 12K unsupported | 39.283 ms | 39.088 ms | fallback control | 0% |

The maximum eligible complete-step median delta from the Phase 5 GPU 1 run is
0.98%. Peak allocated/reserved memory and explicit workspace remain included.
Timing differences are reported rather than hidden; timing identity is not a
correctness requirement.

## Remaining Limits

1. The artifact pins but does not redistribute PyTorch/CUDA binary wheels.
2. Validation remains H100 SM90 only.
3. Protected GPU counters remain unavailable; modeled occupancy or instruction
   presence is not presented as measured utilization.
4. The outer source bundle represents the tested packaging checkpoint. This
   verification report and raw logs are accompanying evidence rather than
   inputs required to reconstruct that checkpoint.

The complete command sequence is `clean-room-raw/commands.log`. Numbered raw
logs and machine-readable outputs are retained under `clean-room-raw/`.

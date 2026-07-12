# Phase 4 Research Prototype Freeze

## Milestone

- Verified classification: **RESEARCH-PROTOTYPE**.
- Suggested tag: `phase4-a1-research-prototype`.
- Outer checkpoint parent:
  `9771c42ac0a0be3d155224a0105f42ce1a6a7194`.
- Outer branch: `compat/triton36-mean-pooling`.
- Phase 3 SUCCESS checkpoint:
  `49e570b59147229be132de7d86a4594a92f1aa67`.
- Phase 4B dispatcher checkpoint:
  `e621f48091934592c3ac9d912dd29e1b02d2e1fd`.

The checkpoint commit containing this manifest is the intentional Phase 4
freeze. No kernel, dispatcher, oracle, fallback, compatibility helper, or
benchmark implementation was changed while creating the freeze metadata.

## Repository Chain

The outer research repository contains the Phase 4 evaluation and artifact
checkpoint. The NSA and helper repositories retain their own identifiable
commits:

| Repository | Branch | Commit | Responsibility |
|---|---|---|---|
| outer research | `compat/triton36-mean-pooling` | parent `9771c42ac0a0be3d155224a0105f42ce1a6a7194` | Phase 4 dispatcher, harnesses, verification, results, and this freeze |
| nested NSA | `compat/triton36-mean-pooling` | `135cf9ab3aaa61e0b047679d51a79ecf714e8293` | conservative backward integration plus helper pointer |
| FLA helper | `compat/triton36-mean-pooling` | `1db7dea53b612c70f9389a5e0d1833e76fda1f2b` | shared Triton 3.6 mean-pooling compatibility patch |
| original FLA baseline | n/a | `bd67af59b90afa34b25f61d2922e612d10dba3bd` | unchanged selected-attention fallback implementation |

The helper patch changes only `fla/ops/utils/pooling.py`. It removes the
contradictory `tl.constexpr` declaration from the runtime `T` argument in both
pooling kernels and preserves the public interface and mathematics. It is
shared identically by forced baseline, automatic dispatch, and forced A1.

## Preserved Components

| Component | SHA-256 / commit | State |
|---|---|---|
| Phase 1 independent oracle | `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a` | unchanged |
| Phase 1 correctness contract | `31d91826b49db248e99b542f91d3e432d45aaddcbeca987f39445b9a34e6b540` | unchanged |
| Original A1 | `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240` | unchanged and explicitly callable |
| Remediated A1 | `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1` | unchanged; automatic path implementation |
| Dispatcher | `f84d12b54d8db5c3f09035aa9f683603a545eb155020c36244d5c7a2064611bd` | unchanged conservative predicate |
| NSA autograd integration | `9d032c5167dce989117d694fd66847b2e2e029ca54fc3a2a95590faff670b8a2` | unchanged; baseline remains callable |
| Track B implementation | `788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee` | frozen negative result; disabled by default |
| Mean-pooling helper | `f19ce94dd86eaf1f8f892318277b1fa5250a7909b048918864632193ae8c0208` | verified shared compatibility version |

Track B remains a documented negative result. FSA is stronger on seven of
eight common configurations, no post-hoc special case exists, and Track B is
not selected by default. Its tracked summaries and all raw/profiler artifact
checksums are preserved by the Phase 3 milestone inventory and by this
milestone's complete artifact inventory.

## Verified Phase 4 State

- Phase 4A: 72/72 production-factorial configurations are supported and
  faster; 216/216 three-seed oracle gates pass.
- Dispatcher: 32/32 tests pass; unsupported and duplicate inputs fall back or
  fail clearly; original FLA remains callable.
- Phase 4C correctness: three seeds, three stability steps, and three negative
  controls pass.
- Headline complete-step speedup: 1.174x at 2K, 1.408x at 16K, and 2.264x at
  64K, including dispatch and shared preprocessing.
- Automatic A1 hit rate: 100% on measured eligible rows and 0% on the 12K
  unsupported control.
- Phase 3 workspace ceiling: deferred-map A1 reproduces the unchanged
  3,238,002,688-byte ceiling over three runs.
- Compatibility classification: `COMPATIBILITY_FIX_VERIFIED`.
- Phase 4 independent classification: `RESEARCH-PROTOTYPE`.

## Environment

- Python 3.11.15
- PyTorch `2.11.0+cu128`
- Triton 3.6.0; exact source commit unavailable from wheel metadata
- PyTorch CUDA runtime 12.8
- nvcc 12.8.93
- NVIDIA driver 570.124.06
- NVIDIA H100 NVL, SM90
- CUDA device 0 only

The environment is unchanged from the successful Phase 3 and Phase 4
measurements. Protected NVIDIA counters remain unavailable. No achieved
occupancy, measured tensor-core utilization, cache-hit, or warp-stall claim is
made.

## Artifact Inventory

`artifact-inventory.csv` is the complete path/size/SHA-256 inventory for 845
files across:

- Phase 4 implementation, reports, correctness matrices, and raw samples;
- Phase 1 oracle and correctness contract;
- original/remediated A1 and Track B source;
- Track B summaries, raw logs, Nsight Systems reports, and workspace results;
- Phase 3 milestone metadata and checksum inventories;
- mean-pooling compatibility source, reproducer, IR, results, and verification;
- original FLA fallback integration and the conservative dispatcher.

Large profiler binaries remain outside the outer Git checkpoint but are
preserved on disk and covered by the inventory. All Phase 4 artifacts are only
2.6 MiB and are included in the checkpoint, including raw JSON and raw timing
samples. The existing Phase 3 checkpoint retains its own complete raw-results
checksum inventory.

## Checkpoint Scope

The intentional outer checkpoint includes:

- all `phase4/` source files except generated bytecode;
- all `results/phase4/` reports, matrices, raw samples, checksums, and milestone
  metadata;
- `results/compatibility/verification.md` and
  `results/compatibility/verification.json`.

It excludes the user's pre-existing `.gitignore` modification, generated
`__pycache__` directories, unrelated Phase 0-2 files, untracked large profiler
caches, and all other unrelated working-tree content.

## Known Limitations

1. Production-factorial oracle gates use the T=193 shape-equivalent partial-
   causal case rather than a full Python-oracle materialization at 2K-64K.
2. Phase 4C evaluates the supported broad `parallel_nsa` training workload;
   the higher-level module cannot express unequal Dqk192/Dv128.
3. A1 and the dispatcher remain explicitly scoped research modules.
4. Duplicate active block IDs remain outside the A1 performance contract.
5. GQA1/2/4/8 remain outside A1; Track B is frozen and disabled.
6. Protected performance-counter claims remain pending.

No benchmark, profiler, or CUDA compute process was active when this freeze was
prepared.

# Mean-Pooling Compatibility Verification

## Classification

`COMPATIBILITY_FIX_VERIFIED`

The Triton 3.6 compatibility fix is independently verified. The only
implementation change is the removal of the contradictory `tl.constexpr`
designation from the runtime `T` argument in the mean-pooling forward and
backward kernels. The public helper contract and all protected selected-
attention work remain unchanged.

## Verification Scope

- Outer branch: `compat/triton36-mean-pooling` at
  `9771c42ac0a0be3d155224a0105f42ce1a6a7194`.
- Nested NSA compatibility commit:
  `135cf9ab3aaa61e0b047679d51a79ecf714e8293`.
- Helper compatibility commit:
  `1db7dea53b612c70f9389a5e0d1833e76fda1f2b`.
- Helper parent independently tested:
  `7a21647cf63d8ac396947300b8777767067e6269`.
- Research environment: Python 3.11.15, PyTorch `2.11.0+cu128`, Triton
  3.6.0, CUDA runtime 12.8, driver 570.124.06, NVIDIA H100 NVL.

No implementation code was modified during this verification. Existing user
changes and untracked artifacts were preserved.

## Audit Results

| # | Requirement | Result | Independent evidence |
|---:|---|---|---|
| 1 | Original failure does not reach A1 | PASS | The exact helper parent was loaded from a detached temporary worktree. Direct BF16 pooling produced Triton `CompilationError` during `ast_to_ttir`; no A1/dispatcher frame appeared and zero TTIR/TTGIR/LLVM/PTX files were emitted. |
| 2 | Reproducer is independent of selected attention | PASS | `repro_mean_pooling.py` imports only `json`, `traceback`, `torch`, and `fla.ops.utils.mean_pooling`. It contains no A1, dispatcher, NSA, or selected-attention reference. |
| 3 | Oracle is independent and validated | PASS | The oracle imports only PyTorch. Two FP64 gradchecks and the exact analytical partial-chunk gradient test passed. It does not import Triton or the helper. |
| 4 | Root cause is a specific construct | PASS | Triton 3.6 rejects `T: tl.constexpr` when `T` is also listed in `do_not_specialize`. A declaration-only kernel reproduces the same front-end error. Historical upstream commit `0690a6f865a429a676dcb0cd38f84c484080f85a` independently removes the same annotation. |
| 5 | Patch changes only mean pooling | PASS | Helper commit changes only `fla/ops/utils/pooling.py`: two annotation removals and a compatibility comment. The nested commit changes only that submodule pointer. |
| 6 | Protected hashes unchanged | PASS | All six recorded hashes match; values are listed below. Selected-attention kernel directories have no compatibility diff. |
| 7 | Public contract unchanged | PASS | `mean_pooling(x, chunk_size, cu_seqlens=None, head_first=False)`, the autograd return contract, layouts, chunking, masking, output dtype, and partial-block behavior are unchanged. Only internal kernel specialization metadata changed. |
| 8 | Three-seed forward/backward accuracy | PASS | Ten cases over seeds 17, 41, and 97 produced 30 passing seed rows. Maximum output relative RMSE was `9.94473978721544e-08`; maximum input-gradient relative RMSE was `0.0`; all values were finite. |
| 9 | Partial and boundary cases | PASS | Full and partial chunks at T=1, 63, 64, 65, 129, 130, 2048; chunk sizes 1, 32, 64; fixed and packed variable-length boundaries; batch 1/2; BF16/FP32 all passed. Upstream pooling tests also passed 80 cases. |
| 10 | Three preflights pass beyond helper | PASS | Fresh baseline, automatic, and forced-A1 processes completed forward and backward, each recorded one selected-attention forward call and a reached backward dispatcher. Paths were baseline, A1, and A1 respectively. |
| 11 | Same patch and environment in every mode | PASS | All preflights used the same executable, `CUDA_VISIBLE_DEVICES=0`, module checkout, and common `parallel_nsa` call to imported `fla.ops.utils.mean_pooling` before mode-specific backward dispatch. |
| 12 | Criteria and tolerances unchanged | PASS | Phase 1 oracle and contract hashes are unchanged. No Phase 1, A1, Track B, dispatcher, or pre-existing test tolerance changed. The new compatibility oracle uses its own stricter 0.5% BF16 threshold and does not redefine an existing criterion. |
| 13 | Separate environment did not mutate Phase 3 | PASS | The research environment still exactly matches the Phase 3 milestone versions. The existing isolated PyTorch 2.8/Triton 3.4 environment was used only for the declaration-only comparison; no package installation or environment replacement occurred. |
| 14 | Phase 1 and dispatcher regressions pass | PASS | Fresh Phase 1 runner completed with the original classifications: 2 supported/correct, 4 unsupported-by-baseline, and 2 duplicate-semantic incorrect cases. FP64/FP32 finite differences and FP64 gradcheck passed. Expected-failure suite: 1 passed, 4 xfailed. Dispatcher: 32 passed. |

## Root-Cause Reproduction

The direct reproducer was rerun against the exact unpatched helper parent in a
detached temporary worktree. It deterministically reached:

```text
T marked as constexpr and listed in do_not_specialize/do_not_specialize_on_alignment.
Remove constexpr designation to skip specialization.
```

The failure occurs in Triton's AST-to-TTIR front-end validation at the kernel
argument declaration, before lowering or launch. The reproducer intentionally
serializes the exception as JSON and exits normally; its `status: error`,
`error_type: CompilationError`, traceback, and absence of generated IR are the
failure evidence.

The declaration-only reproducer gives the same result with PyTorch 2.11 /
Triton 3.6 and compiles and launches with PyTorch 2.8 / Triton 3.4. This
isolates a compiler semantic change rather than a dot size, reduction,
masking, dtype-promotion, pointer, layout, A1, or selected-attention defect.

## Protected Hashes

| Component | SHA-256 |
|---|---|
| Phase 1 oracle | `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a` |
| Original A1 | `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240` |
| Remediated A1 | `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1` |
| Track B | `788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee` |
| Dispatcher | `f84d12b54d8db5c3f09035aa9f683603a545eb155020c36244d5c7a2064611bd` |
| NSA selected-attention integration | `9d032c5167dce989117d694fd66847b2e2e029ca54fc3a2a95590faff670b8a2` |

## Independent Reruns

| Test | Result |
|---|---|
| Unpatched direct helper | Expected Triton 3.6 compilation failure before TTIR |
| Declaration-only Triton 3.6 | Expected compilation failure at conflicting `T` declaration |
| Declaration-only isolated Triton 3.4 | Pass and launch |
| Oracle tests | 3 passed |
| Patched helper matrix | 10/10 cases, 30/30 seed rows passed |
| Upstream pooling suite | 80 passed, 176 deselected |
| Phase 1 full runner | Completed with unchanged classifications and high-precision passes |
| Phase 1 expected failures | 1 passed, 4 xfailed |
| Dispatcher suite | 32 passed |
| Forced baseline preflight | Forward/backward pass; baseline path |
| Automatic preflight | Forward/backward pass; A1 path |
| Forced A1 preflight | Forward/backward pass; A1 path |

No compatibility verification process remains on CUDA device 0.

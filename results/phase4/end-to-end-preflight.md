# Phase 4C Post-Compatibility Preflight

## Result

**PASS.** The verified Triton 3.6 mean-pooling compatibility change removes
the shared dependency blocker. Forced baseline, automatic dispatch, and
forced A1 now complete the broad `parallel_nsa` forward and backward path.

## Compatibility Attribution

The compatibility change is isolated from A1:

- Helper commit: `1db7dea53b612c70f9389a5e0d1833e76fda1f2b`
  (`compat: make pooling T runtime for Triton 3.6`).
- Nested NSA submodule-pointer commit:
  `135cf9ab3aaa61e0b047679d51a79ecf714e8293`.
- Outer evidence checkpoint:
  `9771c42ac0a0be3d155224a0105f42ce1a6a7194`.
- Verified compatibility classification: `COMPATIBILITY_FIX_VERIFIED`.

The helper commit changes only `fla/ops/utils/pooling.py`: the runtime `T`
argument is no longer simultaneously declared `tl.constexpr` and listed in
`do_not_specialize`. The public helper interface and mathematical behavior are
unchanged. The same imported helper runs before mode-specific backward
dispatch in all three modes.

No PyTorch, Triton, CUDA, driver, A1, dispatcher, oracle, Track B, or selected-
attention kernel version changed. Therefore the conditional cross-compiler
Phase 3 re-verification requirement did not apply.

## Regression Gates

| Gate | Fresh result |
|---|---|
| Complete Phase 1 runner | completed; 2 supported/correct, 4 unsupported-by-baseline, 2 duplicate-semantic incorrect |
| Phase 1 FP64/FP32 finite differences | pass |
| Phase 1 FP64 gradcheck | pass |
| A1 correctness matrix | 36/36 rows pass, seeds 17/41/97 |
| Remediated A1 correctness matrix | 36/36 rows pass, all finite |
| Focused A1/remediation pytest | 17 passed, 4 expected xfailed |
| Dispatcher suite | 32 passed |

Raw gate outputs are under
`results/phase4/end-to-end-raw/post-compat-gates/`.

## Three-Mode Preflight

Each mode ran in a fresh process at B1, T=2048, Hq64/Hkv4, Dqk192/Dv128,
B64/K16, BF16, causal sorted unique indices, and tensor counts.

| Mode | Forward | Backward | Selected-forward calls | Dispatch path |
|---|---|---|---:|---|
| forced baseline | pass | pass | 1 | baseline |
| automatic | pass | pass | 1 | A1 |
| forced A1 | pass | pass | 1 | A1 |

Forced baseline never invoked A1. Automatic mode selected A1 only because the
input met every Phase 4B predicate condition. The dispatcher suite separately
rechecks all six eligible lengths, boundaries, unsupported shapes, malformed
inputs, duplicate fallback, and compile-cache invalidation.

The original blocked preflight trace remains preserved in the earlier raw
`preflight-{baseline,auto,a1}.json` files and in the compatibility workstream.
The successful reruns are the `post-compat-gates/preflight-*` records.

# Compatibility Test Results

## Summary

The minimal Triton 3.6 patch passes every required compatibility gate. No test
tolerance was changed.

| Gate | Result |
|---|---|
| Current Triton 3.6, unpatched direct helper | expected failure before TTIR |
| Current Triton 3.6, patched direct helper | pass, forward and backward |
| Independent oracle FP64 gradcheck | 2/2 pass |
| Independent analytical gradient test | pass exactly |
| Patched BF16/FP32 matrix | 30/30 seeded rows pass |
| Upstream mean-pooling tests | 80 passed, 176 deselected |
| Complete Phase 1 runner | completed with unchanged classifications |
| Phase 1 strict expected failures | 1 passed, 4 expected xfailed |
| Dispatcher suite | 32 passed |
| Forced baseline broad preflight | pass, baseline selected |
| Automatic broad preflight | pass, A1 selected |
| Forced A1 broad preflight | pass, A1 selected |

## Minimal Reproduction

Unpatched command:

```bash
TRITON_KERNEL_DUMP=1 TRITON_DUMP_PTXAS_LOG=1 \
TRITON_CACHE_DIR=$PWD/results/compatibility/minimal-reproducer/triton-cache \
TRITON_DUMP_DIR=$PWD/results/compatibility/minimal-reproducer/triton-dump \
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
/home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
results/compatibility/minimal-reproducer/repro_mean_pooling.py
```

Result: `CompilationError` at `T: tl.constexpr`; forward does not return and no
kernel IR is emitted. Full stdout/traceback is
`minimal-reproducer/stdout.txt`.

The same command using fresh `patched-triton-cache` and
`patched-triton-dump` directories passes. Forward and backward compile and
launch. The dump contains TTIR, TTGIR, LLVM IR, PTX, cubin, and SASS. The
ptxas reports zero spill loads/stores.

Declaration-only comparison:

- PyTorch 2.11 / Triton 3.6: expected `CompilationError`.
- Isolated PyTorch 2.8 / Triton 3.4: compiles, launches, output `[0.0]`.

## Independent Oracle

```bash
conda run -n research pytest -q compatibility/test_mean_pooling_reference.py -vv
```

Result: **3 passed**. This includes fixed/partial and variable-length FP64
gradchecks plus exact comparison with the analytical input gradient.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
conda run -n research python -m compatibility.run_mean_pooling_correctness \
--output results/compatibility/correctness.json
```

Result: **10 cases x 3 seeds pass**. The cases cover BF16/FP32, T=1 through
2048, full and partial chunks, chunk sizes 1/32/64, batch 1/2, H=1/2/4,
D=1/64/96/128/192, and fixed/variable sequence boundaries. Maximum output
relative RMSE is `9.945e-8`; maximum input-gradient relative RMSE is `0`.
Every output and gradient is finite.

## Upstream Pooling Tests

```bash
cd fla-native-sparse-attention/3rdparty/flash-linear-attention
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
/home/scdlds_abhikrana/miniconda3/envs/research/bin/pytest -q \
tests/ops/test_utils.py -k mean_pooling -ra
```

Result: **80 passed, 176 deselected**. The upstream matrix covers both BTHD and
BHTD public layouts, fixed and variable lengths, partial blocks, BF16, chunk
sizes 32/64, and multiple feature dimensions. Full output is saved in
`upstream-pooling-tests.log`.

## Phase 1 And Dispatcher Regression

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
conda run -n research python -m phase1.run_correctness \
--output-dir results/compatibility/phase1-regression
```

The runner completes over seeds 17/41/97 with unchanged classifications: two
supported/correct GQA16 non-duplicate cases, four unsupported small-GQA cases,
and two known duplicate-semantics failures. FP64/FP32 finite differences and
FP64 gradcheck pass.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
conda run -n research pytest -q phase1/test_expected_failures.py -rxX
```

Result: **1 passed, 4 expected xfailed**.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
conda run -n research pytest -q phase4/test_dispatcher.py -ra
```

Result: **32 passed**. The A1 predicate, duplicate fallback, forced modes,
compile-cache invalidation, gradient equivalence, and unsupported fallback are
unchanged.

## Broad Preflight

The unchanged Phase 4C reproducer was run in three fresh processes at the 2K
eligible paper shape:

| Override | Forward | Backward | Selected forward calls | Dispatch path |
|---|---|---|---:|---|
| baseline | pass | pass | 1 | baseline |
| auto | pass | pass | 1 | A1 |
| A1 | pass | pass | 1 | A1 |

Full JSON and process logs are `preflight-{baseline,auto,a1}.{json,log}`. This
confirms that the compatibility helper is common to all modes and does not
alter dispatch decisions.

## Preserved Components

The Phase 1 oracle, original/remediated A1, Track B, dispatcher, NSA autograd
integration, and upstream selected-attention kernels retain their recorded
hashes. Only `fla/ops/utils/pooling.py` changed in the helper submodule.

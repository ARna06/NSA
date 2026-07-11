# Final Phase 1 Report: Selected-Attention Backward

Implementation under test: unchanged FLA commit `bd67af5` on NVIDIA H100 NVL,
CUDA device 0. No Triton kernel was modified or optimized.

## Deliverables

- Formal oracle contract: `results/phase1/correctness-contract.md`
- Complete machine-readable matrix: `results/phase1/configuration-status.csv`
- Three-seed component rows: `results/phase1/correctness-seeds.csv`
- Full metrics and oracle checks: `results/phase1/correctness.json`
- Strict support-boundary tests: `phase1/test_expected_failures.py`
- Structured benchmark: `phase1/benchmark_selected_backward.py`
- Raw correctness, pytest, and benchmark logs: `results/phase1/*-raw.txt`

## Method

The independent oracle expands fixed block indices with PyTorch indexing, applies
a per-token causal mask, computes FP32 qK/softmax/attention for BF16 inputs, and
uses PyTorch autograd. Top-k indices and counts are non-differentiable. Results use
seeds 17, 41, and 97. Thresholds are 1.5% relative RMSE for O and 2.0% for each
gradient. Values below are the worst relative RMSE over the three seeds.

## Configuration and status matrix

| Configuration | Edge conditions | Classification | O | dQ | dK | dV |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| G1, D64/Dv64, B32, K4, uniform | partial | unsupported baseline | 0.00185 | 0.00310 | unsupported | unsupported |
| G2, D128/Dv96, B64, K8, local | partial, unsorted | unsupported baseline | 0.00232 | 0.00299 | unsupported | unsupported |
| G4, D192/Dv128, B32, K16, sink | partial | unsupported baseline | 0.00227 | 0.00295 | unsupported | unsupported |
| G8, D64/Dv128, B64, K4, uniform | partial, variable counts | unsupported baseline | 0.00190 | 0.00259 | unsupported | unsupported |
| G16, D128/Dv64, B32, K8, local | partial, variable, unsorted | supported/correct | 0.00215 | 0.00303 | 0.00340 | 0.00259 |
| G16, D192/Dv128, B64, K16, sink | partial, variable, unsorted | supported/correct | 0.00234 | 0.00289 | 0.00334 | 0.00267 |
| G16, D64/Dv64, B32, K8, uniform | partial, variable, unsorted, duplicate | incorrect | 0.00170 | 0.00271 | 0.47556 | 0.48625 |
| G16, D128/Dv128, B64, K16, sink | partial, unsorted, duplicate | incorrect | 0.00235 | 0.00292 | 0.49040 | 0.49408 |

The CSV includes T, Hq, Hkv, GQA ratio, Dqk, Dv, block size, top-k,
selection pattern, and every edge-condition flag. The seed CSV retains separate
O, dQ, dK, and dV relative-RMSE and maximum-absolute-error values for all runs.

## Edge-condition results

- Partial causal blocks: present in all eight configurations. O/dQ pass everywhere;
  full GQA16 non-duplicate backward passes.
- Variable block counts: pass full backward in both supported GQA16 configurations.
- Unsorted indices: pass full backward in supported non-duplicate B32 and B64 cases.
- Uniform/local/sink selection: covered. Supported GQA16 local and sink cases pass;
  uniform O/dQ passes at GQA1 and uniform full backward is benchmarked at GQA16.
- Duplicate blocks: O/dQ pass under ordered-multiset semantics, while dK/dV fail
  consistently across three seeds because the baseline boolean block mask removes
  occurrence multiplicity.

## Expected failures

Command:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n research pytest -q phase1/test_expected_failures.py -rxX
```

Result: 1 passed and 4 strict xfailed in 6.18 seconds. GQA group sizes 1, 2,
4, and 8 xfail specifically on the dK/dV Triton compilation boundary; GQA16
compiles and passes. Strict mode will turn an unexpected future compile success
into an XPASS failure until the support contract is intentionally updated.

## Oracle confirmation

- PyTorch FP64 `gradcheck` with `eps=1e-6`, `atol=1e-5`, `rtol=1e-3`: pass.
- FP64 central finite differences: dQ/dK/dV absolute errors at or below `3.86e-10`.
- FP32 central finite differences: dQ/dK/dV absolute errors at or below `1.79e-5`.
- The oracle never calls an FLA or Triton attention implementation.

## Benchmark behavior

Supported cases still report forward, preprocessing, dQ, dK/dV, total backward,
peak allocation/reservation, median, p80, p95, min, max, and raw post-warm-up
samples. The paper target results remain:

| T | Fwd median | Bwd median | Bwd p95 | dQ median | dK/dV median | Prep median | Peak allocated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | 4.061 ms | 19.597 ms | 20.272 ms | 6.959 ms | 12.187 ms | 0.722 ms | 996.3 MiB |
| 16K | 8.262 ms | 40.022 ms | 41.429 ms | 14.220 ms | 24.816 ms | 1.418 ms | 2000.5 MiB |
| 32K | 16.703 ms | 92.259 ms | 95.609 ms | 28.864 ms | 63.366 ms | 2.819 ms | 4033.0 MiB |
| 64K | 34.352 ms | 271.734 ms | 272.261 ms | 59.700 ms | 206.249 ms | 5.653 ms | 8194.0 MiB |

For an unsupported GQA4 2K case, the harness exits normally with
`unsupported_by_baseline`: forward 0.582 ms, preprocessing 0.136 ms, and dQ
0.781 ms median are reported; dK/dV and total backward are explicitly unsupported.
Memory is labeled with the partial scope `forward+preprocessing+dq`.

## Final classification

### Supported and correct

- O and dQ for GQA ratios 1, 2, 4, 8, and 16 across the listed dimensions.
- Complete O/dQ/dK/dV for non-duplicate GQA16 B32/K8 and B64/K16 cases,
  including partial blocks, variable counts, unsorted indices, and skew.
- Paper-oriented GQA16 target benchmark at 8K, 16K, 32K, and 64K.

### Unsupported by baseline

- dK, dV, and therefore total backward for GQA ratios 1, 2, 4, and 8.
- Cause: the dK/dV `tl.dot` reduction dimension is below Triton's minimum 16.

### Incorrect

- dK and dV when an active block ID is duplicated under the ordered-multiset
  contract. O and dQ remain correct for the same inputs.

### Untested

- Variable-length packed inputs using `cu_seqlens` and head-first layout.
- Batch sizes greater than one and multi-GPU execution.
- FP16, FP8, TF32, and FP32 Triton kernel inputs; only BF16 kernel inputs were validated.
- Dqk/Dv values outside the enumerated matrix, scalar integer `block_counts`,
  zero active blocks, malformed positive out-of-range indices, and top-k values
  other than 4, 8, and 16.
- Composite compressed/sliding NSA paths and gradients through selection, which
  are outside the fixed-index selected-backward contract.

Phase 1 is closed. Kernel changes and optimization remain out of scope.

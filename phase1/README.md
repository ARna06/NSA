# Selected-Attention Backward Harness

This harness targets only the fixed-index selected-attention forward/backward
path in FLA. It does not call top-k selection, compressed attention, sliding
attention, or the composite `parallel_nsa` API.

## Correctness contract

- `block_indices` and `block_counts` are non-differentiable inputs.
- The active prefix selected by `block_counts` is used even when indices are unsorted.
- Each block expands to `block_size` consecutive token positions.
- Causality is applied per token, including partial current blocks.
- Invalid (`-1`), future-block, and beyond-sequence token positions are masked.
- GQA maps each contiguous group of Hq/Hkv query heads to one KV head.
- BF16 kernel inputs are compared with an independent FP32 PyTorch reference.
- Duplicate block IDs have ordered-multiset semantics: their tokens occur again
  in the softmax domain, and dK/dV contributions accumulate for every occurrence.
- Output, dQ, dK, and dV are evaluated independently using relative RMSE.

The reference is implemented with PyTorch indexing/gather, masked softmax, and
attention contractions. It never calls an FLA/Triton attention kernel.

## Commands

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n research python -m phase1.run_correctness
CUDA_VISIBLE_DEVICES=0 conda run -n research pytest -q phase1/test_expected_failures.py -rxX
CUDA_VISIBLE_DEVICES=0 conda run -n research python -m phase1.benchmark_selected_backward --suite all
```

The benchmark times the unchanged FLA selected kernels after warm-up. Stage
timings use direct launches of the existing dQ and dK/dV kernels. Preprocessing
includes both delta calculation and selected-block mask construction. Peak memory
is measured across one forward plus total backward execution.

For GQA groups below 16, the benchmark returns `unsupported_by_baseline`, reports
forward/preprocessing/dQ timings, and leaves dK/dV and total backward explicitly
unsupported instead of attempting a known-invalid launch.

# Phase 5A Chunking Equivalence

## Result

**PASS.** The new query-chunked oracle agrees with the unchanged Phase 1
ordinary-PyTorch oracle, and its results do not materially depend on query
chunk size.

Command:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/pytest -q \
  phase5/test_chunked_oracle.py -vv
```

Result: **7 passed**. The tests cover oracle independence, chunk sizes 1, 7,
19, and 128 versus the original oracle, chunk sizes 3/11/64 against each
other, and a separate two-KV-head case.

## Mathematical Independence

`phase5/chunked_oracle.py` imports only Python standard-library modules and
PyTorch. An AST-based test rejects imports or calls containing Triton, FLA,
A1/Phase 3, FSA, Phase 4, or dispatcher references.

The oracle uses only:

- PyTorch advanced indexing to gather selected K/V tokens;
- tensor-built active, range, and exact causal masks;
- FP32 q/k/v, logits, softmax, outputs, loss contraction, and gradients;
- `torch.einsum` for qK and pV matrix products;
- PyTorch autograd for dQ, dK, and dV.

Block indices and counts are fixed non-differentiable integer inputs.

## Chunked Backward Contract

For every independent query-position chunk, the oracle:

1. creates a fresh FP32 leaf for only that q slice;
2. gathers the K/V tokens from every active selected block;
3. applies active-slot, nonnegative, in-range, and token-level causal masks;
4. computes FP32 logits, softmax, and selected-attention output;
5. contracts the output with the fixed FP32 dO slice and calls backward;
6. stores the detached O and dQ slices;
7. leaves the shared full-length FP32 K/V leaf gradients accumulated;
8. releases every chunk-local graph tensor before the next chunk.

dK and dV gradients are initialized only before the first chunk. Complete O,
dQ, dK, and dV are returned after the final chunk.

## Original-Oracle Equivalence

The equivalence shape is B1, T73, Hq4/Hkv1, Dqk8/Dv6, block size 16,
top-k 4, variable counts, unsorted unique sink selection, and a partial final
block. All calculations are FP32.

| Query chunk | Chunks | Maximum component relative L2/RMSE vs original | Maximum absolute error vs original |
|---:|---:|---:|---:|
| 1 | 73 | 1.90e-7 | 1.07e-6 |
| 7 | 11 | 2.17e-7 | 9.54e-7 |
| 19 | 4 | 1.97e-7 | 7.15e-7 |
| 128 | 1 | 2.31e-7 | 9.54e-7 |

The maximum relative error is over O, dQ, dK, and dV. Every NaN/Inf count is
zero.

## Chunk-Size Independence

Using chunk size 1 as the accumulation-order reference, chunk sizes 7, 19,
and 128 differ by at most:

- relative L2/RMSE: `2.07e-7`;
- maximum absolute error: `1.19e-6`;
- no NaN or Inf values.

The small differences are normal FP32 reduction-order effects and are more
than four orders of magnitude below the unchanged Phase 1 thresholds.

The separate B1, T37, Hq8/Hkv2 multi-KV-head case also matches the original
oracle for O, dQ, dK, and dV at `rtol=2e-5`, `atol=2e-5`.

Full test output is in `results/phase5/chunking-equivalence-test.log`.


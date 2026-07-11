# Fixed-Index Selected-Attention Correctness Contract

## Inputs and mapping

- `q`: `[B, T, Hq, Dqk]`; `k`: `[B, T, Hkv, Dqk]`; `v`: `[B, T, Hkv, Dv]`.
- `Hq` must be divisible by `Hkv`. Each contiguous group of `Hq/Hkv`
  query heads maps to one KV head.
- `block_indices`: non-differentiable `int64` tensor `[B, T, Hkv, topk]`.
- `block_counts`: non-differentiable active-prefix length `[B, T, Hkv]`.
- No gradient is defined through selection, index order, or block count.

## Mathematical semantics

For a query `(b, t, hq)`, use the active index prefix for its mapped KV head.
Each block ID expands to `block_size` consecutive token positions. Mask invalid
IDs, positions outside the sequence, and positions greater than `t`. Apply the
scale to q, compute qK in FP32 for BF16 validation, apply masked softmax across
all remaining selected token occurrences, and multiply by V.

Partial current blocks are causal at token granularity, not block granularity.
Index order does not affect the result except through duplicate occurrences.

## Duplicate semantics

For active slots `s = 0..block_count-1` and offsets
`r = 0..block_size-1`, define an occurrence `(s, r)` with source token
`p(s,r) = block_indices[s] * block_size + r`. Keep the occurrence exactly when
the block ID is nonnegative and `0 <= p(s,r) <= query_position < T`.

The softmax domain is the ordered list of retained occurrences, not the set of
unique source token positions:

```text
score[s,r] = scale * dot(q, k[p(s,r)])
prob[s,r]  = exp(score[s,r]) / sum_(u,w) exp(score[u,w])
O          = sum_(s,r) prob[s,r] * v[p(s,r)]
```

If two active slots contain the same block ID, their occurrences remain distinct
in the softmax denominator and output sum even though they address the same K/V
rows. Backward uses scatter-add by source position, so dK and dV receive the sum
of contributions from every occurrence. Reordering active slots is mathematically
invariant; moving an index across the `block_count` prefix boundary is not.

The reference implements these ordered-multiset semantics directly with PyTorch
indexing, and gather autograd performs the required accumulation.

The current FLA forward and dQ paths follow this contract. Its dK/dV path converts
selection to a boolean block mask, loses multiplicity, and does not satisfy this
contract for duplicate blocks.

## Validation

- BF16 Triton results are compared independently to FP32 PyTorch reference output
  and autograd dQ, dK, and dV.
- Pass thresholds use relative RMSE: output 1.5%; each gradient 2.0%.
- FP64 and FP32 central finite differences validate one q, k, and v element on a
  tiny fixed-index reference case.
- GQA ratios 1, 2, 4, 8, and 16; Dqk 64/128/192; block sizes 32/64; top-k
  4/8/16; all selection skews; partial blocks; variable counts; unsorted indices;
  and duplicates are represented in the matrix.

The current FLA dK/dV kernel is unsupported for GQA group sizes below 16 because
its Triton dot reduction dimension must be at least 16. Forward and dQ remain
validated for ratios 1, 2, 4, and 8.

# Phase G4-1 Independent Correctness Specification

## Classification

**GQA4_ORACLE_READY**

The unchanged Phase 1 oracle supports GQA4, agrees with an independently
structured scalar PyTorch formulation for O, dQ, dK, and dV, and completes the
exact `T=193` shape for which unchanged Triton dK/dV compilation fails.

## Isolation and frozen reference

- Portable reference commit:
  `6bf967542a5228e40611f73e3e65ba063fdd8083`.
- GQA4 branch: `gqa4/g4-1-correctness`.
- Separate worktree: `/tmp/nsa-gqa4-g4-0`.
- Phase 1 oracle SHA-256:
  `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a`.
- G4-1 harness SHA-256:
  `7c8547b76a47a509dfeca166dcd2b1352b1991aedb1d7e0746f2c6129dbef239`.
- No A1, dispatcher, upstream FLA/NSA kernel, Track B, Phase 1 oracle, or
  correctness threshold was changed.
- Tests ran on physical GPU 1, an NVIDIA H100 NVL SM90. It appeared as
  `cuda:0` inside the process through `CUDA_VISIBLE_DEVICES=1`; physical GPU 0
  was occupied by an unrelated process.
- Protected NVIDIA performance counters were not used.

## Mathematical definition

Inputs have layouts `Q[B,T,Hq,Dqk]`, `K[B,T,Hkv,Dqk]`, and
`V[B,T,Hkv,Dv]`. For GQA4, `Hq=4*Hkv` and the mapping is:

| Query heads | KV head |
|---|---:|
| 0, 1, 2, 3 | 0 |
| 4, 5, 6, 7 | 1 |
| 8, 9, 10, 11 | 2 |
| 12, 13, 14, 15 | 3 |

Equivalently, `kv_head = query_head // 4`; KV head `h` owns the contiguous
query-head group `[4h,4h+4)`.

For each query position, the active prefix of its selected-block row is
traversed in stored order. Each block expands to token positions
`block*BS + [0,BS)`. Negative, out-of-range, and future positions are masked.
FP32 logits and softmax are computed over every remaining token occurrence,
then multiplied by V. Indices and block counts are non-differentiable.

The Phase 1 oracle already implements this definition using gather/indexing,
with `group_size=Hq//Hkv`; no oracle edit was needed.

## Independent formulation

The G4-1 scalar formulation is in `gqa4/g4_1_correctness.py` on the GQA4
branch. It intentionally does not mirror Triton tiles:

1. Loop over batch, query position, and each individual query head.
2. Map the query head to a KV head with integer division by four.
3. Loop over selected-block slots and block tokens in stored order.
4. Append every causally valid K/V token occurrence to ordinary PyTorch lists.
5. Compute each scalar logit with elementwise multiply and `sum`, apply
   ordinary `torch.softmax`, and form O with scalar-weighted V sums.
6. Obtain dQ, dK, and dV independently through PyTorch autograd and a fixed
   upstream dO.

It calls no FLA attention, Triton kernel, A1, dispatcher, or FSA operation for
the oracle-to-oracle comparison. The unchanged Triton path is invoked only in
a separate baseline O/dQ check and in the isolated expected-failure run.

## Fixed thresholds

The pass criterion is unchanged from Phase 1:

| Component | Relative RMSE limit |
|---|---:|
| O | 0.015 |
| dQ | 0.020 |
| dK | 0.020 |
| dV | 0.020 |

Maximum elementwise relative error is recorded but is not a Phase 1 pass
criterion because values near zero make it unbounded and unstable. No
tolerance was selected or loosened after observing GQA4 results.

## Coverage

The matrix contains eight cases and fourteen seeded runs:

- diagnostic `T=9`, small features, three seeds;
- full-feature `T=33`, three seeds;
- exact block boundary `T=64`;
- partial block `T=65` with unsorted indices;
- `T=99` sink-heavy selection with variable counts and unsorted indices;
- `T=131` partial block with variable counts;
- exact failure shape `T=193`, `Hq=16`, `Hkv=4`, `Dqk=192`, `Dv=128`,
  `BS=64`, `topk=16`, sink-heavy, variable counts, and unsorted indices;
- ordered-multiset duplicate diagnostic at `T=9`, three seeds.

Seeds are 17, 41, and 97. All non-diagnostic production cases use BF16 input
generation followed by FP32 oracle computation. Every case records complete O,
dQ, dK, and dV metrics, tensor norms, NaN/Inf counts, and the coordinate of
maximum absolute error. Complete parameters are in `g4-1-cases.json`.

## Results

All fourteen runs passed all four components against the independent scalar
formulation:

| Component | Max absolute error | Max elementwise relative error | Max relative RMSE | Limit |
|---|---:|---:|---:|---:|
| O | 8.345e-7 | 5.769e-2 | 1.799e-7 | 1.5e-2 |
| dQ | 9.537e-7 | 1.330e-1 | 2.496e-7 | 2.0e-2 |
| dK | 2.146e-6 | 6.706e-2 | 3.804e-7 | 2.0e-2 |
| dV | 2.861e-6 | 1.267e-1 | 3.139e-7 | 2.0e-2 |

The large maximum relative values occur at reference values close to zero;
the absolute, relative-RMSE, norm, and worst-coordinate fields allow those
points to be audited directly.

For full-feature non-duplicate cases, unchanged baseline forward and dQ also
passed against the oracle. Worst relative RMSE was 0.2289% for O and 0.2962%
for dQ. Their Phase 1 limits are 1.5% and 2.0%.

The exact `T=193` Phase 1 oracle completed in 0.574 seconds and the deliberately
scalar cross-check completed in 77.852 seconds. Both produced complete finite
O, dQ, dK, and dV.

## GQA accumulation invariant

A separate float64 diagnostic computes the joint dK/dV gradient from all four
query heads and compares it with the sum of four backward calls, each exposing
one query head's dO. Joint and decomposed dK/dV agree within `1e-12`; this
explicitly verifies that four query heads contribute to their shared KV head.

## Duplicate ordered-multiset contract

Duplicate selected blocks are not deduplicated by the oracle. If the active
row is `[b0,b1,b0]`, its softmax domain is the ordered token sequence
`tokens(b0), tokens(b1), tokens(b0)`, after causal masking. Both copies of
`b0` participate, and autograd accumulates dK/dV from both occurrences.

Three duplicate seeds passed the scalar cross-check for O, dQ, dK, and dV.
Duplicates remain outside the proposed fast-path contract and are marked
`fallback` in `g4-1-cases.json`. This phase does not require or authorize a
duplicate-capable optimized kernel.

## High-precision validation

The GQA4 Phase 1 oracle passed PyTorch float64 gradcheck. Independent central
differences use the scalar formulation for perturbed losses and compare to
Phase 1 autograd gradients:

| Gradient | Absolute error | Tolerance |
|---|---:|---:|
| dQ | 6.06e-12 | 2.0e-5 |
| dK | 6.91e-11 | 2.0e-5 |
| dV | 1.61e-11 | 2.0e-5 |

## Unchanged baseline limitation

The exact `T=193` target was rerun independently against the unchanged
baseline. Forward and delta/block-mask preprocessing completed. dK/dV then
failed during Triton compilation, before launch, at:

```text
b_dv += tl.dot(b_p.to(b_do.dtype), b_do)
Input shapes should have M >= 1, N >= 1 and K >= 16
```

The operands are `[BS,G] @ [G,BV] = [64,4] @ [4,128]`. The complete command,
traceback, source excerpt, shapes, and exit status 1 are in
`g4-1-baseline-failure.log`. The independent oracle's successful exact-shape
run proves that this is a Triton implementation limitation rather than an
unresolved mathematical specification.

## Phase G4-2A gate

Any GQA4 prototype must compare O, dQ, dK, and dV against the unchanged Phase
1 oracle using this matrix and thresholds. The scalar formulation remains an
independent diagnostic. Unique active block IDs are the fast-path contract;
duplicates must dispatch to the unchanged fallback. No optimized kernel was
implemented or modified in G4-1.

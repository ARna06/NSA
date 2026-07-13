# Phase G4-2A Correctness and Resource Verification

## Classification

**GQA4_CORRECT**

The dedicated GQA4 specialization compiles and passes the fixed correctness
matrix without changing GQA16 behavior. This phase makes no performance claim
and does not enable automatic dispatch.

## Implementation

The new module is `gqa4/implementation.py` on branch
`gqa4/g4-1-correctness`. It is separately selected with the development flag
`gqa4_padded_reduction` and is restricted to:

- H100 SM90, batch 1;
- BF16 Q/K/V/O/dO and established FP32 accumulators;
- `Hq=16`, `Hkv=4`, GQA4;
- `Dqk=192`, `Dv=128`;
- block size 32 or 64 and top-k 4, 8, or 16;
- causal fixed indices with unique active valid block IDs.

The specialization reuses unchanged forward, delta preprocessing, upstream
dQ, and deterministic A1 reverse-map construction. Only dK/dV has a new,
separately named Triton kernel.

## Padding safety

The kernel has compile-time `G=4` and `GP=16`. It does not replicate any real
lane.

For each padded lane 4 through 15:

1. Pointer arithmetic substitutes lane zero, so the pointer itself remains
   within the current KV head's four-query-head group.
2. Q and dO loads have a false lane mask and `other=0.0`; no inactive lane
   performs a memory transaction or receives loaded data.
3. LSE loads have the same false mask and `other=+inf`; delta uses
   `other=0.0`.
4. Therefore padded Q and dO are zero, `exp(score-inf)=0`, and P is also
   explicitly overwritten with zero for inactive lanes.
5. dV receives `P*dO=0`. dP is zero because dO is zero; dS is explicitly
   masked to zero; dK receives `dS*Q=0`.

dK and dV accumulators are FP32. Logical gradient outputs retain BF16, matching
the established prototype contract. Padding creates no global workspace.

## Correctness matrix

Every G4-1 case was rerun. The fixed target cases use unchanged Phase 1 FP32
oracle values versus unchanged forward plus the dedicated GQA4 backward.
Small diagnostic shapes outside the fixed specialization contract rerun the
Phase 1 versus scalar PyTorch comparison. Duplicate diagnostics remain
fallback cases.

The matrix contains 18 seeded runs. `T=33`, `T=99`, and `T=193` each use
seeds 17, 41, and 97. It covers:

- exact and partial causal blocks (`T=64`, 65, 99, 131, and 193);
- sorted and unsorted indices;
- fixed and variable counts;
- uniform, local, and sink-heavy selection;
- top-k 4, 8, and 16;
- block sizes 32 and 64.

All O, dQ, dK, and dV comparisons passed:

| Component | Worst relative RMSE | Frozen threshold |
|---|---:|---:|
| O | 0.2365% | 1.5% |
| dQ | 0.2962% | 2.0% |
| dK | 0.3365% | 2.0% |
| dV | 0.2658% | 2.0% |

The JSON and CSV record max absolute error, max relative error, relative RMSE,
relative L2 error, reference/actual norms, worst-error coordinates, and
NaN/Inf counts for every component. All NaN/Inf counts are zero.

## Duplicate disposition

The G4-1 ordered-multiset oracle tests continue to pass, but duplicates remain
outside the fast-path contract. A full-dimension duplicate input was submitted
to the explicit GQA4 entry point and rejected before reverse-map construction
with:

```text
GQA4 prototype requires unique active valid block IDs; duplicates must use fallback
```

Automatic GQA4 dispatch does not exist in this phase. A future dispatcher must
route duplicate rows to unchanged FLA rather than this specialization.

## Resource verification

Memory measurements exclude compilation: compile warm-up, synchronization,
warm-output release, cache release, and peak-stat reset precede each measured
iteration. Each length has three identical post-warm-up measurements.

| Length | Explicit reverse-map bytes | Peak allocated increment | Peak reserved increment |
|---:|---:|---:|---:|
| 33 | 592 | 547,328 | 0 |
| 99 | 3,188 | 1,639,424 | 2,097,152 |
| 193 | 6,020 | 3,194,368 | 2,097,152 |

Peak measurements include forward, reverse-map construction, delta, dQ,
dK/dV, and live outputs. Explicit workspace is defined separately as
reverse-map offsets plus query IDs. Padding workspace is zero bytes.

Every result tensor was finite and every case synchronized successfully.
Neither `compute-sanitizer` nor `cuda-memcheck` is installed, so no sanitizer
claim is made; the available check is absence of launch/runtime errors through
explicit CUDA synchronization across the complete matrix.

## Scope boundary

- No automatic dispatch was added.
- No timing or speedup claim was evaluated.
- No GQA16 arithmetic, launch configuration, workspace, or eligibility changed.
- No independent oracle or tolerance changed.
- No duplicate fast-path support was added.
- No broad exception fallback exists.

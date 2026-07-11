# Independent Phase 3 Verification

## Classification

**PROMISING BUT INCOMPLETE**

There is no correctness failure. A1 confirms the compact reverse-map hypothesis,
and Track B removes the GQA1/2/4/8 compilation barrier. Phase 3 is not SUCCESS:
A1 fails its pre-fixed 64K workspace ceiling, Track B loses to the strongest
valid small-GQA public baseline on seven of eight common shapes, and unavailable
NCU counters leave required achieved-occupancy and tensor-utilization evidence
open.

## 1. Git And Implementation Scope

The nested FLA checkout is clean at
`bd67af59b90afa34b25f61d2922e612d10dba3bd`; its production
`native_sparse_attention` diff is empty. The original forward, dQ, GQA16 dK/dV,
and public dispatcher remain unchanged and callable.

Phase 3 implementation scope is isolated to:

- `phase3/a1/implementation.py`: deterministic compact reverse map and an
  alternate KV-owned GQA16 dK/dV kernel.
- `phase3/track_b/implementation.py`: the same compact map plus a separately
  named dK/dV kernel padded to 16 GQA lanes.
- Phase 3 tests, correctness/benchmark harnesses, profiler targets, analyzers,
  and summarizers.

FSA is commit `7ff144f` plus its previously documented one-line `lse_ptrs`
compatibility patch. No implementation code was changed during verification.

Limitation: the outer repository leaves all research sources untracked, so
there is no commit-based Phase 3 diff. Current source hashes are recorded, but
this is weaker provenance than a committed experimental branch.

## 2. Oracle Integrity

Every Phase 1 source hash matches the pre-Phase-3 hash inventory. In particular:

- `selected_attention_reference.py` SHA-256 remains
  `bebc9b2e...e0e16a`.
- `correctness-contract.md` SHA-256 remains `31d91826...e6b540`.
- Thresholds remain O 1.5%, dQ/dK/dV 2.0%.

The independent PyTorch oracle was neither edited nor weakened.

## 3-5. Regression, Accuracy, And Edge Cases

Fresh verification outputs were written outside the repository under `/tmp`.

| Rerun | Result |
|---|---|
| Full Phase 1 correctness | pass |
| Combined Phase 3/expected-failure pytest | 19 passed, 4 xfailed |
| A1 three-seed matrix | 36/36 pass |
| Track B three-seed matrix | 48/48 pass |
| FSA exact-top-k 16 oracle gate | 12/12 pass |

Independent maximum relative RMSE:

| Track | O | dQ | dK | dV |
|---|---:|---:|---:|---:|
| A1 | 0.235% | 0.289% | 0.335% | 0.267% |
| Track B | 0.232% | 0.315% | 0.344% | 0.266% |

Coverage includes seeds 17/41/97, partial causal blocks, fixed/variable counts,
sorted/unsorted unique IDs, uniform/local/sink patterns, GQA1/2/4/8, and GQA16
controls. Duplicate behavior remains explicitly outside performance and its
expected-failure/rejection tests remain intact.

Unsupported scope is explicit: A1 is the exact paper GQA16 contract; Track B is
an explicit GQA1/2/4/8 development path; neither adds automatic dispatch,
duplicate repair, or variable-length batch support.

## 6. Independent Timing

A1 baseline and prototype use identical tensors, selections, seeds, CUDA-event
methodology, three rounds, three warmups, and seven post-warmup samples per
round. Independent 32K medians reproduce the evidence:

| Pattern | Unchanged FLA | A1 | Improvement |
|---|---:|---:|---:|
| uniform | 91.669 ms | 46.986 ms | 48.7% |
| local | 97.056 ms | 45.246 ms | 53.4% |
| sink | 165.857 ms | 83.256 ms | 49.8% |

Track B independently reproduces near-constant 32K device totals: 26.326,
26.662, 26.958, and 27.655 ms for GQA1/2/4/8. This is the predicted consequence
of always computing 16 padded lanes.

The FSA comparison was also rerun for representative common shapes after its
exact-top-k 16 oracle gate. Including preprocessing, FSA measures 5.310 ms at
32K GQA1, 11.766 ms at 8K GQA8, and 24.064 ms at 32K GQA8. Track B remains
faster only at 8K GQA8; it loses every tested 32K ratio.

Methodology limitation: Track B uses an integrated synchronized wall-time total,
whereas FSA total adds separately measured preprocessing and native-backward
medians. Both charge the required work, but this is not one identical timing
implementation or one integrated FSA latency distribution.

## 7-8. Preprocessing, Workspace, Samples, Variance

Both Phase 3 totals include reverse-map construction, delta, dQ, dK/dV,
allocations, and extent-one reductions. FSA is charged reverse preprocessing.
Persistent and transient workspace, peak allocated memory, and peak reserved
memory are present in raw JSON.

A1 persistent map storage remains under 64 MiB, but the pre-fixed total peak
criterion fails at 64K:

- Required: at most 3,088 MiB incremental.
- Measured: 3,104.02 MiB incremental.
- Miss: 16.02 MiB.

Track B uses less peak workspace than FSA on every common measured shape.

Each Phase 3 stage has 21 raw post-warmup samples. Recorded maximum A1 total CV
is 3.17%; independent 8K/32K A1 maximum is 0.94%. Independent Track B wall-time
CV is at most 1.36%. Round medians are stable and preserve every reported
direction.

## 9. Nsight Evidence

Six raw Nsys reports are readable: A1 32K/64K uniform/sink and Track B 32K
GQA1/GQA8.

A1 evidence matches its predicted changes:

- Dense reverse-mask fill/scatter launches disappear.
- Compact-map integer/sort launches appear.
- dK/dV duration falls materially.
- dQ remains approximately unchanged.
- Uniform total scaling approaches linear.

Track B evidence also matches its mechanism:

- The padded kernel launches for both GQA1 and GQA8.
- Kernel duration is nearly flat: about 11.04 versus 11.49 ms at 32K.
- Static resources are 252-253 registers/thread and 57,600 B dynamic shared.

NCU fails with `ERR_NVGPUCTRPERM`. Consequently achieved occupancy,
tensor-core utilization, eligible/issued warps, DRAM/L2 behavior, and stall
reasons are not measured. Static launch resources or `tl.dot` presence are not
accepted as substitutes.

## 10. Strongest Public Baselines

For the exact unequal-D uniform paper shape, unchanged public FLA remains the
strongest valid specialized baseline; A1 exceeds the 10% latency target. Flex
is valid but much slower on uniform paper shapes. Phase 3 did not independently
repeat an exact-top-k 16 Flex gate, which remains a comparison limitation.

For small GQA equal-D shapes, FSA is the strongest valid baseline. Its exact
top-k 16 O/dQ/dK/dV gate passes over three seeds. Track B loses seven of eight
common shapes and is 2.60-4.91x slower on the GQA1 cases. Thus Track B is a
valid compile-enablement prototype, not the winning performance baseline.

## 11. Unsupported And Regressed Configurations

- A1: duplicates and GQA below 16 remain unsupported; 64K workspace exceeds
  its fixed criterion.
- Track B: no public dispatch; unchanged FLA still xfails below GQA16;
  performance regresses against FSA except 8K GQA8.
- FSA: unequal Dqk/Dv remains unsupported and no substitute dimensions are
  reported.
- Neither track claims correctness or performance outside its tested contract.

No GQA16 numerical or behavioral regression was found.

## 12. Pre-Fixed Criteria

A1 criteria were fixed in `results/phase2/design-decision.md` before Phase 3
source or results. File chronology and content establish numerical thresholds,
10% latency targets, adjacent-regression limits, stability rules, preprocessing
accounting, and the 3,088 MiB workspace ceiling. The workspace miss was not
relaxed after results.

Track B correctness, GQA16 regression, accounting, and honest-public-baseline
requirements were fixed before implementation results. No quantitative
performance threshold versus FSA was fixed, so its compile/correctness success
cannot be upgraded post hoc to performance SUCCESS. The report appropriately
records a no-go performance decision.

## Final Assessment

| Track | Verified assessment |
|---|---|
| A1 | Correct and substantially faster; incomplete because its fixed 64K workspace gate fails |
| Track B | Correct compile enablement; incomplete/no-go as a performance path because FSA wins seven of eight common shapes |

Phase 3 provides strong, reproducible research evidence but does not satisfy
all design-decision and strongest-baseline criteria. Therefore the independent
classification is **PROMISING BUT INCOMPLETE**.

No second optimization was started.

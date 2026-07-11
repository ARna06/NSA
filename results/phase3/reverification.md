# Phase 3 Reverification

## Classification

**SUCCESS**

The remediated A1 path passes the pre-fixed correctness, workspace, latency,
strongest-baseline, and three-run reproducibility criteria. Protected NVIDIA
performance counters remain unavailable; achieved occupancy and tensor-core
utilization are explicitly unmeasured and are not part of this decision.

No implementation code was modified during this reverification.

## 1. Track B Freeze

**PASS.** Track B remains an explicit development path requiring
`development_flag="track_b_padded_gqa"`. It is not imported or selected by the
unchanged FLA dispatcher, and A1 remediation does not import it.

The implementation and test hashes still match the recorded negative result:

- `phase3/track_b/implementation.py`:
  `788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee`
- `phase3/track_b/test_track_b.py`:
  `a7ee2156244be23196514a9473d16e0b98df747cea7b669d681b7c7e24026917`

FSA remains faster on seven of eight common Track B configurations. No
post-hoc dispatch for the sole 8K GQA8 win was added.

## 2. FSA Reproducibility

**PASS.** FSA remains at upstream commit
`7ff144fd7ff485dc4220d439f31cc1708b64fef3` plus the documented one-line
`lse_ptrs` Triton compatibility patch. It runs in the unchanged isolated
`nsa-phase2c-fsa` environment with PyTorch 2.8.0 and Triton 3.4.0.

The fresh exact-top-k 16 oracle gate passes 12/12 GQA1/2/4/8 rows. Its output
SHA-256 exactly matches the recorded gate:
`0c6e59b2dad7538e1f01b13f3fce45058323c0af89f5060421f5b2da536f83e1`.

Fresh timing spot checks use the same shapes and include reverse preprocessing:

| Shape | Recorded | Fresh | Difference |
|---|---:|---:|---:|
| 8K GQA1 equal-D | 3.222 ms | 3.251 ms | +0.88% |
| 32K GQA8 equal-D | 24.160 ms | 23.953 ms | -0.86% |

The Track B versus FSA conclusion is reproducible.

## 3. Protected Source Integrity

**PASS.** The independent oracle remains SHA-256
`bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a`.
The Phase 1 contract remains
`31d91826b49db248e99b542f91d3e432d45aaddcbeca987f39445b9a34e6b540`.

The original A1 implementation remains
`2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240`.
The nested FLA checkout is clean at
`bd67af59b90afa34b25f61d2922e612d10dba3bd`; its production kernel diff is
empty.

## 4. Correctness

**PASS.** The final approved-shape rerun reports:

- Full unchanged Phase 1 runner completed.
- Phase 1 GQA16 non-duplicate cases pass over seeds 17, 41, and 97.
- Remediated A1 matrix: 36/36 pass.
- NaN/Inf checks: pass.
- Focused pytest: 17 passed, 4 expected xfailed.
- Duplicate behavior remains outside the A1 contract.

Maximum A1 relative RMSE:

| O | dQ | dK | dV |
|---:|---:|---:|---:|
| 0.235% | 0.289% | 0.335% | 0.267% |

These remain below the fixed O 1.5% and gradient 2.0% thresholds.

## 5. Workspace Definition And Ceiling

**PASS.** The Phase 2 design decision remains SHA-256
`73a60974833371be24b17457b0756711ee2062dbe14203382e256564c40483e7`.
The criterion remains post-compilation peak incremental
`torch.cuda.memory_allocated()` above persistent input/forward state. Reserved
memory is reported separately and is not substituted. The ceiling remains
3,088 MiB (`3,238,002,688` bytes).

Fresh strict-protocol measurements:

| Path | Run 1 | Run 2 | Run 3 | Result |
|---|---:|---:|---:|---|
| unchanged FLA | 3,238,002,688 | 3,238,002,688 | 3,238,002,688 | pass |
| original A1 | 3,254,673,920 | 3,254,673,920 | 3,254,673,920 | fail as recorded |
| deferred-map A1 | 3,238,002,688 | 3,238,002,688 | 3,238,002,688 | **pass** |

The workspace hypothesis is reproduced exactly over three runs.

## 6. Post-Remediation Performance

**PASS.** Three independent processes each use three warmups and ten
synchronized CUDA-event samples per case. Compilation is excluded. Total A1
time includes reverse-map construction, delta, dQ, dK/dV, allocations, and
reductions.

Uniform fixed sorted unique-index medians:

| T | FLA runs (ms) | A1 runs (ms) | Median improvement | Original A1 | Regression |
|---:|---|---|---:|---:|---:|
| 8K | 19.854, 19.824, 19.787 | 13.800, 13.641, 13.665 | 31.1% | 13.792 | -0.92% |
| 16K | 40.227, 40.001, 39.663 | 24.852, 24.581, 24.593 | 38.5% | 25.019 | -1.70% |
| 32K | 91.879, 91.920, 92.561 | 46.991, 46.400, 46.762 | 49.1% | 47.039 | -0.59% |
| 64K | 272.051, 270.965, 270.263 | 92.140, 91.933, 91.536 | 66.1% | 91.769 | +0.18% |

Every individual run passes the pre-fixed thresholds:

- 32K A1 <=82.066 ms: pass.
- 64K A1 <=244.702 ms: pass.
- 16K adjacent control <=41.846 ms: pass.
- At least 10% improvement at both target lengths: pass in every run.
- No regression greater than 5% versus original A1: pass at every length.

Uniform A1 sample CV is 0.26-0.99%. Local and sink controls also preserve the
improvement direction in all three processes. The dQ path is unchanged; fresh
dQ medians remain consistent with the prior baseline and the Nsight trace shows
identical baseline/A1 dQ launch resources and duration.

## 7. Strongest Valid Baseline

**PASS.** For GQA16 Dqk192/Dv128 uniform paper shapes, unchanged FLA remains
the strongest valid specialized public baseline. FSA explicitly rejects
Dqk != Dv. The correct Flex comparator is 969.187 ms at 32K and 3843.133 ms at
64K, versus FLA's recorded 91.184 and 271.891 ms. No substituted dimensions
are used.

A1 beats freshly measured FLA by 49.1% at 32K and 66.1% at 64K, including
preprocessing, exceeding the fixed 10% criterion.

## 8. Accounting

**PASS.** `remediated_total` constructs the reverse map inside the measured
call after dQ. Delta, dQ, A1 dK/dV, allocations, and reductions are also inside
the total. Persistent map bytes, peak allocated memory, and peak reserved
memory remain separate. No prebuilt map is supplied to the timed total.

## 9. Counter Availability

**LIMITATION RETAINED.** A fresh Nsight Compute basic-set probe connected to
the A1 process and failed with `ERR_NVGPUCTRPERM`; driver parameter
`RmProfilingAdminOnly=1` remains active. No `.ncu-rep` was produced.

Therefore:

- Achieved occupancy: unmeasured.
- Tensor-core utilization: unmeasured.
- Modeled theoretical occupancy: excluded from this verification decision.
- Static tensor instruction presence: not treated as utilization.

## Final Decision

The original Phase 3 A1 hypothesis is now fully satisfied on its approved
contract. Correctness, latency, strongest-baseline comparison, workspace, and
three-run stability all pass. The unavailable protected counters remain a
documented profiling limitation but do not invalidate those acceptance gates.

**Final classification: SUCCESS.**

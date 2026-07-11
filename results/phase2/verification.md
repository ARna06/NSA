# Phase 2 Independent Verification

## Classification

**PASS WITH LIMITATIONS**

No hard-failure condition was found. The FLA production kernel is unchanged,
the independent oracle passes, warmed timing is reproducible, raw Nsight
Systems evidence is usable, competing adapters are semantically aligned for
the unique-ID performance contract, and the proposed Phase 3 intervention is
singular and falsifiable.

The principal limitation is the absence of Nsight Compute hardware counters.
This prevents verification of achieved occupancy, cache/bandwidth behavior,
tensor utilization, warp stalls, and runtime spill traffic, but does not erase
the usable Nsys timelines, source-level work count, static compilation data, or
selection controls supporting the primary reverse-scan conclusion.

## Artifact And Kernel Integrity

| Audit item | Result |
|---|---|
| Environment, commits, matrix, reproduced timings, raw samples | Present, non-empty, readable |
| Nsys 8K/32K/64K reports | Present; all independently re-exported successfully |
| Machine-readable profiler summaries | Present and JSON-parseable |
| Competing correctness, timings, memory, design comparison | Present and readable |
| Final design decision | Present and complete |
| NCU reports | **Missing by recorded permission failure** |
| Empty/unreadable/malformed JSON artifacts | None found |

The current research environment matches the recorded Phase 2 environment:
Python 3.11.15, PyTorch 2.11.0+cu128, CUDA runtime 12.8, Triton 3.6.0,
driver 570.124.06, and NVIDIA H100 NVL capability 9.0. Nsys is 2024.6.2.225
and NCU is 2025.1.1.0.

The nested FLA repository is clean at
`bd67af59b90afa34b25f61d2922e612d10dba3bd`. `git diff bd67af5` is empty,
including `native_sparse_attention/ops/parallel.py`. **No production Triton
kernel changed during Phase 2.** Outer-repository user changes remain intact.

One provenance limitation remains: Phase 1/2 harness sources are untracked by
the outer commit. Verification captured their current SHA-256 hashes, but a
committed source tree would provide stronger historical reproducibility.

## Independent Rerun

The Phase 1 independent PyTorch gather plus masked-softmax oracle was rerun to
a new verification directory. It uses fixed, non-differentiable indices and
does not use the optimized kernel as the mathematical oracle.

- Non-duplicate GQA16: two configuration classes passed O, dQ, dK, and dV over
  seeds 17, 41, and 97.
- Maximum non-duplicate relative RMSE: O 0.234%, dQ 0.310%, dK 0.340%, dV
  0.267%, all well below the Phase 1 limits.
- GQA1/2/4/8: four classes retained explicit unsupported dK/dV status.
- Duplicates: two classes retained the documented incorrect dK/dV status and
  remain outside the performance contract.
- FP64 gradcheck and FP64/FP32 finite differences passed.

Timing used device 0 only, three independent processes, three warmups and seven
synchronized CUDA-event samples per stage per process. Compilation/autotuning
completed before recorded samples. Preprocessing is both reported separately
and included in `total backward`.

| T | Pattern | Preprocess ms | dQ ms | dK/dV ms | Total bwd ms | Max stage round CV |
|---:|---|---:|---:|---:|---:|---:|
| 8K | uniform | 0.723 | 6.941 | 11.932 | 19.947 | 3.27% |
| 8K | sink-heavy | 0.723 | 6.966 | 26.604 | 34.273 | 0.66% |
| 32K | uniform | 2.821 | 28.942 | 62.755 | 93.116 | 1.36% |
| 32K | sink-heavy | 2.821 | 28.746 | 133.958 | 164.905 | 0.45% |

Every comparable median is within 2.3% of Phase 2. The sink-heavy dK/dV values
agree within 0.8% of the Phase 2 selection controls; dQ is effectively
unchanged. No Phase 2 total-backward reference exists for 8K/32K sink-heavy
cases, so those totals are new verification measurements rather than agreement
checks.

A fresh process beginning directly with sink IDs exposed an illegal access in
Triton autotuning before measurement. Successful sink reruns first compiled the
identical shape with uniform unique IDs, synchronized, then copied sink IDs
into the existing index buffers. This is a reproducibility limitation and none
of the failed attempts entered timing results.

## Scaling Verification

Recomputed from the Phase 1 component medians:

| Component | 8K | 16K | 32K | 64K | Adjacent ratios |
|---|---:|---:|---:|---:|---|
| Preprocessing | 0.722 | 1.418 | 2.819 | 5.653 | 1.964, 1.988, 2.005 |
| dQ | 6.959 | 14.220 | 28.864 | 59.700 | 2.043, 2.030, 2.068 |
| dK/dV | 12.187 | 24.816 | 63.366 | 206.249 | 2.036, 2.553, 3.255 |
| Total backward | 19.597 | 40.022 | 92.259 | 271.734 | 2.042, 2.305, 2.945 |

dK/dV grows from 62.2% of total backward at 8K to 75.9% at 64K. From 32K to
64K, total backward adds 179.474 ms: dK/dV adds 142.883 ms (79.6%), dQ adds
30.836 ms (17.2%), and preprocessing adds 2.834 ms (1.6%). Component fractions
use separately measured medians and therefore are approximate and not expected
to sum exactly to 100%.

This verifies the reported behavior: dQ and preprocessing are approximately
linear, preprocessing stays small, and dK/dV is the principal long-context
scaling deterioration.

## Profiler Evidence

| Claim or hypothesis | Classification | Raw support |
|---|---|---|
| dK/dV launch accounts for the cliff | Directly measured | Nsys warmed timelines at 8K/32K/64K |
| CPU launch/synchronization gaps cause cliff | Contradicted | 51-57 us aggregate GPU gaps; about 1 ms CPU submission |
| Registers and static spills grow with T | Contradicted | Same selected 255 registers, 61,440 B shared, 172/164 B spill store/load at 8K and 64K |
| Atomic contention causes cliff | Contradicted | Zero `atom` instructions in selected 64K dK/dV PTX |
| Thermal or clock throttling causes cliff | Contradicted | 200 telemetry samples; 1785 MHz median/max, 30-45 C, no hardware/thermal slowdown |
| Reverse scan is primary mechanism | Supported inference | O(T^2/BS) source work count, stage scaling, variable-count control |
| Sink concentration creates a grid tail | Supported inference | Hit concentration plus reproduced dK/dV penalty; no per-SM counter trace |
| Achieved occupancy and active warps | Plausible but unverified | NCU counter permission unavailable |
| DRAM/L2/cache locality contribution | Plausible but unverified | NCU counter permission unavailable |
| Tensor utilization, stalls, eligible/issued warps | Plausible but unverified | NCU counter permission unavailable |

The three original `.nsys-rep` files are usable raw profiler evidence: each was
independently parsed and re-exported. No screenshot was used as evidence. The
NCU error is itself preserved, but it is not a substitute for counter data.

No Phase 2 bottleneck statement was found to contradict the available raw
evidence; the Phase 2 report correctly labels the unavailable counters as open.

## Competing Baselines

FLA, FSA, and Flex use the shared `phase2c.common.make_inputs` generator and
the same sorted, causal, unique fixed-index selections. All receive BF16
Q/K/V/dO and exact requested dimensions. FSA paper rows remain explicitly
unsupported because Dqk must equal Dv; no substitute shape is reported. Every
passing row includes preprocessing and workspace accounting.

Correctness evidence covers three seeds for every supported
implementation/GQA/dimension/pattern/count class. Maximum relative RMSE is
0.342% for FLA, 0.377% for FSA, and 0.280% for Flex. FLA GQA1/2/4/8 and FSA
paper-shape results are explicitly unsupported and have no accepted latency.

Limitations:

- Correctness uses T=129, Hkv=1, top-k 4, while performance uses Hkv=4,
  top-k 16 and long T. This establishes semantic-class correctness but does not
  independently gate every exact performance shape.
- FSA/Flex end-to-end values add separately measured preprocessing and backward
  medians rather than one integrated distribution.
- FSA is upstream commit `7ff144f` plus the exact recorded one-line pointer
  compatibility patch in its isolated PyTorch 2.8/Triton 3.4 environment.
- Duplicate behavior was not compared and is excluded from all performance
  rows, consistent with the contract.

These are limitations, not evidence of semantic substitution or an incorrect
accepted configuration. The strongest valid baseline remains unchanged FLA
for the unequal-D uniform paper target, Flex for unequal-D local/sink cases,
and FSA for equal-D small-GQA and long-context GQA16 cases.

## Phase 3 Decision Audit

The selected prototype is exactly one intervention:

> **Track A / A1: deterministic compact reverse-query map with unchanged
> KV-block-owned dK/dV math and no splitting.**

It has one primary target (unique uniform/fixed BF16 GQA16 paper shape at 32K
and 64K), a 16K adjacent control, an unchanged default public API, explicit
Phase 1 correctness gates, strongest-valid-baseline thresholds, preprocessing
and workspace accounting, expected profiler changes, rollback criteria, and
numerical/performance success thresholds. The falsifiable target is at least
10% end-to-end improvement: at most 82.066 ms at 32K and 244.702 ms at 64K,
with no unexplained regression above 5% at 16K.

**Phase 3 readiness:** ready for explicit approval with the limitations above
retained. This verification does not begin Phase 3.

Raw audit and rerun evidence is under `results/phase2/verification-raw/`.

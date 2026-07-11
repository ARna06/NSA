# Phase 3 Track B Prototype Evaluation

## Decision

**Compile-enablement and correctness objective: PASS.**

**Performance promotion decision: NO-GO.**

The first Track B implementation removes the Triton `tl.dot` reduction-size
failure for GQA1/2/4/8 without a PyTorch or dense-attention fallback. All
requested correctness and GQA16 regression gates pass. Safe padding performs
nearly constant work across GQA ratios and is slower than the strongest valid
FSA baseline on every common shape except 8K GQA8.

This evaluation stops here. No query grouping, alternate dot layout, explicit
reduction, or second Track B implementation was started.

## Scope And Integrity

The experimental path is `phase3/track_b/implementation.py` and requires
`development_flag="track_b_padded_gqa"`. It is not automatically dispatched.
The upstream FLA checkout remains clean at
`bd67af59b90afa34b25f61d2922e612d10dba3bd`; the original GQA16 kernel and
`parallel_nsa_bwd` remain unchanged and callable.

The implementation uses:

- BF16 Q/K/V/dO and BF16 output gradients.
- FP32 dK/dV accumulators.
- The unchanged FLA forward and dQ kernel.
- The deterministic compact reverse-query map for selected-query traversal.
- One separately named KV-owned Triton dK/dV kernel.
- A pinned four-warp, three-stage configuration with no autotuning.

No PyTorch attention, dense attention, or CPU mathematical fallback is present.
PyTorch integer operations construct the reverse map and their full cost is
included in total backward timing and workspace.

## Mechanism

The original kernel computes dV and dK with reductions over `G`, which fails to
compile when `G < 16`. Track B loads each query position into a fixed 16-lane
tile. Lanes `0:G` contain the valid query heads; lanes `G:16` use masked zero
Q/dO, `+inf` LSE, zero delta, and zero probability. Both problematic dot
reductions therefore have a legal size of 16 while padded lanes contribute
exactly zero.

| GQA | Useful lanes | Wasted padded computation |
|---:|---:|---:|
| 1 | 1/16 | 93.75% |
| 2 | 2/16 | 87.50% |
| 4 | 4/16 | 75.00% |
| 8 | 8/16 | 50.00% |

The reverse map retains one edge per active, in-range, causally valid unique
query/block selection. It supports partial blocks, variable counts, and sorted
or unsorted unique indices. Persistent storage is int32 CSR offsets plus int32
query IDs, `O(B*Hkv*ceil(T/BS) + E)`.

## Correctness

The initial matrix uses one existing Phase 1 shape per ratio:

| GQA | Phase 1 shape | T | Dqk/Dv | BS | top-k | Pattern |
|---:|---|---:|---:|---:|---:|---|
| 1 | `gqa1_d64_b32_k4_uniform` | 67 | 64/64 | 32 | 4 | uniform |
| 2 | `gqa2_d128_b64_k8_local` | 131 | 128/96 | 64 | 8 | local |
| 4 | `gqa4_d192_b32_k16_sink` | 99 | 192/128 | 32 | 16 | sink |
| 8 | `gqa8_d64_b64_k4_variable` | 135 | 64/128 | 64 | 4 | uniform |

For each ratio, fixed/variable counts and sorted/unsorted unique indices were
run over seeds 17, 41, and 97. All lengths are partial causal blocks.

Result: **48/48 rows pass**.

| Component | Maximum relative RMSE | Existing threshold |
|---|---:|---:|
| O | 0.232% | 1.5% |
| dQ | 0.315% | 2.0% |
| dK | 0.344% | 2.0% |
| dV | 0.266% | 2.0% |

The passing Track B pytest contains one test for each small-GQA ratio and
reports **4 passed**. The original baseline-specific test remains **1 passed,
4 xfailed**, documenting that the unchanged FLA symbol is still unsupported
below GQA16. Track B replaces those xfails only for its explicit experimental
path; public dispatch was not changed.

The full Phase 1 regression was rerun. Both non-duplicate GQA16 cases pass all
components over three seeds. Duplicate behavior and the independent oracle are
unchanged.

## Public Baseline Gate

Flash Sparse Attention is the strongest public small-GQA baseline. It was run
from upstream commit `7ff144fd7ff485dc4220d439f31cc1708b64fef3` plus the
previously recorded one-line `lse_ptrs` compatibility patch, in its isolated
PyTorch 2.8/Triton 3.4 environment.

Before accepting its timings, FSA was independently checked against the Phase 1
oracle at exact top-k 16, Dqk=Dv=128, block size 64, partial T=1025, GQA1/2/4/8,
and seeds 17/41/97. **12/12 rows pass**. Thus the comparison does not rely on
the earlier top-k 4 correctness class.

The common performance shape is BF16, Hkv=4, Dqk=Dv=128, BS64, top-k 16,
uniform fixed sorted unique indices. No dimension substitution is used.

## Performance

Track B timing uses three independent rounds, three warmups per round, and seven
post-warmup samples. `Kernel` is the padded dK/dV CUDA-event time. `Track B
total` is integrated synchronized host time including reverse-map construction,
delta, dQ, dK/dV, allocations, and reductions. FSA total includes its native
backward plus separately measured reverse preprocessing, matching the Phase 2C
accounting contract.

| T | GQA | Map ms | dQ ms | Padded dK/dV kernel ms | Track B total ms | FSA total ms | Track B / FSA |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 1 | 0.500 | 3.482 | 4.295 | 8.375 | 3.222 | 2.60x |
| 8K | 2 | 0.498 | 3.497 | 4.329 | 8.289 | 4.438 | 1.87x |
| 8K | 4 | 0.499 | 3.527 | 4.302 | 8.371 | 6.883 | 1.22x |
| 8K | 8 | 0.499 | 3.597 | 4.258 | 8.514 | 11.889 | **0.72x** |
| 32K | 1 | 0.899 | 14.432 | 11.252 | 26.371 | 5.376 | 4.91x |
| 32K | 2 | 0.905 | 14.516 | 11.252 | 26.607 | 7.979 | 3.33x |
| 32K | 4 | 0.910 | 14.738 | 11.323 | 27.018 | 13.308 | 2.03x |
| 32K | 8 | 0.910 | 15.156 | 11.477 | 27.785 | 24.160 | 1.15x |

The padded dK/dV kernel is almost flat by ratio: 4.26-4.33 ms at 8K and
11.25-11.48 ms at 32K. This directly demonstrates the cost of computing a
16-lane tile regardless of useful G. FSA scales with useful query heads and is
therefore substantially stronger at GQA1/2/4. Track B wins only at 8K GQA8 by
1.40x; it is 15% slower at 32K GQA8.

All raw samples, median/p80/p95, CV, and three round medians are in
`benchmarks/track-b.json`. No performance claim is made for the unequal-D Phase
1 correctness shapes because FSA cannot represent them.

## Workspace

| T | GQA | Track B persistent map | Track B map-build peak | Track B total peak | FSA persistent | FSA total peak |
|---:|---:|---:|---:|---:|---:|---:|
| 8K | 1 | 1.88 MiB | 31.66 MiB | 34.48 MiB | 1.89 MiB | 128.02 MiB |
| 8K | 2 | 1.88 MiB | 31.42 MiB | 42.14 MiB | 1.89 MiB | 136.26 MiB |
| 8K | 4 | 1.88 MiB | 31.42 MiB | 66.39 MiB | 1.89 MiB | 152.51 MiB |
| 8K | 8 | 1.88 MiB | 31.42 MiB | 130.89 MiB | 1.89 MiB | 185.01 MiB |
| 32K | 1 | 7.89 MiB | 132.02 MiB | 136.63 MiB | 7.91 MiB | 739.33 MiB |
| 32K | 2 | 7.89 MiB | 132.02 MiB | 169.13 MiB | 7.91 MiB | 773.82 MiB |
| 32K | 4 | 7.89 MiB | 132.13 MiB | 265.89 MiB | 7.91 MiB | 836.68 MiB |
| 32K | 8 | 7.89 MiB | 132.02 MiB | 523.89 MiB | 7.91 MiB | 971.40 MiB |

Track B uses less peak memory than FSA for every measured ratio. Absolute peak
allocated/reserved bytes are retained in `workspace/summary.json` and the raw
benchmark results.

## Profiler Evidence

Nsys reports at 32K GQA1 and GQA8 contain five warmed iterations:

| GQA | Launches/iteration | GPU span/iteration | Padded kernel | Registers/thread | Dynamic shared |
|---:|---:|---:|---:|---:|---:|
| 1 | 58 | 26.74 ms | 11.04 ms | 253 | 57,600 B |
| 8 | 58 | 28.20 ms | 11.49 ms | 252 | 57,600 B |

The 58 launches consist of 53 deterministic PyTorch reverse-map operations plus
delta, dQ, its reduction, padded dK/dV, and its reduction. Raw `.nsys-rep`,
SQLite, and machine-readable launch summaries are under `profiles/`.

**Achieved occupancy: unavailable.** Nsight Compute connected to the target and
failed with `ERR_NVGPUCTRPERM`; Nsys static launch resources are not achieved
occupancy.

**Tensor-core utilization: unavailable.** The same counter restriction prevents
reporting tensor-pipe utilization. The source uses `tl.dot`, but this report
does not substitute instruction presence for measured utilization.

The NCU failure is saved in `profiles/ncu-probe.txt`. No driver or system
setting was changed.

## Final Assessment

| Requirement | Result |
|---|---|
| GQA1/2/4/8 dK/dV compiles | PASS |
| Independent O/dQ/dK/dV correctness, three seeds | PASS |
| Partial blocks, counts, sorted/unsorted unique indices | PASS |
| No PyTorch/dense attention fallback | PASS |
| Original GQA16 behavior unchanged | PASS |
| Strongest valid baseline independently gated | PASS |
| Preprocessing and workspace included | PASS |
| Competitive small-GQA performance | **FAIL except 8K GQA8** |

Safe padding is a valid compile-enablement mechanism and a useful correctness
control, but it is not the correct performance path for GQA1/2/4 or long-context
GQA8. The first complete implementation has been evaluated and work stops here.

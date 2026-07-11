# Phase 3 A1 Prototype Evaluation

## Decision

**Performance hypothesis: CONFIRMED.**

**Promotion decision: NO-GO under the current workspace criterion.**

A1 passes correctness, latency, stability, adjacent-case, and scaling gates.
At 64K its total peak incremental allocation is 3,104 MiB, 16 MiB above the
3,088 MiB ceiling fixed in the Phase 2 design decision. This report stops the
first prototype evaluation; no memory follow-up or second optimization was
started.

## Scope And Integrity

The prototype is restricted to BF16, FP32 accumulation, causal fixed indices,
unique active block IDs, GQA16, Hq=64, Hkv=4, Dqk=192, Dv=128, block size 64,
and top-k 16. Duplicate repair, GQA1/2/4/8, automatic dispatch, API redesign,
and forward/dQ optimization are absent.

The upstream FLA checkout remains clean at
`bd67af59b90afa34b25f61d2922e612d10dba3bd`. Its original
`parallel_nsa_bwd` path is unchanged and was the measured baseline. A1 lives in
`phase3/a1/implementation.py` and requires the explicit development flag
`a1_compact_reverse_map`; there is no automatic dispatch.

The A1 kernel uses a pinned `num_warps=4`, `num_stages=3` configuration and has
no autotuner. Baseline shapes were compiled with uniform indices before any
sink measurement, avoiding the documented sink-first autotuner fault.

## Architecture

The deterministic reverse representation contains:

- `offsets`: int32 `[B,Hkv,M+1]`, where `M=ceil(T/64)`.
- `query_ids`: int32 `[E]`, where `E` is the number of active, in-range,
  causally valid query-to-block edges.

Construction filters inactive, invalid, and future edges; creates integer
`(owner,query)` keys; sorts them deterministically; builds per-owner counts;
and derives CSR offsets. Unique active IDs are enforced by the validated path.
Independent validation reconstructs the expected edge set and checks exact
coverage, ordering, ranges, monotonic offsets, and the terminal edge count.

Persistent storage is
`4 * (B*Hkv*(M+1) + E)` bytes, or `O(B*Hkv*M + E)`. Fixed-count persistent
storage is 1.89, 3.89, 7.89, and 15.90 MiB at 8K, 16K, 32K, and 64K.

The alternate dK/dV grid remains KV-owned: `(NV,M,B*Hkv)`. Each CTA loads its
K/V block once, then iterates only `query_ids[offsets[owner]:offsets[owner+1]]`.
The original FP32 accumulators, dot shapes, causal token mask, BF16 stores, and
extent-one dK reduction remain. The original dQ kernel and reduction are used
without modification.

## Gate 1: Reverse Map And Tiny Correctness

Command:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n research pytest -q phase3/a1/test_a1.py
```

Result: **14 passed**. Coverage includes deterministic construction for all
uniform/local/sink, fixed/variable, sorted/unsorted combinations; exact edge
reconstruction; duplicate rejection; explicit flag enforcement; and tiny
exact-shape O/dQ/dK/dV comparison with the independent oracle.

## Gate 2: Correctness Regression

Commands:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n research python -m phase3.a1.run_correctness \
  --output-dir results/phase3/a1/correctness
CUDA_VISIBLE_DEVICES=0 conda run -n research python -m phase1.run_correctness \
  --output-dir results/phase3/a1/correctness/phase1-regression
CUDA_VISIBLE_DEVICES=0 conda run -n research pytest -q \
  phase1/test_expected_failures.py -rxX
```

A1 passed **36/36** rows: three seeds x three patterns x fixed/variable counts
x sorted/unsorted indices at partial-block T=193. Thresholds were unchanged.

| Component | Maximum relative RMSE | Threshold |
|---|---:|---:|
| O | 0.235% | 1.5% |
| dQ | 0.289% | 2.0% |
| dK | 0.335% | 2.0% |
| dV | 0.267% | 2.0% |

The unchanged full Phase 1 matrix also passed. Expected-failure tests report
one pass and four xfails for GQA1/2/4/8. Duplicate cases retain their original
expected behavior and remain outside A1.

## Gates 3 And 4: Performance

Each row uses identical tensors and selections for unchanged FLA and A1. Each
stage has three independent repetitions, three warmups per repetition, and
seven synchronized CUDA-event samples. Medians below combine 21 post-warmup
samples. Reverse-map construction, delta, dQ/dK reductions, and dK/dV are all
included in A1 total backward.

| T | Pattern | Map ms | dQ ms | Base dK/dV ms | A1 dK/dV ms | Base total ms | A1 total ms | Improvement |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8K | uniform | 0.512 | 6.958 | 12.252 | 6.057 | 19.925 | 13.792 | 30.8% |
| 8K | local | 0.512 | 6.965 | 9.067 | 3.545 | 16.723 | 11.455 | 31.5% |
| 8K | sink | 0.509 | 6.961 | 26.457 | 12.635 | 34.329 | 20.514 | 40.2% |
| 16K | uniform | 0.608 | 14.218 | 24.517 | 9.362 | 40.156 | 25.019 | 37.7% |
| 16K | local | 0.618 | 14.227 | 21.240 | 7.502 | 36.717 | 22.528 | 38.6% |
| 16K | sink | 0.612 | 14.227 | 56.155 | 25.271 | 71.906 | 40.752 | 43.3% |
| 32K | uniform | 0.908 | 28.796 | 60.823 | 15.990 | 92.614 | 47.039 | 49.2% |
| 32K | local | 0.909 | 28.752 | 65.799 | 15.192 | 97.118 | 45.370 | 53.3% |
| 32K | sink | 0.908 | 28.751 | 134.172 | 51.768 | 165.956 | 83.061 | 50.0% |
| 64K | uniform | 1.480 | 59.770 | 206.529 | 27.978 | 272.042 | 91.769 | 66.3% |
| 64K | local | 1.497 | 57.171 | 233.084 | 31.270 | 295.374 | 92.310 | 68.7% |
| 64K | sink | 1.514 | 57.181 | 349.326 | 104.673 | 411.600 | 169.506 | 58.8% |

Uniform A1 total ratios for successive sequence doublings are 1.814, 1.880,
and 1.951, with effective exponents 0.86, 0.91, and 0.96. Uniform dK/dV grows
6.06 -> 9.36 -> 15.99 -> 27.98 ms instead of
12.25 -> 24.52 -> 60.82 -> 206.53 ms. This is consistent with replacing the
quadratic reverse scan by active-edge traversal.

All A1 total CVs are at most 3.17%. The three per-round medians agree in
direction for every case. There is no adjacent GQA16 regression; A1 improves
every measured 8K/16K pattern by more than 30%.

No competitor superiority claim is made. Phase 2 verification found that
competitor correctness used top-k 4 rather than the exact top-k 16 performance
shape, so only unchanged FLA is used for this acceptance comparison.

## Workspace

Peak values are incremental allocated bytes above persistent benchmark inputs;
reserved-memory absolutes are retained in machine-readable results.

| T | Persistent map | Map-build peak | Baseline total peak | A1 total peak | 3,088 MiB ceiling |
|---:|---:|---:|---:|---:|---|
| 8K | 1.89 MiB | 31.19 MiB | 386.00 MiB | 387.89 MiB | pass |
| 16K | 3.89 MiB | 64-65 MiB | 772.00 MiB | 775.89-776.47 MiB | pass |
| 32K | 7.89 MiB | 132.25 MiB | 1,544.12 MiB | 1,552.13 MiB | pass |
| 64K | 15.90 MiB | 264.50 MiB | 3,088.00 MiB | 3,104.02 MiB | **fail** |

The persistent map stays below the 64 MiB target. The 64K total peak misses the
absolute design ceiling by 16.02 MiB, approximately the persistent query-list
size. This is the sole failed acceptance sub-gate.

## Nsight Systems

Raw reports and SQLite exports cover 32K/64K uniform and sink after three
warmups, with five iterations per NVTX range.

| Case | Baseline launches/iter | A1 launches/iter | Baseline GPU span/iter | A1 GPU span/iter | A1 dK/dV/iter |
|---|---:|---:|---:|---:|---:|
| 32K uniform | 7 | 58 | 92.14 ms | 47.16 ms | 15.76 ms |
| 32K sink | 7 | 58 | 166.12 ms | 83.20 ms | 51.81 ms |
| 64K uniform | 7 | 58 | 272.53 ms | 92.02 ms | 27.54 ms |
| 64K sink | 7 | 58 | 412.23 ms | 169.25 ms | 107.42 ms |

A1 removes the dense mask fill/scatter and original dK/dV launch. The current
PyTorch map builder expands to 53 preprocessing launches per iteration, mainly
integer filtering, CUB radix sort, histogram, and prefix operations. Despite
the launch count, measured map latency remains 0.5-1.5 ms. dQ and delta remain
the original launches. The selected A1 dK/dV kernel uses 255 registers and
61,440 bytes dynamic shared memory, matching the original selected tile body.

NCU remains unavailable due `ERR_NVGPUCTRPERM`; no occupancy, cache, bandwidth,
tensor-utilization, or stall claims are added.

## Gate Summary

| Gate | Result |
|---|---|
| Reverse-map invariants and tiny gradients | PASS |
| A1 three-seed correctness matrix | PASS |
| Unchanged Phase 1 regression / expected failures | PASS |
| 8K/32K latency, patterns, stability | PASS |
| 16K/64K latency and scaling | PASS |
| Persistent map below 64 MiB | PASS |
| Total peak allocation at or below 3,088 MiB | **FAIL at 64K** |

A1 validates the proposed bottleneck and exceeds the 10% latency target on all
measured patterns, including preprocessing. It is not approved for promotion
under the current workspace criterion. The next decision, if any, requires a
new approval; this evaluation does not begin a second prototype or optimization.

Machine-readable outputs:

- `correctness/summary.json` and `correctness/a1-correctness.json`
- `benchmarks/summary.json`, `benchmarks/summary.csv`, and raw gate results
- `workspace/summary.json` and `workspace/summary.csv`
- `profiles/launch-summary.json`, raw `.nsys-rep`, SQLite, and stats CSV files
- `summary.json`

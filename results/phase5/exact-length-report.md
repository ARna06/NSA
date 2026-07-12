# Phase 5A Exact Dispatched-Length Correctness

## Classification

`EXACT_LENGTH_VALIDATED`

Complete O, dQ, dK, and dV have been validated against the independent
query-chunked PyTorch oracle at every exact sequence length where automatic
dispatch can select A1. No requested length was replaced with a smaller
shape-equivalent case.

## Contract

- NVIDIA H100 NVL, CUDA device 0
- batch 1
- Hq64/Hkv4, GQA16
- Dqk192, Dv128
- block size 64, top-k 16
- BF16 kernel inputs and FP32 oracle accumulation
- causal fixed-index selected attention
- unique active block IDs
- fixed and variable counts
- sorted and unsorted indices
- uniform, local-biased, and sink-heavy selections
- unchanged thresholds: O 1.5%; dQ/dK/dV 2.0%

The exact lengths `[2048, 4096, 8192, 16384, 32768, 65536]` are parsed from
`results/phase4/dispatch-decision-table.csv`; they are not hardcoded into the
oracle.

## Coverage

Twelve full-gradient cases pass:

| T | Seeds | Pattern | Counts | Order | Query chunk | Chunks |
|---:|---|---|---|---|---:|---:|
| 2K | 17, 41, 97 | uniform | fixed | sorted | 512 | 4 |
| 4K | 17 | local-biased | variable | unsorted | 512 | 8 |
| 8K | 17 | sink-heavy | fixed | unsorted | 512 | 16 |
| 16K | 17, 41, 97 | uniform | variable | sorted | 512 | 32 |
| 32K | 17 | local-biased | fixed | sorted | 512 | 64 |
| 64K | 17, 41, 97 | sink-heavy | variable | unsorted | 512 | 128 |

For every case, all of the following pass:

- forced baseline versus chunked oracle;
- forced A1 versus chunked oracle;
- automatic dispatch versus chunked oracle;
- forced baseline versus forced A1;
- automatic result versus its selected A1 path;
- selection causality, active-ID uniqueness, and order property;
- O/dQ/dK/dV NaN and Inf checks.

Forced baseline always records `path=baseline`. Forced A1 and automatic mode
always record `path=a1` at these exact inputs.

## Error Metrics

The table reports the maximum across all twelve cases. Forced baseline, forced
A1, and automatic mode have the same maxima against the FP32 oracle because
their materialized BF16 results are identical in this matrix.

| Component | Max relative RMSE | Max relative L2 | Max absolute error | Max mean absolute error | NaN/Inf |
|---|---:|---:|---:|---:|---:|
| O | 0.2720% | 0.2720% | 0.011043 | 0.0002162 | 0 |
| dQ | 0.2886% | 0.2886% | 0.023934 | 0.0001749 | 0 |
| dK | 0.3414% | 0.3414% | 0.148551 | 0.0009025 | 0 |
| dV | 0.2983% | 0.2983% | 0.195507 | 0.0010292 | 0 |

All relative errors are well below the unchanged thresholds. Reference NaN and
Inf counts are also zero.

Forced A1 versus forced baseline is exactly zero for every recorded O/dQ/dK/dV
metric. Automatic versus the selected A1 path is also exactly zero.

## Per-Length Maxima

Each row reports the maximum oracle relative RMSE across all modes and seeds at
that length.

| T | Cases | O | dQ | dK | dV | Peak allocated | Peak reserved |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K | 3 | 0.2507% | 0.2886% | 0.3322% | 0.2761% | 6.29 GiB | 7.88 GiB |
| 4K | 1 | 0.2277% | 0.2877% | 0.3312% | 0.2594% | 6.55 GiB | 7.84 GiB |
| 8K | 1 | 0.2627% | 0.2873% | 0.3314% | 0.2785% | 7.08 GiB | 8.34 GiB |
| 16K | 3 | 0.2655% | 0.2852% | 0.3292% | 0.2832% | 8.15 GiB | 9.34 GiB |
| 32K | 1 | 0.2720% | 0.2879% | 0.3314% | 0.2844% | 10.27 GiB | 11.40 GiB |
| 64K | 3 | 0.2685% | 0.2847% | 0.3414% | 0.2983% | 14.52 GiB | 15.63 GiB |

Peak allocated and reserved memory are CUDA allocator measurements taken after
resetting peak statistics and include the complete FP32 reference outputs,
gradients, persistent K/V leaves, and current query chunk graph.

## Reference Cost

Observed FP32 reference times:

| T | Reference wall time |
|---:|---:|
| 2K | 0.813-0.902 s |
| 4K | 3.516 s |
| 8K | 0.998 s |
| 16K | 12.874-12.881 s |
| 32K | 1.759 s |
| 64K | 50.399-50.422 s |

Runtime is not monotonic across this coverage matrix because selection pattern,
active-edge count, gradient scatter distribution, and cached PyTorch operation
shapes differ by row. These are correctness runs, not oracle benchmarks.

The twelve FP32 references total 198.66 seconds. The three complete 64K
references total 151.22 seconds. Three full 64K seeds were therefore practical
and were executed; coverage was not silently reduced.

## Integrity

The exact-length runner verifies protected hashes before any case:

| Component | SHA-256 |
|---|---|
| Original Phase 1 oracle | `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a` |
| Original A1 | `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240` |
| Remediated A1 | `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1` |
| Dispatcher | `f84d12b54d8db5c3f09035aa9f683603a545eb155020c36244d5c7a2064611bd` |

The original oracle, A1 implementations, dispatcher, FLA kernels,
mean-pooling compatibility helper, and correctness thresholds were not
modified. The new oracle exists only under `phase5/`.

Machine-readable results are in
`results/phase5/exact-length-correctness.{json,csv}`. The CSV contains 240
component-comparison rows plus its header and records relative RMSE, relative
L2, maximum and mean absolute error, all NaN/Inf counts, chunk geometry,
reference wall time, and allocator peaks.

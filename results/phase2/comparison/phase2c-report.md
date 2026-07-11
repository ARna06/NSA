# Phase 2C Comparison Report

## Contract and protocol

All measured rows use device 0, BF16 Q/K/V and dO, fixed non-differentiable
unique block IDs, causal token masking, block size 64, top-k 16, Hkv=4, and the
same deterministic selection generator. No FLA kernel was changed.

Correctness uses the Phase 1 independent FP32 gather + masked-softmax oracle.
Every combination of implementation, supported GQA regime, uniform/local/sink
selection, and fixed/variable counts was tested over seeds 17, 41, and 97 at a
small partial-block length. Performance was admitted only after that class
passed O, dQ, dK, and dV.

Timing uses three warm-ups and seven synchronized samples. `kernel-only` is
CUDA-event elapsed time for the native backward call. `end-to-end` is
synchronized host time and includes allocations and native preprocessing. For
FSA it additionally charges an independently timed construction of the
forward-saved block-to-query permutation; its backward-native query reorder is
already inside the call. For Flex it additionally charges BlockMask and reverse
Q-map construction. FLA reverse-mask construction is already inside its native
backward and is also reported separately.

The four-length sweep is uniform/fixed. The complete 3-pattern x 2-count sweep
is run at 64K. Full samples and unsupported rows are in
`latency-comparison.csv`; no replacement shapes are used.

## Correctness comparison

| Implementation | Equal D=128 GQA1/2/4/8 | Equal D=128 GQA16 | Paper Dqk192/Dv128 | Maximum relative RMSE |
|---|---|---|---|---:|
| FLA | O/dQ pass; dK/dV unsupported | pass | pass | 0.342% |
| FSA | pass | pass | unsupported: requires Dqk=Dv | 0.377% |
| FlexAttention | pass | pass | pass | 0.280% |

Across three seeds there are 36 tested configuration classes per
implementation. Flex passes all 108 seeded rows. FSA passes 90 equal-D rows and
explicitly rejects 18 paper-shape rows. FLA passes all 36 GQA16 rows; its 72
GQA1-8 rows retain correct O/dQ but explicitly omit unsupported dK/dV.

## Paper target latency

End-to-end backward median in milliseconds, GQA16, Dqk192, Dv128:

| T | FLA | FSA | Flex | Flex / FLA |
|---:|---:|---|---:|---:|
| 8K | 19.543 | unsupported | 70.325 | 3.60x |
| 16K | 39.854 | unsupported | 245.414 | 6.16x |
| 32K | 91.184 | unsupported | 969.187 | 10.63x |
| 64K | 271.891 | unsupported | 3843.133 | 14.13x |

FLA is the strongest specialized public baseline found for the exact uniform
paper shape. Flex is correct but its 128-token sparse tile must take the union
of per-token selected blocks; uniform selections make that union increasingly
dense.

## Equal-D GQA comparison

Uniform/fixed 64K end-to-end backward medians:

| GQA | FLA | FSA | Flex |
|---:|---:|---:|---:|
| 1 | unsupported | 9.071 | 169.134 |
| 2 | unsupported | 13.680 | 328.108 |
| 4 | unsupported | 22.950 | 654.866 |
| 8 | unsupported | 41.504 | 1295.415 |
| 16 | 231.265 | 79.324 | 2564.615 |

At equal-D GQA16 the crossover is:

| T | FLA | FSA | Flex | Winner |
|---:|---:|---:|---:|---|
| 8K | 13.433 | 21.526 | 54.350 | FLA, 1.60x over FSA |
| 16K | 28.008 | 29.508 | 171.320 | FLA, 1.05x over FSA |
| 32K | 72.952 | 45.540 | 651.830 | FSA, 1.60x over FLA |
| 64K | 231.265 | 79.324 | 2564.615 | FSA, 2.92x over FLA |

This crossover agrees with Phase 2B: FLA's dK/dV reverse scan becomes dominant
with length, whereas FSA iterates compact active-query lists.

## Selection sensitivity

Paper shape at 64K, end-to-end milliseconds:

| Pattern/count | FLA | Flex |
|---|---:|---:|
| uniform/fixed | 271.891 | 3843.133 |
| uniform/variable | 239.514 | 3512.394 |
| local/fixed | 296.858 | 140.877 |
| local/variable | 251.981 | 139.801 |
| sink/fixed | 414.130 | 293.176 |
| sink/variable | 376.529 | 294.704 |

Flex loses badly when the union of selected blocks across a 128-query tile is
broad, but wins for compact local selections and also beats FLA's skew-sensitive
sink case. This is an exact-semantic result, not a changed sparsity pattern.

Equal-D GQA16 at 64K:

| Pattern/count | FLA | FSA | Flex |
|---|---:|---:|---:|
| uniform/fixed | 231.265 | 79.324 | 2564.615 |
| uniform/variable | 214.813 | 53.947 | 2301.475 |
| local/fixed | 248.950 | 69.222 | 95.696 |
| local/variable | 222.672 | 48.107 | 95.772 |
| sink/fixed | 335.529 | 68.441 | 257.476 |
| sink/variable | 314.184 | 46.440 | 255.285 |

FSA wins all equal-D 64K patterns. Its compact reverse lists make variable
counts materially cheaper and avoid FLA's full later-query scan.

## Memory and workspace

Uniform/fixed 64K. Peak incremental memory is measured above persistent
Q/K/V/O/LSE/index state during one backward; persistent workspace lists reverse
metadata retained before the backward call.

| Shape / implementation | Persistent MiB | Peak incremental MiB |
|---|---:|---:|
| Paper, FLA | 272.0 | 3088.0 |
| Paper, Flex | 8.0 | 2736.0 |
| Equal-D GQA1, FSA | 15.9 | 1784.9 |
| Equal-D GQA2, FSA | 15.9 | 1846.1 |
| Equal-D GQA4, FSA | 15.9 | 1983.9 |
| Equal-D GQA8, FSA | 15.9 | 2244.0 |
| Equal-D GQA16, FSA | 15.9 | 2758.1 |
| Equal-D GQA16, FLA | 272.0 | 2064.0 |
| Equal-D GQA16, Flex | 8.0 | 2192.0 |

FSA's large peak comes from per-shared-query-head dK/dV partials and dQ partial
buffers; these are reduced rather than atomically accumulated. FLA's 272 MiB
persistent state is predominantly the dense `[T,Hkv,T/64]` boolean reverse
mask plus delta. Flex's ordered block maps are compact, but its compute can be
nearly dense for broad per-tile unions.

## Design comparison

| Property | FLA | Flash Sparse Attention | FlexAttention adapter |
|---|---|---|---|
| dQ ownership | query-centric | KV-block/query-list partials | query-centric branch in combined backward |
| dK/dV ownership | KV-block-centric | KV-block-centric over compact active-query lists | KV-centric branch using transposed BlockMask |
| Reverse mapping | dense boolean `[T,Hkv,T/64]` built in backward | block-to-token permutation saved from forward plus backward query reorder | ordered KV and transposed Q block maps |
| Atomics | none | none | none with default `WRITE_DQ=True` path used here |
| Partial buffers | NV dQ/dK buffers; extent-one reductions for Dv128 | per-GQA-head dK/dV and per-block dQ buffers | direct outputs in combined dQ/dKV grid |
| Reductions | framework dQ/dK sums | explicit dQ, dK and dV reductions | no external partial reduction in this path |
| Small GQA | dK/dV tile unsupported below 16 | head-tile 1, one partial per shared query head | native GQA broadcast |
| Sparse unit | 64-token selected block | 64-token selected block | 128-token scheduler tile with exact element mask |

FSA does not pad small GQA to 16. It performs useful work per shared query head,
stores partial gradients, then reduces. Its cost therefore rises with GQA but
remains correct from 1 through 16.

## Baseline recommendation

- **GQA1/2/4/8, equal D:** FSA is the correct specialized baseline. FLA full
  backward is unsupported; Flex is correct but substantially slower for the
  uniform workload.
- **GQA16, equal D, 8K-16K:** FLA is the fastest measured baseline.
- **GQA16, equal D, 32K-64K:** FSA is the fastest and avoids FLA's reverse-scan
  cliff.
- **GQA16, Dqk192/Dv128 paper target:** FLA is the specialized baseline because
  FSA cannot represent the shape. Flex is the independent compiled baseline and
  is competitive only when block unions stay compact (local and some sink-heavy
  cases).

## Unsupported and excluded

- FSA paper-shape rows are unsupported, not benchmarked at a substituted D=128.
- FLA GQA1/2/4/8 dK/dV rows are unsupported and carry no latency.
- No duplicate-block performance row was introduced; the unique-active-ID
  contract remains in force.
- No installed NVIDIA NSA backward API was found, so none was fabricated from
  a different package or installed into the research environment.

Machine-readable deliverables: `correctness-comparison.csv`,
`latency-comparison.csv`, `memory-comparison.csv`, and `phase2c-summary.json`.
Phase 2C stops here; no new kernel and no FLA optimization was implemented.

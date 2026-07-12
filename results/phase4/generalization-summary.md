# Phase 4A A1 Generalization

## Scope And Protocol

A1 and the upstream FLA kernels were not modified. The matrix was written
before measurements and contains 88 cases: 72 contract-factorial cases,
six batch-2 controls, and ten predeclared exploratory shape/FSA cases.
Every case uses seeds 17, 41, and 97. Each implementation timing has three
compilation-excluding warmups and five synchronized CUDA-event samples per
seed (15 raw samples per configuration). Preprocessing is inside total time.
Early diagnostic rows also retain standalone component timings, but these are
not used for classification. Peak allocated and reserved memory are separate.

The unchanged Phase 1 Python oracle is evaluated on a shape-equivalent
partial-causal length (193 for B64, 97 for B32) for every non-length shape
and all three seeds. Requested-length runs additionally check every gradient
for NaN/Inf. This is the established kernel gate, but it is not a full 64K
materialization of the Python oracle and remains an explicit limitation.

## Classification

- supported and faster: 88
- supported but neutral: 0
- supported but slower: 0
- incorrect: 0
- unsupported: 0
- OOM: 0

## Contract Scaling

| T | Cases | Faster | Neutral | Slower | Median improvement vs strongest | Range |
|---:|---:|---:|---:|---:|---:|---:|
| 2K | 12 | 12 | 0 | 0 | 24.5% | 15.7% to 36.6% |
| 4K | 12 | 12 | 0 | 0 | 29.9% | 23.1% to 41.1% |
| 8K | 12 | 12 | 0 | 0 | 38.3% | 30.6% to 45.1% |
| 16K | 12 | 12 | 0 | 0 | 45.3% | 37.0% to 48.2% |
| 32K | 12 | 12 | 0 | 0 | 54.5% | 49.6% to 65.2% |
| 64K | 12 | 12 | 0 | 0 | 67.3% | 58.9% to 76.5% |

## Correctness

All primary raw seed rows present: 264/264.
- Maximum output relative RMSE: 0.236% (threshold 1.5%).
- Maximum dq relative RMSE: 0.294% (threshold 2.0%).
- Maximum dk relative RMSE: 0.338% (threshold 2.0%).
- Maximum dv relative RMSE: 0.268% (threshold 2.0%).
- Duplicate active blocks were not generated and remain outside the contract.

## Batch-2 Controls

| T | Classification | FLA ms | A1 ms | Improvement | Peak allocated | Peak reserved |
|---:|---|---:|---:|---:|---:|---:|
| 2K | supported and faster | 8.363 | 6.397 | 23.5% | 520,570,368 | 543,162,368 |
| 4K | supported and faster | 16.745 | 12.280 | 26.7% | 908,331,520 | 931,135,488 |
| 8K | supported and faster | 34.512 | 23.679 | 31.4% | 1,820,856,832 | 1,835,008,000 |
| 16K | supported and faster | 73.628 | 45.987 | 37.5% | 3,658,244,608 | 3,886,022,656 |
| 32K | supported and faster | 178.620 | 90.203 | 49.5% | 7,384,089,088 | 7,518,289,920 |
| 64K | supported and faster | 541.861 | 184.155 | 66.0% | 21,479,064,064 | 21,497,905,152 |

## Exploratory Shapes

These rows call the unchanged underlying launches but remain rejected by the
frozen production selector. They do not change the approved A1 contract.

| Case | Shape change | Classification | A1 ms | Strongest baseline | Improvement |
|---|---|---|---:|---|---:|
| dqk64 | Dqk64/Dv128/B64/K16/T8K | supported and faster | 7.037 | original FLA | 31.9% |
| dqk128_equald | Dqk128/Dv128/B64/K16/T8K | supported and faster | 9.406 | original FLA | 31.3% |
| dv64 | Dqk192/Dv64/B64/K16/T8K | supported and faster | 12.399 | original FLA | 21.3% |
| dv96 | Dqk192/Dv96/B64/K16/T8K | supported and faster | 13.559 | original FLA | 27.3% |
| block32 | Dqk192/Dv128/B32/K16/T8K | supported and faster | 11.935 | original FLA | 19.8% |
| topk4 | Dqk192/Dv128/B64/K4/T8K | supported and faster | 5.113 | original FLA | 40.6% |
| topk8 | Dqk192/Dv128/B64/K8/T8K | supported and faster | 8.070 | original FLA | 35.1% |
| equald64_t8k | Dqk64/Dv64/B64/K16/T8K | supported and faster | 6.063 | original FLA | 24.4% |
| equald64_t32k | Dqk64/Dv64/B64/K16/T32K | supported and faster | 16.832 | original FLA | 53.7% |
| equald128_t32k | Dqk128/Dv128/B64/K16/T32K | supported and faster | 30.066 | Flash Sparse Attention | 34.6% |

## FSA Comparator

FSA is considered only for preregistered batch-1, equal-D, sorted, fixed-count
cases. Its reverse-map preprocessing is included in the comparable CUDA-event
total. No dimension substitution is used.

| Case | FSA three-seed correctness | FLA ms | FSA ms | A1 ms | Strongest |
|---|---|---:|---:|---:|---|
| dqk128_equald | True | 13.692 | 21.773 | 9.406 | original FLA |
| equald64_t8k | True | 8.024 | 19.638 | 6.063 | original FLA |
| equald64_t32k | True | 36.365 | 37.206 | 16.832 | original FLA |
| equald128_t32k | True | 70.131 | 45.958 | 30.066 | Flash Sparse Attention |

## Smallest Supported Predicate

The smallest broad predicate supported by every factorial measurement is:

`B=1, Hq=64, Hkv=4, GQA=16, Dqk=192, Dv=128, block_size=64,`
`topk=16, T in {2K,4K,8K,16K,32K,64K}, BF16 inputs, FP32`
`accumulation, causal fixed unique active block IDs, fixed or variable`
`counts, sorted or unsorted indices, and uniform/local/sink selection.`

Batch 2 is reported separately because only uniform/fixed/sorted selection
was measured there. Exploratory dimension results are insufficient to infer
a Cartesian production predicate and are not included.

## Integrity And Limitations

- Phase 1 oracle SHA-256: `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a`.
- Original A1 SHA-256: `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240`.
- Deferred selector SHA-256: `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1`.
- GQA ratios other than 16 were not run because the A1 implementation contract does not permit them.
- Dimension, block-size, and top-k expansion is a preregistered one-variable design, not a full Cartesian product; unmeasured combinations remain untested.
- No automatic dispatch, tuning, or implementation change was made.

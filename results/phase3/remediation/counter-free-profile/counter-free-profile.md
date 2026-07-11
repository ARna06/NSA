# Counter-Free A1 Investigation

## Scope And Evidence Labels

This report compares unchanged FLA at commit
`bd67af59b90afa34b25f61d2922e612d10dba3bd` with the Phase 3.1
`deferred_map` A1 selector on one NVIDIA H100 NVL, logical CUDA device 0.
The contract is BF16, GQA16, Dqk=192, Dv=128, B64, K16, causal fixed
unique indices. Kernels and clocks were not changed.

Every statement uses one of these labels:

- **[directly measured]** CUDA events, Nsight Systems activity records, allocator
  readings, or exact deterministic input statistics.
- **[statically derived]** compiler metadata, IR/PTX/SASS inspection, launch
  geometry, or documented hardware limits.
- **[modeled]** arithmetic/resource calculations from shapes and static
  metadata. These are not hardware-counter results.
- **[inferred]** an interpretation supported by measured/static/model data but
  not directly observed by a performance counter.

No achieved occupancy, active-warp count, DRAM/L2 traffic, stall reason, or
tensor-core utilization was measured. Static tensor instructions do not imply
measured utilization.

## CUDA-Event Scaling

**[directly measured]** Each entry is the median of 10 synchronized post-warmup CUDA
event samples. Full raw samples, p80, p95, min, max, and CV are in
`raw/cuda-event-samples.json` and `timings.csv`.

| Pattern | T | Baseline total | A1 total | dQ group | Baseline dK/dV | A1 dK/dV |
|---|---:|---:|---:|---:|---:|---:|
| uniform | 8K | 19.658 | 13.824 | 6.959 | 12.308 | 6.048 |
| uniform | 16K | 39.995 | 24.907 | 14.221 | 24.617 | 9.352 |
| uniform | 32K | 91.905 | 46.936 | 28.793 | 61.025 | 15.884 |
| uniform | 64K | 272.095 | 92.245 | 59.755 | 206.442 | 27.938 |
| local | 8K | 16.667 | 11.324 | 6.962 | 9.063 | 3.554 |
| local | 16K | 36.767 | 22.504 | 14.226 | 21.081 | 7.483 |
| local | 32K | 97.253 | 45.181 | 28.865 | 65.846 | 15.226 |
| local | 64K | 296.693 | 92.167 | 57.797 | 233.271 | 30.985 |
| sink | 8K | 34.358 | 20.410 | 6.960 | 26.604 | 12.639 |
| sink | 16K | 71.653 | 40.790 | 14.228 | 56.415 | 25.262 |
| sink | 32K | 165.783 | 82.969 | 28.676 | 134.447 | 51.717 |
| sink | 64K | 413.919 | 168.951 | 57.192 | 350.919 | 105.252 |

Times are milliseconds. A “group” includes the selected Triton kernel and its
extent-one PyTorch reduction; individual Triton-kernel durations are separated
by Nsight below.

**[directly measured]** Uniform baseline dK/dV ratios across successive doublings are
`2.00x, 2.48x, 3.38x`; A1 dK/dV ratios are `1.55x, 1.70x, 1.76x`.
Uniform total ratios are `2.03x, 2.30x, 2.96x` for baseline and
`1.80x, 1.88x, 1.97x` for A1. Sink A1 total remains close to doubling
(`2.00x, 2.03x, 2.04x`) but from a materially larger absolute cost.

## Preprocessing And Workspace

**[directly measured]** CUDA-event preprocessing medians:

| T | Delta | Baseline mask | A1 reverse map | A1 map bytes |
|---:|---:|---:|---:|---:|
| 8K | 0.366 ms | 0.369 ms | 0.494-0.506 ms | 1,976,336 |
| 16K | 0.711-0.712 ms | 0.716 ms | 0.612-0.626 ms | 4,075,536 |
| 32K | 1.404-1.405 ms | 1.420 ms | 0.899-0.913 ms | 8,273,936 |
| 64K | 2.788 ms | 2.870 ms | 1.493-1.530 ms | 16,670,736 |

Pattern ranges are shown where they differ. All A1 total timings include
reverse-map construction after dQ.

**[statically derived]** The baseline bool mask occupies 4, 16, 64, and
256 MiB at 8K/16K/32K/64K. The A1 persistent CSR map occupies 1.885, 3.887,
7.891, and 15.899 MiB. Its storage is
`4*(valid_edges + 4*(ceil(T/64)+1))` bytes.

**[directly measured]** Under the strict post-compilation allocator protocol at 64K,
unchanged FLA and remediated A1 both peak at exactly 3,238,002,688 incremental
allocated bytes (3,088 MiB) in three repetitions. A1 peak incremental reserved
is 3,240,099,840 bytes and is reported separately; reserved memory is not the
workspace criterion. See `../memory-measurements.csv` and
`../memory-ledger.md`.

## Nsight Systems Timeline

**[directly measured]** Nsight Systems 2024.6.2 captured five warmed iterations per
range at 32K. The raw `.nsys-rep`, SQLite exports, every launch, and resource
fields are preserved under `nsys/`, `nsys-summary.json`, and
`nsys-launches.csv`.

| Pattern/path | Launches/iteration | GPU span/iteration | Main dQ kernel | Main dK/dV kernel | GPU gaps/iteration |
|---|---:|---:|---:|---:|---:|
| uniform baseline | 7 | 91.620 ms | 27.518 ms | 59.468 ms | 10.0 us |
| uniform A1 | 58 | 47.289 ms | 27.515 ms | 16.044 ms | 210.1 us |
| sink baseline | 7 | 165.860 ms | 27.486 ms | 134.408 ms | 11.3 us |
| sink A1 | 58 | 82.870 ms | 27.485 ms | 51.648 ms | 220.0 us |

**[directly measured]** Baseline has no CUDA synchronization call inside either warmed
NVTX range. A1 reverse-map construction causes three
`cudaStreamSynchronize_v3020` calls per iteration: 214.477 ms total CPU wait
over five uniform iterations and 357.003 ms over five sink iterations. These
waits overlap the queued GPU work they await and are already included in the
end-to-end CUDA-event total.

**[directly measured]** Each baseline iteration launches preprocess, dQ, dQ reduction,
mask initialization/fill, dK/dV, and dK reduction. Each A1 iteration launches
preprocess, dQ, dQ reduction, 53 reverse-map construction kernels, A1 dK/dV,
and dK reduction. The reverse-map group contains filtering/index elementwise
kernels, compaction, radix sort, histogram, scan, and cumsum operations.

**[inferred]** CPU launch and synchronization overhead is real but not the
dominant 32K latency term: event-measured map construction is about 0.9 ms,
while A1 dK/dV is 15.9 ms uniform and 51.7 ms sink. This does not establish
what fraction is launch, allocator, cache, or execution latency without more
instrumentation.

## Launch Geometry And Static Resources

**[directly measured]** Nsight launch records at 32K, confirmed by
**[statically derived]** grid formulas in `launch-map.csv`:

| Kernel | Grid at 32K | CTAs | Threads/CTA | Warps/CTA | Registers/thread | Dynamic shared |
|---|---|---:|---:|---:|---:|---:|
| delta preprocess | `[2097152,1,1]` | 2,097,152 | 128 | 4 | 16 | 16 B |
| dQ, both paths | `[32768,1,4]` | 131,072 | 128 | 4 | 242 | 61,440 B |
| baseline mask | `[32768,1,64]` | 2,097,152 | 128 | 4 | 16 | 0 B |
| baseline dK/dV | `[1,512,4]` | 2,048 | 128 | 4 | 255 | 61,440 B |
| A1 dK/dV | `[1,512,4]` | 2,048 | 128 | 4 | 255 | 86,272 B |

**[statically derived]** dQ grid is `[T,1,4]`; both dK/dV grids are
`[1,ceil(T/64),4]`. At 8K/16K/32K/64K this gives dK/dV CTA counts
512/1,024/2,048/4,096 and launched warp counts
2,048/4,096/8,192/16,384. All three selected dot kernels use four warps and
three stages. Compile-time constants are B=1, Hkv=4, Hq=64, G=16, K=192,
V=128, BS=64, BK=256, BV=128.

Registers and shared-memory values are static launch/compiler metadata, not
runtime counter measurements.

## Compiler And Generated Code

**[statically derived]** Triton 3.6.0 compiled for `sm90`; selected metadata
records four warps, three stages, one CTA, no global scratch, and the shared
memory sizes above. Complete TTIR, TTGIR, PTX, SASS, cubins, cache metadata,
and `ptxas` output are under `compiler/`.

| Kernel | Registers | Stack | Spill stores | Spill loads |
|---|---:|---:|---:|---:|
| dQ | 242 | 0 B | 0 B | 0 B |
| baseline dK/dV | 255 | 168 B | 172 B | 164 B |
| A1 dK/dV | 255 | 184 B | 184 B | 184 B |

These are compiler-reported static per-thread frame/spill allocations. Runtime
spill traffic is unmeasured.

**[statically derived]** Independent `cuobjdump --dump-resource-usage`
confirms 242/255/255 registers and 0/168/184-byte stack frames for dQ,
baseline dK/dV, and A1 dK/dV. It reports 1,024 bytes of static shared memory
for each cubin in addition to the dynamic shared-memory launch values above.
Independent `nvdisasm` outputs are retained under `compiler/`.

**[statically derived]** TTIR dot shapes:

- dQ: `16x256 * 256x64`, `16x128 * 128x64`, and
  `16x64 * 64x256`.
- baseline and A1 dK/dV: `64x256 * 256x16`,
  `64x16 * 16x128`, `64x128 * 128x16`, and
  `64x16 * 16x256`.

**[statically derived]** Static instruction-site inventory:

| Kernel | PTX tensor sites | SASS tensor sites | PTX global load/store sites | PTX atomics |
|---|---:|---:|---:|---:|
| dQ | 80 `mma.sync` | 80 `HMMA` | 36 / 4 | 0 |
| baseline dK/dV | 38 `wgmma` | 26 `HGMMA` | 35 / 24 | 0 |
| A1 dK/dV | 38 `wgmma` | 26 `HGMMA` | 29 / 24 | 0 |

The A1 PTX additionally has eight static shared-load and 52 shared-store sites;
baseline dK/dV has zero and 54. SASS contains local load/store instructions
consistent with the small ptxas spill frames. Site counts are compiler text
structure, not dynamic instruction counts or utilization.

**[inferred]** The absence of `atom`/`ATOM` in both dK/dV binaries rules out
atomic accumulation inside these selected kernels. It does not rule out
atomics in unrelated PyTorch preprocessing kernels.

## Theoretical Occupancy Ceiling

**[statically derived]** The SM90 resource model uses the NVIDIA CUDA C
Programming Guide limits: 65,536 32-bit registers/SM, 228 KiB shared
memory/SM, 64 warps/SM, 2,048 threads/SM, and 32 blocks/SM. Register allocation
is modeled in 256-register warp units. Source:
[NVIDIA CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#features-and-technical-specifications).

**[modeled]** Resource-only upper bounds:

| Kernel | Register block limit | Shared block limit | Modeled resident blocks | Modeled resident warps | Theoretical occupancy ceiling |
|---|---:|---:|---:|---:|---:|
| dQ | 2 | 3 | 2 | 8 | 12.5% |
| baseline dK/dV | 2 | 3 | 2 | 8 | 12.5% |
| A1 dK/dV | 2 | 2 | 2 | 8 | 12.5% |

This is **not achieved occupancy**. Scheduling, allocation details, dependencies,
and runtime behavior can only reduce or alter effective residency. No active
warp or eligible/issued warp measurement is available.

## Shape-Derived Work And Bytes

**[modeled]** For each valid query-to-KV-block edge, useful dQ dot work is
`2*G*BS*(2*Dqk+Dv) = 1,048,576` FLOPs and useful dK/dV dot work is
`2*BS*G*(2*Dqk+2*Dv) = 1,310,720` FLOPs. This counts actual Dqk=192,
not the BK=256 padded hardware tile.

| T | Valid edges | Useful dQ FLOPs | Useful dK/dV FLOPs | Total useful dot FLOPs |
|---:|---:|---:|---:|---:|
| 8K | 493,568 | 0.518 TF | 0.647 TF | 1.164 TF |
| 16K | 1,017,856 | 1.067 TF | 1.334 TF | 2.401 TF |
| 32K | 2,066,432 | 2.167 TF | 2.709 TF | 4.875 TF |
| 64K | 4,163,584 | 4.366 TF | 5.457 TF | 9.823 TF |

**[modeled]** At 64K, logical tensor requests are approximately 174.90 GB for
dQ and 43.50 GB for dK/dV before owner lookup. Baseline additionally performs
about 134.35 million triangular bool-mask probes and materializes a 268.44 MB
mask. A1 reads 16.65 MB of query IDs and retains a 16.67 MB map. These are
algorithmic request models, **not measured DRAM bytes**; L1/L2 reuse,
coalescing, vectorization, and redundant hardware transactions remain unknown.

## Selection-Skew Evidence

All three fixed-count patterns have identical valid-edge counts and useful
FLOP totals at a given T.

**[statically derived]** Exact reverse-map owner degrees at 64K:

| Pattern | Mean edges/owner | Max | Max/mean | Degree CV |
|---|---:|---:|---:|---:|
| uniform | 1,016.5 | 5,276 | 5.19x | 96.94% |
| local | 1,016.5 | 1,024 | 1.01x | 6.89% |
| sink | 1,016.5 | 65,536 | 64.47x | 198.57% |

**[directly measured]** At 64K, sink versus uniform increases baseline dK/dV by 1.70x
and A1 dK/dV by 3.77x. A1 total rises from 92.245 to 168.951 ms. dQ remains
within ordinary run variation because it is query-owned and sees the same edge
count.

**[inferred]** The sink slowdown correlates directly with KV-owner work
imbalance: one sink owner processes 65,536 edges serially inside one CTA, while
the mean owner has 1,016.5. The static kernel contains no atomic accumulation,
so atomic contention is not the cause. Cache-locality effects may coexist but
cannot be established without counters.

## Supported Conclusions And Remaining Unknowns

- **[directly measured]** Baseline long-context deterioration resides primarily in
  dK/dV; dQ and delta remain approximately linear.
- **[modeled]** Baseline KV-owned traversal performs a triangular number of
  mask probes as T grows, whereas A1 iterates the compact edge lists.
- **[inferred]** The quadratic traversal structure is consistent with the
  uniform baseline cliff and A1's improved scaling.
- **[directly measured]** A1 removes the dense-mask launches and baseline
  dK/dV launch, replacing them with reverse-map construction and the A1 owner
  launch. **[statically derived]** The selected A1 kernel has no atomic
  instruction site.
- **[inferred]** Sink-heavy imbalance remains the principal visible A1
  weakness because owner degree, not total edge count, predicts its slowdown.
- **Unknown:** achieved occupancy, tensor-core utilization, actual DRAM/L2
  traffic, cache hit rates, runtime spill traffic, warp stalls, active/eligible
  warps, and instruction issue efficiency. No counter-free evidence is
  relabeled as any of these measurements.

## PyTorch Profiler Evidence

**[directly measured]** Four post-warmup PyTorch profiler traces cover baseline
and remediated A1 at 8K for uniform-random and sink-heavy selections. Shapes
and memory allocations were recorded; compilation occurred before profiling.

| Pattern/path | Main dQ kernel | Main dK/dV kernel | Peak allocated | Profiler event groups |
|---|---:|---:|---:|---:|
| uniform random baseline | 6.603 ms | 13.985 ms | 860.25 MiB | 23 |
| uniform random A1 | 6.597 ms | 5.884 ms | 860.25 MiB | 130 |
| sink baseline | 6.607 ms | 26.259 ms | 860.25 MiB | 23 |
| sink A1 | 6.614 ms | 12.536 ms | 860.25 MiB | 130 |

**[directly measured]** Baseline exposes one mask allocation/fill and two
extent-one reductions. A1 exposes sort, bincount, nonzero, histogram, scan,
cumsum, allocation, and three `cudaStreamSynchronize` events in reverse-map
construction. The A1 trace records 201,326,592 bytes for the dQ reduction
output and 12,582,912 bytes for the dK reduction output. Chrome traces,
key-average tables, allocation fields, and a JSON summary are in
`traces/pytorch/`.

Profiler kernel durations include profiler overhead and are not substituted
for the headline CUDA-event timings.

## Controlled Contention Experiment

**[directly measured]** All timing rows use T=32K and the approved A1 shape.
Each median has three warmups and 10 timed samples; all three cases pass the
independent oracle gate. **[statically derived]** They have exactly 2,066,432
valid unique edges, so useful attention arithmetic is equal; owner statistics
come directly from the deterministic reverse maps.

| Selection | Baseline total | A1 total | A1 dK/dV | Owner max/mean | Owner degree CV |
|---|---:|---:|---:|---:|---:|
| disjoint rotating sets | 97.013 ms | 46.968 ms | 15.919 ms | 4.70x | 96.25% |
| uniform random | 96.733 ms | 47.670 ms | 16.710 ms | 4.54x | 94.74% |
| sink-heavy | 166.112 ms | 82.813 ms | 51.801 ms | 32.48x | 139.55% |

**[inferred]** With equal shapes, edge counts, and modeled FLOPs, the
sink-heavy slowdown correlates with concentrated KV-owner work. No atomic
instruction exists in the selected A1 binary, so this is not atomic
contention. Cache behavior and warp stalls remain pending because they require
unavailable counters.

## Controlled Locality Experiment

**[directly measured]** These 32K timings pass correctness.
**[statically derived]** Each row contains exactly 2,066,432 valid edges;
block-distance and owner statistics come from the fixed selection tensors.

| Selection | Distinct blocks | Mean query/block distance | A1 total | A1 dK/dV | Owner max/mean |
|---|---:|---:|---:|---:|---:|
| nearby | 512 | 7.46 | 45.294 ms | 15.158 ms | 1.01x |
| repeated 16-block set | 16 | 251.77 | 84.840 ms | 53.891 ms | 32.48x |
| full-context random | 512 | 129.56 | 47.594 ms | 16.792 ms | 4.54x |

**[inferred]** Nearby and full-context random are close despite very different
distances. The repeated working set is slower, not faster, but it also
concentrates all work onto 16 owners. Therefore this experiment does not
isolate or measure cache locality; it demonstrates that working-set reuse does
not overcome the associated owner imbalance. Measured cache hit rate remains
pending.

## One-Variable Sweeps

**[directly measured]** Sequence length uses the approved selector contract.
Other values use the unchanged component kernels in a profiling-only generic
composition and are not added to production dispatch. Every timed exploratory
shape first passed a tiny independent-oracle gate.

| Variable | Values | A1 total medians | Result scope |
|---|---|---|---|
| T | 8K, 16K, 32K, 64K | 13.805, 25.051, 47.365, 93.920 ms | approved A1 |
| Dqk | 64, 128, 192 | 7.083, 9.427, 13.716 ms | 64/128 exploratory |
| Dv | 64, 128, 192 | 12.504, 13.693, not timed | 64 exploratory; 192 incorrect |
| top-k | 4, 8, 16 | 4.984, 8.205, 13.742 ms | 4/8 exploratory |
| block size | 32, 64 | 11.894, 13.774 ms | 32 exploratory |

**[directly measured]** `Dv=192` failed before timing: relative RMSE is
61.44% for dQ and 66.40% for dK, while O and dV remain within threshold. It is
classified incorrect and no latency is reported. All other exploratory rows
pass O/dQ/dK/dV thresholds without changing the oracle.

**[modeled]** Top-k changes valid edges from 129,536 at K4 to 254,976 at K8
and 493,568 at K16; its A1 latency increase follows the additional useful
edge work. Dqk and Dv change dot work and tensor bytes together, so these
sweeps do not separately identify compute versus memory limits.

Raw distributions and exact shape/scope fields are in
`one-variable-sweeps.csv` and `expanded-experiments-raw.json`.

## Correctness, Workspace, And Acceptance

**[directly measured]** The final rerun completed the unchanged full Phase 1
runner, 36/36 approved A1 rows over seeds 17/41/97, finite-value checks, and
focused pytest: `17 passed, 4 expected xfailed`. Maximum approved-shape
relative RMSE is O 0.235%, dQ 0.289%, dK 0.335%, and dV 0.267%.

**[directly measured]** Three new 64K workspace repetitions reproduce:

| Path | Peak incremental allocated | Fixed 3,088 MiB gate |
|---|---:|---:|
| unchanged FLA | 3,238,002,688 B | pass |
| original A1 | 3,254,673,920 B | fail |
| deferred-map A1 | 3,238,002,688 B | pass |

**[inferred]** The optimization is acceptable on its pre-fixed approved
contract based on independent correctness, stable latency improvement, and
the restored workspace ceiling. Claims requiring protected counters remain
pending and are not required for that acceptance decision. No automatic
dispatch or additional optimization is introduced by this investigation.

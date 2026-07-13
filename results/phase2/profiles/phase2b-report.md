# Phase 2B Bottleneck Report

## Scope and contract

This phase profiles the unchanged FLA selected-attention backward at commit
`bd67af59b90afa34b25f61d2922e612d10dba3bd` on CUDA device 0, an NVIDIA H100
NVL. The performance contract is BF16, causal attention, fixed indices, unique
active block IDs, Hq=64, Hkv=4, GQA=16, Dqk=192, Dv=128, block size 64, top-k
16. Duplicate active blocks remain excluded. No Triton kernel was modified.

## Primary answer

**Evidence:** dQ has grid `(T, 1, 4)` and each CTA iterates only its active
selected blocks (`NS <= 16`). Its selected-block work is 493,568, 1,017,856,
2,066,432, and 4,163,584 iterations at 8K, 16K, 32K, and 64K: effectively
linear in T.

**Evidence:** dK/dV has grid `(1, T/64, 4)`. A CTA owns one KV block/head and
executes `for i in range(i_s * 64, T)`, loading the reverse boolean mask on
every query position before deciding whether to run the dot products. Total
mask-predicate iterations are
`4 * 64 * sum(1..T/64)`: 2,113,536, 8,421,376, 33,619,968, and 134,348,800.
This is O(T^2 / block_size), even though productive selected-block hits remain
O(T * topk). The scan/productive ratios rise from 4.28x to 8.27x, 16.27x, and
32.27x.

**Inference:** the long-context dK/dV cliff is primarily the reverse scan in
the kernel's ownership/work decomposition. The timing exponent rises from
1.03 to 1.35 to 1.70 across successive doublings as scan overhead increasingly
dominates. Selection concentration adds a second-order tail/imbalance effect,
but neither CPU overhead, atomics, growing spills, nor throttling explains the
baseline length dependence.

## Exact launch map

One warmed `parallel_nsa_bwd` iteration launches these kernels in order. All
blocks have 128 threads (4 warps). Tensor shapes, compile-time constants, and
full tensor argument footprints for every T are in `launch-map.json` and
`launch-map.csv`; footprints are not measured DRAM traffic.

| # | Launch | Grid | Stages | Registers | Dynamic shared | Responsibility |
|---|---|---:|---:|---:|---:|---|
| 1 | `parallel_nsa_bwd_kernel_preprocess` | `(64T,1,1)` | 3 | 16 | 16 B | FP32 delta = sum(O*dO), reads O/dO, writes delta |
| 2 | `parallel_nsa_bwd_kernel_dq` | `(T,1,4)` | 3 | 242 | 61,440 B | dQ temporary, active selected-block loop |
| 3 | PyTorch `reduce_kernel` | `(24T,1,1)` | n/a | 54 | 0 | `dq.sum(0)`, reduction extent 1 |
| 4 | PyTorch `vectorized_elementwise_kernel` | T-dependent | n/a | 16 | 0 | zero-fill reverse block mask |
| 5 | `parallel_nsa_kernel_mask` | `(T,1,64)` | 3 | 16 | 0 | scatter unique selected IDs into reverse mask |
| 6 | `parallel_nsa_bwd_kernel_dkv` | `(1,T/64,4)` | 3 | 255 | 61,440 B | dK/dV, scans all later queries for owned KV block |
| 7 | PyTorch `reduce_kernel` | `(1.5T,1,1)` | n/a | 54 | 0 | `dk.sum(0)`, reduction extent 1 |

At 64K the grids are `(4194304,1,1)`, `(65536,1,4)`, `(1572864,1,1)`,
`(131072,1,1)`, `(65536,1,64)`, `(1,1024,4)`, and `(98304,1,1)`.
The relevant compile-time constants are B=1, H=4, HQ=64, G=16, K=192,
V=128, BS=64, BK=256, BV=128, S=16 for dQ, and M=T/64 for dK/dV. T is a
runtime parameter for both backward kernels (`do_not_specialize=['T']`).
Both backward kernels use FP32 accumulators and cast their final tiles to BF16
at the output stores. Delta is FP32. With NV=1 the following PyTorch dQ/dK
reductions have extent one but are still materialized as separate launches.

## Nsight Systems evidence

Each trace contains three warm-ups followed by one NVTX range containing five
backward iterations (35 launches). The table isolates launches whose CUDA
runtime calls begin inside that range, excluding setup and autotuning.

| T | Delta | dQ | dQ reduce | Mask fill | Mask scatter | dK/dV | dK reduce |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8K | 0.348 | 6.602 | 0.330 | 0.003 | 0.348 | 12.846 | 0.024 |
| 32K | 1.387 | 27.519 | 1.292 | 0.024 | 1.387 | 61.029 | 0.089 |
| 64K | 2.771 | 57.292 | 2.604 | 0.088 | 2.771 | 206.396 | 0.172 |

Times are median milliseconds per launch. Across all 35 launches, total GPU
gaps are 55.0, 51.2, and 57.2 us; maximum individual gaps are 2.14, 2.05, and
2.24 us. CPU submission ranges are 0.950, 1.085, and 1.085 ms. The following
`cudaDeviceSynchronize` calls take 101.35, 463.12, and 1359.43 ms because they
wait for asynchronous GPU work. There are no repeated dQ or dK/dV launches
beyond the requested five iterations and no length-dependent CPU launch gap.

Raw reports: `nsys-8k-backward.nsys-rep`, `nsys-32k-backward.nsys-rep`, and
`nsys-64k-backward.nsys-rep`. Machine-readable launch instances and summaries
are in `nsys-warmed-launches.csv` and `nsys-warmed-timeline.json`.

## Requested scaling ratios

| Component | 8K | 16K | 32K | 64K | Adjacent ratios | 8K->64K | Global exponent |
|---|---:|---:|---:|---:|---|---:|---:|
| dK/dV | 12.187 | 24.816 | 63.366 | 206.249 | 2.036, 2.553, 3.255 | 16.924x | 1.360 |
| dQ | 6.959 | 14.220 | 28.864 | 59.700 | 2.043, 2.030, 2.068 | 8.579x | 1.034 |
| preprocessing | 0.722 | 1.418 | 2.819 | 5.653 | 1.964, 1.988, 2.005 | 7.830x | 0.990 |

The dQ and preprocessing ratios track their linear grids/work. dK/dV begins
near-linear while productive dots dominate, then approaches its quadratic
reverse-mask scan as T grows.

## Selection controls

All controls preserve unique active IDs. `hit CV` measures selected-hit
concentration across block IDs; `max/mean` exposes the longest productive CTA
tail. Times are medians after three warm-ups over ten repetitions.

| 64K control | Active hits | Hit CV | Max/mean | dQ ms | dK/dV ms |
|---|---:|---:|---:|---:|---:|
| uniform, fixed, sorted | 4,163,584 | 0.970 | 5.17 | 59.825 | 206.667 |
| local, fixed, sorted | 4,163,584 | 0.069 | 1.01 | 57.827 | 233.371 |
| sink, fixed, sorted | 4,163,584 | 1.986 | 64.47 | 57.825 | 350.868 |
| uniform, variable, sorted | 2,212,873 | 0.973 | 5.44 | 33.923 | 200.218 |
| uniform, fixed, unsorted | 4,163,584 | 0.970 | 5.17 | 59.786 | 206.602 |

**Evidence:** halving productive hits with variable counts reduces dQ 43.3%
but dK/dV only 3.1%; the reverse scan count does not depend on active counts.
Unsorting identical IDs changes dK/dV by -0.03%, so index order is not the
cliff. Sink-heavy selection is 69.8% slower than uniform and creates a 64.5x
max/mean hit tail. The same qualitative skew penalty appears at 8K and 32K.

**Inference:** repeated accumulation into popular KV blocks causes serial work
and a grid tail inside the owning CTA. It is not atomic contention. Locality
may contribute to the differences among uniform/local/sink, but the current
counter restriction prevents attributing a measured fraction to L2 or DRAM.

## IR, PTX, and compile evidence

dQ uses three dot products per active block: `16x256 * 256x64`,
`16x128 * 128x64`, and `16x64 * 64x256`. dK/dV uses Hopper warp-group dots:
`64x256 * 256x16`, `64x16 * 16x128`, `64x128 * 128x16`, and
`64x16 * 16x256`. Loads and stores are vectorized in the generated PTX; causal
and block-selection conditions are predicated/masked.

The selected 8K and 64K dK/dV variants both use 255 registers, 61,440 B dynamic
shared memory, a 168 B stack frame, 172 B spill stores, and 164 B spill loads.
Their PTX differs only in M-dependent reverse-mask stride constants. dQ uses
242 registers with no ptxas spills in the selected variant. No `atom` PTX
instruction exists in dQ or dK/dV; each dK/dV CTA owns its output block and
accumulates locally before one vectorized store. Thus atomics and a
length-dependent spill transition are ruled out for this configuration.

The high register and shared-memory footprints imply a low static residency
ceiling for both kernels. Achieved occupancy, eligible/issued warps, and stall
reasons remain unmeasured, so no stronger occupancy claim is made.

## Thermal and clock control

The sustained control run sampled GPU state every 200 ms (200 samples). SM
clock median/max was 1785/1785 MHz, memory clock stayed at 2619 MHz, temperature
ranged 30-45 C, and power ranged 60.28-368.86 W. Hardware slowdown, hardware
thermal slowdown, and software thermal slowdown were never active. Software
power cap was observed on some samples, but the SM clock remained at its 1785
MHz application maximum. Every Nsight collection also passed an idle gate with
no compute process and 0% utilization. Thermal or clock throttling does not
correlate with the cliff in these runs.

## Nsight Compute limitation

Nsight Compute 2025.1.1 connected to the intended Python process, then failed
with `ERR_NVGPUCTRPERM`. Driver state is `RmProfilingAdminOnly=1`. No `.ncu-rep`
could be created, and no sudo, driver, CUDA, or system setting was changed.

Therefore achieved occupancy, active/eligible/issued warps, hardware register
spill traffic, SM/tensor utilization, DRAM/L2 throughput and hit rates, memory
transaction efficiency, instruction mix, warp stall reasons, and cache-locality
metrics are **open questions**, not inferred measurements. The exact probe and
error are in `ncu-permission-probe-raw.txt`.

## Conclusion status

**Measured evidence:** dK/dV contains an O(T^2/BS) mask scan; the kernel alone
accounts for the cliff; CPU gaps and other launches remain linear; selection
skew worsens the tail; no atomics exist; compile resources are invariant from
8K to 64K; clocks are stable with no thermal/hardware slowdown.

**Supported inference:** the ownership scheme and reverse query scan are the
primary cause, with selection-induced CTA imbalance as a secondary cause.

**Open:** exact stall breakdown, achieved occupancy, tensor/SM utilization,
cache hit rates, DRAM/L2 traffic, and memory efficiency require administrator
authorization for NVIDIA performance counters. These missing counters could
refine the mechanism within each scan iteration, but they do not change the
directly observed quadratic iteration count or kernel-level timing attribution.

Phase 2B stops here. No optimization or Triton kernel change was made.

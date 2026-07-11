# Phase 2D Design Decision

## Decision summary

Select exactly one Phase 3 prototype:

> **A1: deterministic compact reverse-query map with unchanged KV-block-owned
> dK/dV math and no splitting.**

The prototype targets only BF16, B=1, Hq=64, Hkv=4, GQA=16, Dqk=192,
Dv=128, block size 64, top-k 16, unique active block IDs, causal attention,
uniform/fixed selection, and T=32K or 64K. T=16K is the adjacent regression
control. It does not change dQ, forward, public dispatch, duplicate behavior,
or GQA<16 support.

This is a design decision only. No production kernel code is included.

## Evidence to explain

FLA dQ launches one CTA per `(query, value tile, KV head)` and loops over at
most 16 selected blocks. Its selected-block work is O(T*Hkv*topk), and measured
time remains linear: 6.959, 14.220, 28.864, and 59.700 ms at 8K-64K.

FLA dK/dV launches one CTA per `(value tile, KV block, KV head)`. CTA `s` scans
every query from `s*64` through T and tests a dense reverse mask. Predicate work
is `4*64*sum(1..T/64)`, or 2.1M, 8.4M, 33.6M, and 134.3M iterations. Productive
selected occurrences remain only 0.49M, 1.02M, 2.07M, and 4.16M. The scan to
useful-work ratio consequently reaches 32.27x at 64K, while dK/dV time grows
12.187, 24.816, 63.366, and 206.249 ms.

Variable counts remove 47% of productive 64K occurrences but reduce dK/dV only
3.1%, directly isolating the scan floor. Sink selection increases dK/dV to
350.9 ms by concentrating useful work in a small number of long-lived CTAs.
There are no atomics in the current dK/dV PTX, GPU launch gaps are negligible,
8K and 64K compile resources are unchanged, and clocks do not throttle.

Phase 2C provides the external check. At equal D and GQA16, compact-list FSA
crosses FLA between 16K and 32K and is 2.92x faster at 64K including reverse
preprocessing. FSA cannot execute the paper's unequal Dqk/Dv shape, so the
strongest valid public baseline for the selected uniform paper cases remains
the unchanged FLA baseline itself: 91.184 ms at 32K and 271.891 ms at 64K.

## Track A: GQA16 long-context designs

### A1. Compact reverse map, one owner CTA per KV block

Construct a CSR-like mapping:

- `offsets[B,Hkv,num_kv_blocks+1]`, int32.
- `query_ids[num_active_occurrences]`, int32.
- Entries are grouped by `(batch, KV head, selected KV block)` and ordered by
  `(query position, active slot)`.

The dK/dV grid and output ownership remain `(NV, num_kv_blocks, B*Hkv)`. Each
CTA loads K/V for its block once, then loops only over its slice of `query_ids`.
The existing FP32 accumulators, four dot products, causal token mask, and final
BF16 stores remain structurally unchanged.

- **Shapes helped:** T>=32K, GQA16, sparse top-k, especially variable counts;
  Dqk/Dv may differ because the existing body already supports 192/128.
- **Shapes harmed:** 8K and shorter, large top-k approaching all blocks, or tiny
  batches where mapping setup dominates. Hot sink blocks still create a tail
  because this first version does not split an owner CTA.
- **Compute:** reverse preprocessing is O(T*Hkv*topk); dK/dV predicate and math
  work becomes O(active occurrences), not O(T^2/BS). Productive dot work is
  unchanged.
- **Memory traffic:** at 64K fixed selection, read the existing 32 MiB int64
  index tensor and write/read about 15.9 MiB of int32 query IDs plus negligible
  offsets. This replaces a 256 MiB dense reverse mask and 134.3M byte-mask
  probes. Q/dO/LSE/delta traffic for productive occurrences is unchanged.
- **Atomics:** none in dK/dV. Research preprocessing may use library primitives,
  but the selected deterministic prototype sorts unique composite keys rather
  than depending on floating-point atomic accumulation.
- **Workspace:** persistent query list about 15.9 MiB and offsets about 16 KiB
  at 64K. A research `torch.sort` construction may transiently require roughly
  100-200 MiB for int64 composite keys, values, and sorted outputs; peak must be
  measured rather than assumed.
- **Preprocessing:** build valid `(destination, query, slot)` records, sort by a
  unique composite int64 key, and derive offsets. The sort is intentionally a
  replaceable research mechanism; its full time is charged to end-to-end.
- **Determinism:** deterministic because the composite key includes destination,
  query, and slot, and dK/dV consumes that fixed order. No floating atomic order
  is introduced.
- **Correctness risks:** active-prefix handling, invalid/future IDs, partial
  causal blocks, variable counts, unsorted IDs, int32 offsets, varlen batches,
  and matching the current query-head-to-KV-head mapping. Unique IDs make slot
  order mathematically irrelevant, but the map still records it.
- **SM90 Triton feasibility:** high. Indirect query loads and dynamic loop bounds
  already exist in comparable public code. The existing WGMMA dot shapes remain
  valid. The experimental preprocessing may initially use PyTorch GPU tensor
  operations rather than a new production Triton sort.
- **Complexity:** medium. One experimental preprocessing helper and one alternate
  dK/dV entry are required; the mathematical body is retained.
- **Strongest competing baseline:** unchanged FLA for paper uniform 32K/64K;
  FlexAttention for paper local/sink 64K; FSA for equal-D long contexts.

### A2. Compact reverse map plus split partial dK/dV

Split a hot KV block's query list into fixed-size segments. Each CTA produces
FP32 partial dK/dV, followed by a deterministic reduction per KV block.

- **Shapes helped:** sink-heavy and high-hit blocks at 32K/64K; multi-batch
  workloads with severe list-length skew.
- **Shapes harmed:** uniform/short cases, where partial stores and reduction add
  work without removing a tail.
- **Compute/traffic:** useful attention compute stays O(T*topk), but every split
  writes and rereads `BS*(Dqk+Dv)` partial elements. A 64x320 FP32 partial is
  80 KiB. Splitting all 4.16M occurrences into groups of 256 would create about
  16K partials and roughly 1.25 GiB of partial traffic/workspace, so splitting
  must be limited to hot blocks.
- **Atomics:** none if partials are reduced in a fixed second kernel.
- **Workspace:** proportional to number of selected splits, potentially large.
- **Preprocessing:** A1 map plus per-block split counts and prefix offsets.
- **Determinism:** strong with fixed split boundaries and reduction order.
- **Correctness risks:** summation-order error, partial initialization, final
  cast, split tails, and exact accumulation of every query occurrence.
- **SM90 feasibility:** high; ordinary multi-CTA partial/reduction structure.
- **Complexity:** high compared with A1.
- **Strongest baseline:** Flex for paper sink/local, FSA for equal-D sink.

This is a likely second experiment only if A1 removes the uniform cliff but
leaves the measured sink tail.

### A3. Query-centric dK/dV with atomic accumulation

Launch from query/selected-block work so only useful pairs execute, then
atomically accumulate contributions into global dK/dV.

- **Shapes helped:** sparse uniform patterns with small D and little destination
  reuse; it avoids reverse preprocessing and exposes abundant query parallelism.
- **Shapes harmed:** sink-heavy selections, Dqk192/Dv128, block size 64, and any
  case with popular KV blocks.
- **Compute/traffic:** useful math is O(T*topk), but direct output accumulation
  exposes `BS*(Dqk+Dv)=20,480` gradient elements per selected occurrence. Even
  grouping 16 queries per CTA leaves billions of global atomic updates at 64K.
- **Atomics:** very high FP32 contention; sink patterns serialize on the same
  cache lines. BF16 atomics would add accuracy risk and are not proposed.
- **Workspace:** low if direct atomics are used; optional staging restores a
  partial-buffer design.
- **Preprocessing:** none beyond existing indices.
- **Determinism:** weak because floating atomic order varies.
- **Correctness risks:** nondeterministic rounding, causal/partial masks, missed
  or duplicate updates, and atomic dtype support.
- **SM90 feasibility:** technically feasible but unlikely competitive for these
  output tile sizes.
- **Complexity:** medium implementation, high validation burden.
- **Strongest baseline:** unchanged FLA on uniform paper shapes and Flex on
  local/sink shapes.

This is rejected as the first prototype.

### A4. Dense-mask ownership with bucketing or persistent scheduling

Keep the current dense reverse mask and assign KV blocks by expected work using
count buckets, a persistent work queue, or both.

- **Shapes helped:** sink-heavy or otherwise imbalanced lists where CTA tail
  time dominates.
- **Shapes harmed:** uniform long contexts; every block still performs the
  quadratic scan. Persistent scheduling also gives little benefit when the grid
  already has thousands of CTAs and each CTA is resource-heavy.
- **Compute/traffic:** unchanged 134.3M mask probes at 64K; only scheduling order
  changes. Bucketing adds count reads and queue traffic.
- **Atomics:** a persistent queue needs a small integer work-counter atomic;
  output accumulation remains non-atomic.
- **Workspace:** per-block counts/bucket IDs and possibly a work queue, small
  compared with the dense 256 MiB mask.
- **Preprocessing:** histogram/count and bucket construction, O(T*topk).
- **Determinism:** output deterministic while one CTA owns each block; work order
  may vary but does not change accumulation order inside a CTA.
- **Correctness risks:** task duplication/omission and queue termination, not
  attention math.
- **SM90 feasibility:** high.
- **Complexity:** medium for bucketing, high for a robust persistent scheduler.
- **Strongest baseline:** Flex on sink/local paper shapes.

This may complement A1/A2, but alone it cannot answer or fix the scaling cliff.

## Track B: GQA1/2/4/8 designs

### Failure mechanism

The current KV-owned kernel represents a query position as G shared query heads.
Its dV update is `[BS,G] @ [G,Dv]`, and its dK update is `[BS,G] @ [G,Dqk]`.
Triton's `tl.dot` requires the reduction dimension to be at least 16 for this
SM90 lowering. G=1,2,4,8 therefore fails at compilation rather than merely
running slowly. Forward and dQ do not use G as this problematic reduction and
already pass the independent oracle.

FSA is the strongest valid public baseline for all equal-D small-GQA regimes.
At uniform/fixed 64K including reverse preprocessing it measures 9.1, 13.7,
23.0, and 41.5 ms for GQA1,2,4,8. Any Track B prototype must be compared with
those numbers, not only with an artificially padded FLA path.

### B1. Pad G to 16 inside the current layout

Mask-load G valid heads and fill the remaining lanes with zero before dot
products.

- **Shapes helped:** GQA8 first, possibly GQA4; short implementation path and no
  new global workspace.
- **Shapes harmed:** GQA1/2 and long contexts. Tensor-core work inflates by
  16/G: 16x, 8x, 4x, and 2x for G=1,2,4,8.
- **Compute/traffic:** dot compute is padded; global Q/dO loads can remain masked
  to G valid heads, but register/shared tiles occupy 16 lanes.
- **Atomics/workspace:** none and no additional global workspace.
- **Preprocessing:** unchanged dense reverse mask unless paired with A1.
- **Determinism:** same as current kernel.
- **Correctness risks:** invalid lanes must contribute exactly zero to p, dS,
  dK, and dV; LSE/delta loads and output-head mapping must never address padding.
- **SM90 feasibility:** high and minimal.
- **Complexity:** low.
- **Strongest baseline:** FSA, especially difficult to beat at GQA1/2.

This is a useful compile-enablement control, not the preferred performance
architecture.

### B2. Group multiple active query positions so P*G >= 16

Use a compact KV-block reverse list and batch `P=ceil(16/G)` query positions in
one tile. Flatten `(query position, shared query head)` into a 16-or-larger dot
dimension while retaining per-query LSE, delta, and causal masks.

- **Shapes helped:** GQA1/2/4/8 at medium/long T, especially when lists contain
  enough entries to fill groups. It performs useful rather than dummy lanes.
- **Shapes harmed:** short sequences, very low per-block hit counts, and list
  tails that require padding; irregular query gathers can reduce coalescing.
- **Compute/traffic:** O(active occurrences*G) useful math, with at most one
  partially padded group per KV block/split. Q/dO/LSE/delta are gathered from P
  positions; K/V remain resident per owner CTA.
- **Atomics:** none with one owner or deterministic split partials.
- **Workspace:** A1-style reverse IDs/offsets; optional split partials only if
  needed for load balance.
- **Preprocessing:** compact map construction O(T*Hkv*topk).
- **Determinism:** strong with sorted query IDs and fixed grouping.
- **Correctness risks:** each lane needs its own query position, head, LSE,
  delta, and token-causal predicate; flattening must not mix independent
  softmax rows. Tail masks are critical.
- **SM90 feasibility:** high. P*G=16 creates tensor-core-compatible M/N and K
  dimensions and resembles the measured FSA active-query batching strategy.
- **Complexity:** high; it changes tile geometry and pointer construction.
- **Strongest baseline:** FSA for every GQA1/2/4/8 case.

This is the most promising Track B architecture after A1 establishes the shared
reverse-map substrate.

### B3. Elementwise outer products and non-dot reduction

Keep qK and dO*V reductions over D where possible, but replace the G-reduction
dK/dV dots with broadcast multiply plus explicit `tl.sum`, or replace all
G-shaped dots if the output dimension also prevents lowering.

- **Shapes helped:** GQA1/2 with D=64/128 where padding waste is worst and the
  number of scalar lanes is small.
- **Shapes harmed:** GQA8/16 and Dqk192, where losing tensor-core paths increases
  instruction count and register pressure.
- **Compute/traffic:** mathematically useful FLOPs only, but CUDA-core
  multiply/reduction replaces WGMMA for part of the kernel. Global traffic is
  unchanged from the ownership scheme used.
- **Atomics/workspace:** none and no new workspace beyond the reverse structure.
- **Preprocessing:** current mask or A1 map.
- **Determinism:** deterministic within one owner CTA.
- **Correctness risks:** FP32 reduction order, explicit mask broadcasting,
  overflow of live BSxD accumulators, and compiler-generated scalarization.
- **SM90 feasibility:** high for compilation, uncertain for performance.
- **Complexity:** medium.
- **Strongest baseline:** FSA.

### B4. Alternative dot layout or packing independent heads

Transpose/re-tile so G is an output/batch axis rather than the reduction axis,
or pack multiple KV heads into a nominal width of 16.

- **Shapes helped:** potentially GQA8, regular multi-KV-head inputs, and equal
  dimensions.
- **Shapes harmed:** GQA1/2 and Hkv values that do not fill a tile. Independent
  KV heads cannot be placed in one reduction without block-diagonal zeros or
  they mathematically mix gradients.
- **Compute/traffic:** padding/block-diagonal layouts add wasted operations and
  may reload K/V for packed heads. A valid layout still needs a separate
  reduction for dK/dV contributions.
- **Atomics:** none if outputs remain independently owned; otherwise packing can
  force partials or atomics.
- **Workspace:** layout-dependent packing/partial buffers.
- **Preprocessing:** head-pack descriptors plus reverse maps.
- **Determinism:** achievable with fixed packs and reductions.
- **Correctness risks:** highest among Track B options: accidental cross-head
  mixing, incorrect GQA mapping, padded-lane leakage, and complex tail masks.
- **SM90 feasibility:** possible but requires TTGIR/PTX validation per shape.
- **Complexity:** very high.
- **Strongest baseline:** FSA.

This is not selected without evidence that B2 cannot achieve acceptable gather
efficiency.

### B5. Query-centric small-GQA atomics

Process each query/selected block directly and atomically update dK/dV. Small G
reduces per-query math but not the `BS*(Dqk+Dv)` destination surface.

- **Shapes helped:** perhaps GQA1 with small D and diffuse selections.
- **Shapes harmed:** sink-heavy selection, D>=128, and block size 64.
- **Compute/traffic:** useful math only but billions of potential output atomics
  at 64K unless substantial local grouping is added.
- **Atomics:** high-contention FP32; nondeterministic.
- **Workspace/preprocessing:** minimal without staging.
- **Determinism/correctness risks:** floating-order variation and duplicate or
  missed updates are material concerns.
- **SM90 feasibility:** technically high, performance confidence low.
- **Complexity:** medium.
- **Strongest baseline:** FSA.

Rejected as the initial small-GQA direction.

## Duplicate-index decision

Duplicates are **not invalid input** under the established API contract and
must not be silently deduplicated. The mathematical domain is an ordered
multiset: every active slot introduces another softmax occurrence, and dK/dV
must accumulate every occurrence. Deduplication would change the denominator,
O, and all gradients.

The performance contract for the first prototype remains explicitly restricted
to unique active IDs. Existing duplicate expected-failure tests remain intact.
No duplicate repair is mixed into A1.

A later correctness repair should naturally preserve multiplicity by emitting
one reverse-list entry per `(query, active slot)`. Duplicate entries then cause
the owner CTA to recompute and accumulate that occurrence again using the LSE
from the duplicate-aware forward. Slot is already part of the proposed
composite sort key, so the data structure can support this later without
deduplication. That behavior must be enabled only with dedicated duplicate
tests and performance measurements.

## Selected prototype specification

### Falsifiable hypothesis

For the restricted paper shape and unique uniform/fixed indices, replacing the
dense reverse-mask scan with a deterministic compact query list will reduce
end-to-end backward latency, including map construction, by at least 10% at
both 32K and 64K. The improvement must come primarily from dK/dV duration and
must not require atomics, split partials, or changes to dQ.

If end-to-end improves but dK/dV kernel time does not, or if preprocessing
consumes the saved time, the hypothesis is false for this construction.

### Minimal change

1. Add a research-only reverse-map helper using GPU tensor operations and a
   deterministic composite-key sort.
2. Add an experimental alternate dK/dV entry that accepts offsets/query IDs and
   changes only the current `for i in range(i_s*BS,T)` loop to iterate mapped
   query IDs. Retain the existing dot body, accumulators, grid, and stores.
3. Invoke it only from a Phase 3 experiment harness or explicit experimental
   flag. Do not alter the default public dispatch.

No forward, dQ, gate, compression, sliding, autograd contract, or production
kernel replacement is in scope.

### Initial shape set

- Target: T=32K and 64K.
- Adjacent control: T=16K.
- Fixed: B=1, Hq=64, Hkv=4, GQA=16, Dqk=192, Dv=128, BS=64, top-k=16,
  BF16, causal, uniform, fixed counts, sorted unique IDs.
- Explicitly excluded: GQA<16, duplicates, variable counts, unsorted IDs,
  local/sink patterns, varlen batches, BS32, other dimensions, and NV>1.

### Correctness gate

Before performance is accepted:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n research python -m phase1.run_correctness
CUDA_VISIBLE_DEVICES=0 conda run -n research pytest -q phase1/test_expected_failures.py -rxX
```

- O relative RMSE <=1.5%; dQ/dK/dV <=2.0%.
- The GQA16 target-shape case must pass all components over all three seeds.
- High-precision oracle gradcheck/finite differences must remain passing.
- GQA1/2/4/8 and duplicate cases must remain expected/explicit failures, not
  accidental passes or new uncontrolled errors.
- Experimental outputs must also be compared directly with unchanged FLA for
  the exact 16K/32K/64K benchmark tensors.

### Performance success criteria

All timings include reverse preprocessing and use the existing idle gate,
warm-up procedure, and deterministic seeds.

- 32K uniform/fixed end-to-end <=82.066 ms (10% below 91.184 ms).
- 64K uniform/fixed end-to-end <=244.702 ms (10% below 271.891 ms).
- 16K adjacent control <=41.846 ms (no unexplained regression >5% from
  39.854 ms).
- dQ median must remain within 5% of its unchanged baseline because it is not
  modified.
- Peak incremental memory must not exceed the 3,088 MiB paper 64K baseline;
  persistent reverse workspace should be below 64 MiB after temporary sort
  buffers are released.
- Run at least three independent benchmark repetitions after compilation
  warm-up; every repetition must meet the direction of improvement, aggregate
  median must meet the thresholds, and CV should not exceed the Phase 2A/2C
  baseline by more than two percentage points.

The public-baseline rule is satisfied on the selected uniform target because
unchanged FLA is faster than the valid Flex comparator at 32K/64K and FSA does
not support Dqk192/Dv128.

### Rollback plan

- Keep the original dK/dV function and dispatch byte-for-byte available.
- Isolate the map helper, experimental kernel symbol, and harness selection in
  separate changes.
- Do not modify serialized artifacts, public signatures, autotune keys, or the
  default code path.
- If correctness, end-to-end thresholds, workspace, or 16K regression criteria
  fail, remove the experimental call/helper and retain the Phase 2 baseline.
- Preserve all raw failed measurements; do not tune around a failed hypothesis
  before reviewing whether preprocessing or owner-CTA imbalance caused it.

### Profiler metrics expected to change

Nsight Systems measurements expected in the successful case:

- dK/dV median falls materially; dQ and delta durations remain unchanged.
- Dense mask zero-fill/scatter launches disappear and reverse sort/offset
  launches appear.
- Total preprocessing plus dK/dV meets the end-to-end thresholds.
- GPU launch gaps and CPU submission overhead remain a small fraction.
- 32K/64K dK/dV scaling approaches active-occurrence scaling rather than the
  measured quadratic predicate count.

With performance-counter permission, Nsight Compute expectations are:

- Dynamic mask-loop instructions and mask-byte loads fall by roughly the
  16.27x/32.27x scan-to-active ratios at 32K/64K.
- Branch/predicate and memory-dependency stalls decline.
- Tensor-core-active fraction and eligible/issued warp ratio rise because a
  greater fraction of loop iterations performs dots.
- Total DRAM/L2 read traffic falls despite int32 query-ID loads; Q/K/V traffic
  per productive occurrence stays similar.
- Atomic counters remain zero in dK/dV.
- Registers, static shared memory, occupancy ceiling, and spill allocation stay
  approximately unchanged because the dot body and tile shapes are retained.
- CTA-duration imbalance may remain or worsen for sink-heavy lists; that is an
  explicit open issue for A2, not a success requirement of this uniform-only
  prototype.

Hardware counters remain administratively restricted on this machine, so Phase
3 must distinguish expected counter changes from measurements actually
available. Nsight Systems timing, launch geometry, generated PTX, workspace,
and static ptxas resources are sufficient to accept or reject A1's primary
hypothesis.

## Approval boundary

Phase 2D ends with this document. Starting A1, editing any Triton kernel, or
adding the research reverse-map implementation requires explicit Phase 3
approval.

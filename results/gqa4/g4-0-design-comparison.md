# GQA4 dK/dV Design Comparison

## Fixed target

The initial implementation target is `B=1`, `Hq=16`, `Hkv=4`, `G=4`,
`Dqk=192`, `Dv=128`, `BS=64`, `topk=16`, BF16 inputs, FP32
accumulation, causal fixed-index selection, and unique active block IDs on
SM90. Forward and the existing dQ kernel remain unchanged.

For one reverse-map edge and one value tile (`NV=1`), the useful GQA4 dot
work is:

| Operation | Shape | Useful MACs |
|---|---:|---:|
| score | `[64,256] x [256,4]` | 65,536 |
| dV | `[64,4] x [4,128]` | 32,768 |
| dP | `[64,128] x [128,4]` | 32,768 |
| dK | `[64,4] x [4,256]` | 65,536 |
| total | | 196,608 MACs / 393,216 FLOPs |

The logical per-edge Q/dO/LSE/delta input traffic is 3,104 bytes: 2,048
bytes Q, 1,024 bytes dO, and 32 bytes LSE plus delta. K and V add 32,768
and 16,384 bytes per owning program load respectively; output dimensions and
stores do not depend on the padding choice.

## Candidate A: pad G from 4 to 16

Load the four real query-head lanes and twelve masked zero lanes. Use `+inf`
LSE, zero delta, and explicit valid-lane masks for padded probability lanes.
Both failing dots then have a legal reduction dimension of 16.

- **Operations:** 786,432 MACs / 1,572,864 FLOPs per edge across the four
  dots. This is 4x the G-dependent arithmetic, adding 589,824 MACs or
  1,179,648 FLOPs; 75% of head-lane work is padding.
- **Loads/stores:** Q/dO/LSE/delta tile traffic grows from 3,104 to 12,416
  bytes, an extra 9,312 bytes per edge. Logical dK/dV stores are unchanged.
- **Workspace:** no padding workspace and no new global buffer.
- **Synchronization/atomics:** no new launches, synchronization, reductions,
  or atomics. KV-block ownership is retained.
- **Numerics:** algebraically identical in exact arithmetic. BF16 dot inputs
  and FP32 accumulators are retained. Padded terms are exactly zero, but
  compiler lowering and accumulation ordering still require oracle tests.
- **Resource risk:** padded live tiles can increase registers and shared
  memory. The frozen Track B experiment compiled a related padded kernel and
  exposed approximately 252-253 registers/thread and 57,600 bytes dynamic
  shared memory from compiler/Nsight static metadata. These are static facts,
  not achieved occupancy measurements.
- **Implementation risk:** medium. Masking, padded LSE, partial `Dqk=192`
  within `BK=256`, and causal boundaries must all be tested.

The frozen Track B negative experiment is supporting correctness evidence,
not the oracle: its padded GQA1/2/4/8 path passed 48/48 cases. It was slower
than FSA on seven of eight common equal-D configurations, including GQA4 at
8K and 32K. That performance result prevents reusing Track B as a claimed
optimization, but it does not invalidate padding as the smallest
correctness-first mechanism for the unequal `Dqk=192`, `Dv=128` target.

## Candidate B: explicit vector/FMA reduction

Keep the legal score and dP `tl.dot` operations. Replace only dV and dK with
four explicitly unrolled outer-product/FMA steps over the real G lanes.

- **Operations:** retains the 196,608 useful MACs per edge; dV plus dK account
  for 98,304 explicit MACs. No padded arithmetic.
- **Loads/stores:** retains the logical 3,104 bytes of Q/dO/LSE/delta traffic
  and unchanged outputs.
- **Workspace:** none.
- **Synchronization/atomics:** none beyond the existing KV-owned program.
- **Numerics:** deterministic FP32 accumulation, but the four-step order may
  differ from dot lowering and therefore has a distinct rounding signature.
- **Resource risk:** an unrolled outer product may create large live tiles.
  A naive broadcast followed by `tl.sum` would materialize up to
  `64*4*128=32,768` and `64*4*256=65,536` elements, so that formulation is
  specifically excluded.
- **Implementation risk:** medium-high. Triton lowering, vectorization,
  instruction count, and resource use are not yet demonstrated for this
  shape. It also gives up tensor-dot lowering for the two affected products.

This candidate is attractive only if padded G=16 fails correctness, compile,
or resource gates.

## Candidate C: staged partial reduction

Split reverse-query edges into chunks, write FP32 partial dK/dV buffers, then
reduce them deterministically in a second kernel.

- **Operations:** useful attention work plus a separate partial-buffer
  reduction.
- **Loads/stores:** at least one global partial write and read, approximately
  twice the partial-buffer size, in addition to existing traffic.
- **Workspace:** per split, using logical dimensions,
  `B*H*M*BS*(Dqk+Dv)*4` bytes. At `T=193`, `M=4`, this is 1,310,720 bytes
  (1.25 MiB). At 64K, `M=1024`, it is 335,544,320 bytes (320 MiB) per split.
  Using the full `BK+BV=384` tile would be larger.
- **Synchronization/atomics:** at least one extra launch and a global kernel
  boundary. A deterministic reduction avoids atomics; an atomic variant adds
  contention and nondeterminism.
- **Numerics:** deterministic only with a fixed staged reduction order;
  accumulation order differs from the baseline.
- **Implementation risk:** high. It adds workspace, lifetime management, a
  second kernel, and more failure modes without addressing a demonstrated
  need beyond the four-lane dot restriction.

## Selection for G4-2A

Select **Candidate A, masked zero padding from G=4 to GP=16**, for one
correctness-first prototype.

The prototype should be isolated behind an explicit development selector and
restricted to the fixed target above. It should reuse the unchanged forward,
dQ, and deterministic reverse-map construction. It must not change the frozen
GQA16 A1 path, dispatcher, upstream FLA path, independent oracle, or Track B.

Initial gates:

1. Compile without PyTorch/dense fallback; independently verify every reverse
   edge exactly once.
2. Compare O, dQ, dK, and dV to the unchanged Phase 1 oracle for seeds 17,
   41, and 97 with the existing thresholds.
3. Cover partial causal blocks, fixed/variable counts, sorted/unsorted unique
   indices, and uniform/local/sink-heavy patterns. Duplicate active IDs remain
   outside the contract.
4. Run the frozen GQA16 regression suite and recheck frozen hashes.
5. Only after correctness, measure post-warm-up total backward, preprocessing,
   and workspace. Padding is not presumed faster.

Rollback is deletion or disabling of the isolated GQA4 development path; the
original FLA and GQA16 paths remain byte-identical and callable.

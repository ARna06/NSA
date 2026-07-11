# Phase 3.1 A1 Memory Ledger

## Decision

The unchanged 3,088 MiB (`3,238,002,688` byte) peak-allocated ceiling is
satisfied after one change. The remediated path defers construction of the
unchanged reverse map until the unchanged dQ path has returned. No Triton
kernel, tensor dtype, map representation, mathematical operation, tolerance,
or ceiling changed. The original A1 path remains callable through
`variant="original"`; remediation requires `variant="deferred_map"` and the
explicit `a1_deferred_reverse_map` development flag.

Three post-warmup 64K repetitions were bit-for-bit stable:

| Path | Peak incremental allocated | MiB | Ceiling margin |
|---|---:|---:|---:|
| Unchanged FLA | 3,238,002,688 | 3,088.000 | 0 bytes |
| Original A1 | 3,254,673,920 | 3,103.899 | -16,671,232 bytes |
| Deferred-map A1 | 3,238,002,688 | 3,088.000 | 0 bytes |

The original Phase 3 uniform artifact reported 3,254,796,800 bytes, or a
16.016 MiB miss commonly rounded to 16.02 MiB. The original local and sink
artifacts reported 3,254,673,920 bytes. Under the required stricter protocol
that clears temporary references, all three new repetitions reproduce the
underlying map-lifetime overrun at 16,671,232 bytes (15.899 MiB). The 122,880
byte difference in the earlier uniform result is benchmark-state
contamination, not A1 workspace, and is reported as a protocol discrepancy.
It does not affect either pass/fail result.

## Measurement Protocol

For every path, the harness first compiled and executed the complete shape,
then synchronized, deleted returned tensors, ran Python garbage collection,
emptied unused cache blocks, synchronized, and reset CUDA peak statistics.
One iteration was executed and synchronized before reading current and peak
allocated and reserved memory. Returned gradients and the persistent map were
kept alive until the readings were taken. They were then released and the
allocator was checked again. `CUDA_VISIBLE_DEVICES=0` was used throughout.

The criterion remains peak **allocated** memory. Peak reserved memory is also
in `memory-measurements.csv`, but was not substituted into the criterion.
Compilation occurs before all measurements. After cleanup, every repetition
starts with 3,978,297,344 allocated and 3,980,394,496 reserved bytes.

## Persistent Tensor Ledger At 64K

| Ownership | Tensor | Shape/dtype | Bytes | MiB |
|---|---|---|---:|---:|
| Input | Q | `[1,65536,64,192]` BF16 | 1,610,612,736 | 1,536 |
| Input | K | `[1,65536,4,192]` BF16 | 100,663,296 | 96 |
| Input | V | `[1,65536,4,128]` BF16 | 67,108,864 | 64 |
| Input | dO | `[1,65536,64,128]` BF16 | 1,073,741,824 | 1,024 |
| Selection | indices | `[1,65536,4,16]` int64 | 33,554,432 | 32 |
| Selection | counts | `[1,65536,4]` int64 | 2,097,152 | 2 |
| Saved forward | O | `[1,65536,64,128]` BF16 | 1,073,741,824 | 1,024 |
| Saved forward | LSE | `[1,65536,64]` FP32 | 16,777,216 | 16 |
| **Measurement base** | | | **3,978,297,344** | **3,794** |

These are live before backward and are excluded by the fixed incremental
workspace calculation. Inputs, outputs, and saved forward tensors are
identical for baseline, original A1, and remediated A1.

## Backward Allocation Ledger

| Allocation | Baseline | A1 | Bytes | Lifetime/role |
|---|---:|---:|---:|---|
| Delta | yes | yes | 16,777,216 | FP32 preprocess output |
| dQ extent-one staging | yes | yes | 1,610,612,736 | BF16 `[1,*Q]` partial buffer |
| dQ reduced output | yes | yes | 1,610,612,736 | BF16 `sum(0)` output |
| Baseline reverse mask | yes | no | 268,435,456 | bool `[1,T,4,1024]`, built after dQ |
| Reverse-map offsets | no | yes | 16,400 | int32 `[1,4,1025]` |
| Reverse-map query IDs | no | yes | 16,654,336 | int32, 4,163,584 valid edges |
| dK extent-one staging | yes | yes | 100,663,296 | BF16 `[1,*K]` partial buffer |
| dK reduced output | yes | yes | 100,663,296 | BF16 `sum(0)` output |
| dV output | yes | yes | 67,108,864 | BF16 output |

The dQ moment is exactly `16 + 1536 + 1536 = 3088 MiB`. Baseline constructs
its 256 MiB reverse mask only after this moment, so its later dK/dV live set is
smaller. Original A1 retained 16,670,736 map bytes across dQ, producing a
16,671,232 byte increase after 496 bytes of allocator rounding. Remediated A1
constructs the map after dQ; its later dK/dV and map-build peaks remain below
the unchanged 3,088 MiB dQ peak.

## Temporary And Padding Accounting

- Reverse-map construction has a measured standalone peak of 277,348,864
  bytes in the original uniform artifact. It comprises int64 edge keys,
  filtering/index tensors, stable-sort output/workspace, histogram/cumsum
  temporaries, and the final int32 CSR tensors. Only 16,670,736 bytes persist.
- Map storage is proportional to valid edges plus KV-block owners:
  `4 * (E + B*Hkv*(ceil(T/64)+1))` bytes. The overrun was therefore
  sequence/edge proportional, not a fixed allocation.
- No global padding tensor exists. `BK=256` pads the 192-wide tile only inside
  Triton; it does not allocate a padded Q/K/dK buffer.
- There are no materialized cast buffers. FP32 attention and gradient
  accumulators live in the kernels; delta is the explicit FP32 tensor above.
- The extent-one dQ and dK staging tensors and their `sum(0)` outputs are the
  materialized partial-gradient/reduction buffers. They were not changed.
- PyTorch/Triton compilation effects are excluded by warm-up. Reserved cache
  state is reported separately. Cleanup restores allocated memory to the same
  3,978,297,344-byte base after every path and repetition.
- No duplicate baseline/prototype structure is retained by the remediated
  measured iteration. No prebuilt map or baseline mask is held by the harness.

## Evidence Classification

The excess is an unnecessarily early retained tensor with edge-proportional
size. It is not caused by int64 map storage (the persistent map already uses
int32), a padded global buffer, a fixed allocation, or compilation warm-up.
Allocator rounding accounts for 496 bytes of the strict excess. The earlier
additional 122,880 bytes were harness-state contamination.

Only attempt 1 was required because it met the fixed ceiling. Correctness and
timing gates are recorded in `correctness.json` and `performance.csv`.

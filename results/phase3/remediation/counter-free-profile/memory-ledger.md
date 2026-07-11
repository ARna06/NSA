# Counter-Free Memory Ledger

## Evidence Rules

- **[directly measured]** allocator peaks and PyTorch profiler allocations.
- **[statically derived]** exact tensor sizes from shapes and dtypes.
- **[modeled]** lifetime sums and logical algorithm bytes.
- **[inferred]** explanations supported by the preceding evidence.

Reserved and allocated memory are never interchanged. The pre-fixed criterion
is peak incremental **allocated** memory.

## Approved 64K Persistent State

**[statically derived]** Live tensors before backward:

| Tensor | Bytes |
|---|---:|
| Q BF16 `[1,65536,64,192]` | 1,610,612,736 |
| K BF16 `[1,65536,4,192]` | 100,663,296 |
| V BF16 `[1,65536,4,128]` | 67,108,864 |
| dO BF16 `[1,65536,64,128]` | 1,073,741,824 |
| selected indices int64 | 33,554,432 |
| block counts int64 | 2,097,152 |
| saved O BF16 | 1,073,741,824 |
| saved LSE FP32 | 16,777,216 |
| **Base allocated** | **3,978,297,344** |

## Backward Structures

**[statically derived]** Common peak-producing allocations are delta FP32
16,777,216 bytes, dQ staging 1,610,612,736 bytes, and reduced dQ output
1,610,612,736 bytes. Their sum is exactly 3,238,002,688 bytes (3,088 MiB).

| Structure | Baseline | A1 |
|---|---:|---:|
| Dense bool reverse mask at 64K | 268,435,456 B | none |
| Reverse-map offsets | none | 16,400 B |
| Reverse-map query IDs | none | 16,654,336 B |
| dK staging | 100,663,296 B | 100,663,296 B |
| reduced dK | 100,663,296 B | 100,663,296 B |
| dV | 67,108,864 B | 67,108,864 B |

**[directly measured]** In three final post-compilation repetitions, baseline
and deferred-map A1 peak at exactly 3,238,002,688 incremental allocated bytes.
Original A1 peaks at 3,254,673,920 bytes. Deferred-map A1 peak incremental
reserved is 3,240,099,840 bytes and is not substituted into the criterion.
Raw readings are in `workspace-rerun.csv`.

**[inferred]** Original A1 retained its 16,670,736-byte persistent map across
the dQ reduction peak. Deferring construction removes this overlap. The map
format, kernel, and arithmetic are unchanged.

## 8K PyTorch Profiler Accounting

**[statically derived]** Persistent input/forward state is 497,287,168 bytes
(474.25 MiB). **[directly measured]** All four profiler cases peak at
902,037,504 allocated bytes (860.25 MiB), an incremental 386 MiB. This equals
the modeled 8K dQ lifetime: 2 MiB delta plus two 192 MiB dQ extents.

**[directly measured]** Profiler operator allocations include a 201,326,592
byte dQ reduction output and 12,582,912 byte dK reduction output. A1 also
records sort, nonzero, bincount, cumsum, scan, and temporary allocation events.
Detailed per-operator memory fields are in
`traces/pytorch/pytorch-profiler-summary.json`.

## Scaling Structures

**[statically derived]** Baseline mask sizes at 8K/16K/32K/64K are
4/16/64/256 MiB. A1 persistent map sizes are 1,976,336; 4,075,536;
8,273,936; and 16,670,736 bytes.

**[modeled]** At 64K the baseline makes about 134.35 million triangular bool
mask probes. A1 reads 16.65 MB of compact query IDs. Logical Q/K/V/dO traffic
models are documented in `shape-model.csv`; they are not measured DRAM bytes
and imply no cache-hit-rate claim.

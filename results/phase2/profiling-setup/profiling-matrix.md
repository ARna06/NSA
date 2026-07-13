# Controlled Profiling Matrix

## Performance contract

- BF16 inputs, fixed selection indices, causal selected attention.
- Active block IDs are unique; duplicate active blocks are excluded.
- B=1, Hq=64, Hkv=4, GQA=16, Dqk=192, Dv=128.
- Block size 64 and maximum top-k 16.
- Seeds are fixed as `9000 + T`.

## Headline matrix

The headline matrix contains 48 cases:

```text
T                 = 8K, 16K, 32K, 64K                 (4)
selection pattern = uniform, local-biased, sink-heavy (3)
block counts      = fixed, variable                    (2)
index order       = sorted, unsorted                   (2)
total             = 4 * 3 * 2 * 2 = 48
```

`fixed` means the maximum causally available count up to 16; early queries use
fewer blocks because unique future IDs are forbidden. `variable` deterministically
cycles from 1 through the causally available maximum. Sorted/unsorted modes contain
the same active set; unsorted mode rotates the active order. Pattern definitions:

- Uniform: deterministic rotated spans over all available blocks.
- Local-biased: newest blocks first before order normalization/rotation.
- Sink-heavy: block 0 plus the newest available blocks.

The generator validates causal range, active-ID uniqueness, and the requested
order property for every row in all 48 cases.

## Diagnostics

Two cases are explicitly tagged `diagnostic` and excluded from headline results:

- `diag_t2k_uniform_fixed_sorted`
- `diag_t4k_uniform_fixed_sorted`

The 2K dK/dV target completed a warm-up plus one NVTX-marked smoke iteration.
No Nsight trace or metrics were collected in Phase 2A.

Complete definitions and validation results are in `profiling-matrix.json` and
`profiling-matrix.csv`.

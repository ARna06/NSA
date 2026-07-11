# Track B Disposition

Track B remains a documented negative performance result. Its source, tests,
profiles, correctness results, benchmark results, and report were not modified
during Phase 3.1. It is not selected by default, and no additional Track B
optimization or dispatch logic was added.

FSA is the stronger valid public small-GQA baseline on seven of eight common
configurations. Track B wins only the pre-existing equal-D 8K, GQA8, uniform,
fixed-count configuration: 8.514 ms Track B wall total versus 11.889 ms FSA
wall total (`1.396x`). That isolated shape was not identified as a primary
target before observing the result. No post-hoc shape special case is created.

Track B remains useful only as evidence that padded GQA lanes remove the
original Triton compilation barrier while preserving correctness. Its padded
work loses materially to FSA over the rest of the verified matrix, including
all four 32K ratios. A1 remediation does not import, call, or dispatch to the
Track B implementation.

Preserved artifact/source checksums at remediation close:

| File | SHA-256 |
|---|---|
| `phase3/track_b/implementation.py` | `788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee` |
| `phase3/track_b/test_track_b.py` | `a7ee2156244be23196514a9473d16e0b98df747cea7b669d681b7c7e24026917` |
| `results/phase3/track-b/report.md` | `64ee810376539e768bed5a024213a34695afa9a4c45bfd22305ded480785d32f` |
| `results/phase3/track-b/summary.json` | `40f746ee8053da6206cdc4b3b2d4894aac0770f81091e0725378c5c62d1873b0` |

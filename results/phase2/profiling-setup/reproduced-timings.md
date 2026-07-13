# Reproduced Phase 1 Paper Targets

Procedure matches Phase 1: seed `9000 + T`, uniform fixed-index generator,
3 warm-up iterations, 10 measured CUDA-event samples, and the same stage launchers.
Each T ran in a fresh process after a recorded GPU-idle gate.

## Total backward distribution

| T | Median | p80 | p95 | Min | Max | CV | Phase 1 median | Delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | 20.251 ms | 20.709 ms | 20.777 ms | 19.355 ms | 20.807 ms | 2.84% | 19.597 ms | +3.33% |
| 16K | 39.395 ms | 40.884 ms | 41.525 ms | 38.870 ms | 41.691 ms | 2.58% | 40.022 ms | -1.57% |
| 32K | 93.813 ms | 94.665 ms | 95.149 ms | 90.489 ms | 95.444 ms | 2.04% | 92.259 ms | +1.68% |
| 64K | 271.802 ms | 272.218 ms | 272.727 ms | 270.856 ms | 272.948 ms | 0.22% | 271.734 ms | +0.03% |

## Stage medians

| T | Forward | Preprocessing | dQ | dK/dV | Total backward | Peak allocated |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | 4.058 ms | 0.723 ms | 6.960 ms | 12.164 ms | 20.251 ms | 996.3 MiB |
| 16K | 8.261 ms | 1.419 ms | 14.223 ms | 24.959 ms | 39.395 ms | 2000.5 MiB |
| 32K | 16.753 ms | 2.819 ms | 28.785 ms | 61.386 ms | 93.813 ms | 4033.0 MiB |
| 64K | 34.645 ms | 5.652 ms | 59.516 ms | 206.955 ms | 271.802 ms | 8194.0 MiB |

All five stages at all four lengths are within 10% of Phase 1. The maximum
absolute median difference is 3.33% (8K total backward). Raw samples, every
stage's median/p80/p95/min/max/CV, and comparisons are in
`reproduced-timings.json` and `reproduced-timings.csv`.

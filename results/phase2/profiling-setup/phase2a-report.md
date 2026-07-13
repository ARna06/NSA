# Phase 2A Report

Phase 1 is frozen by SHA-256 manifest, the outer branch is
`phase2a-profiling`, and the unchanged FLA baseline remains clean at `bd67af5`.
No Triton kernel was changed and no deep profiler collection was performed.

## Delivered

- Environment and repository report: `environment-report.md`
- Validated 48-case headline matrix and two diagnostics: `profiling-matrix.md`
- Reproduced timing table: `reproduced-timings.md`
- Variance analysis: `variance-analysis.md`
- Raw per-case samples and comparisons: `reproduced-timings.json`
- Exact proposed Phase 2B commands: `phase2b-profiler-commands.sh`
- Raw commands and GPU-state evidence under this directory

## Baseline agreement

All forward, preprocessing, dQ, dK/dV, and total-backward medians at 8K, 16K,
32K, and 64K agree with Phase 1 within 10%. The worst absolute stage delta is
3.33%. Headline total-backward medians are 20.251, 39.395, 93.813, and
271.802 ms respectively.

## Profiling readiness

Nsight Systems process-tree profiling is ready without sudo. Nsight Compute is
installed and its CLI works, but GPU counter collection is blocked for non-root
users by `RmProfilingAdminOnly=1`. Phase 2B NCU work requires an administrator to
change that policy; no driver, CUDA, clock, or system configuration was changed.

Phase 2A stops here. The full 48-case matrix was defined and validated, but only
the four Phase 1 headline reproductions and one unprofiled 2K diagnostic smoke
workload were executed. No deep profiling or optimization has begun.

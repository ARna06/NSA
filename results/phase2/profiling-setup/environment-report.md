# Phase 2A Environment Report

Captured 2026-07-11 on branch `phase2a-profiling`.

## Repository freeze

- Outer repository: `ARna06/NSA`, commit `4b95fabc87623e995d904502617bb6be928ec89e`.
- FLA checkout: clean `main` at `bd67af59b90afa34b25f61d2922e612d10dba3bd`.
- Phase 1 source and result hashes: `phase1-sha256.txt`.
- Existing `.vscode/`, Phase 1, results, and FLA checkout were preserved.
- No FLA or Triton kernel file was modified.

## Software

| Component | Version |
| --- | --- |
| OS | Rocky Linux 8.9, kernel 4.18.0-513.5.1.el8_9 |
| Python | 3.11.15 (`research` Conda environment) |
| PyTorch | 2.11.0+cu128 |
| PyTorch CUDA runtime | 12.8 |
| Triton | 3.6.0 |
| cuDNN | 9.19.0 |
| nvcc | 12.8.93 from installed `cuda-12.8` module |
| GCC | 8.5.0 default |
| NVIDIA driver | 570.124.06 |
| Nsight Systems | 2024.6.2.225 |
| Nsight Compute | 2025.1.1.0 |

The global `CUDA_VISIBLE_DEVICES` was unset. Every diagnostic and measurement
command explicitly used `CUDA_VISIBLE_DEVICES=0`; PyTorch saw one logical H100 NVL,
compute capability 9.0.

Selected environment variables and full PATH are recorded in `environment-raw.txt`.

## Nsight usability

- `nsys` and `ncu` are not on the default PATH but are executable after
  `module load cuda-12.8`; no installation is required.
- `nsys status -e` reports process-tree CPU profiling as usable without root.
  System-wide CPU profiling is unavailable without root and is not required by
  the proposed commands.
- `ncu --list-sets` works, but `/proc/driver/nvidia/params` reports
  `RmProfilingAdminOnly: 1`. Therefore non-root GPU performance-counter collection
  is blocked by driver policy. No sudo or driver/system change was attempted.
- The proposed NCU commands are ready but must not be run until an administrator
  grants non-admin profiling-counter access. Nsight Systems commands are usable now.

Raw evidence is in `nsight-raw.txt`, `nsight-usability.txt`, and
`nsight-permissions-and-measurement-summary.txt`.

## GPU state gates

Before every reported reproduction, GPU 0 had zero compute processes, 0% reported
utilization, and 14 MiB display allocation only. No clocks were locked.

| Case | Temp | Power | P-state | Graphics clock | Memory clock | Compute processes |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| 8K | 31 C | 60.47 W | P0 | 345 MHz | 2619 MHz | none |
| 16K | 33 C | 95.69 W | P0 | 1785 MHz | 2619 MHz | none |
| 32K | 35 C | 102.69 W | P0 | 1785 MHz | 2619 MHz | none |
| 64K | 38 C | 89.88 W | P0 | 1785 MHz | 2619 MHz | none |

Application-clock setting, software power cap, hardware slowdown, hardware
thermal slowdown, power-brake slowdown, and software thermal slowdown were all
inactive. The 16K/32K snapshots retained elevated clocks from the preceding case,
despite 0% utilization; this is recorded rather than altered.

Full pre/post snapshots are under `gpu-state/`.

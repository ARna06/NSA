# Phase 2A Commands

```bash
git switch -c phase2a-profiling
find phase1 results/phase1 -type f -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum
module load cuda-12.8
nsys --version
ncu --version
nsys status -e
ncu --list-sets
grep RmProfilingAdminOnly /proc/driver/nvidia/params
conda run -n research python -m phase2.profiling_matrix
CUDA_VISIBLE_DEVICES=0 conda run -n research python -m phase2.profile_target --length 2048 --pattern uniform --count-mode fixed --index-order sorted --stage dk_dv --warmup 3 --iterations 1
CUDA_VISIBLE_DEVICES=0 conda run -n research python -m phase2.run_reproduction
```

The reproduction runner records its four exact child commands in `commands.log`
and records an H100 state snapshot before and after every child process.

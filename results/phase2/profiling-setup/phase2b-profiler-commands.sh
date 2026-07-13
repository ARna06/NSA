#!/usr/bin/env bash
# Proposed Phase 2B commands. These were not executed in Phase 2A.
set -euo pipefail

module load cuda-12.8
mkdir -p results/phase2/profiles

# Gate every collection manually: require no compute process and 0% GPU utilization.
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
nvidia-smi -i 0 --query-gpu=timestamp,pstate,temperature.gpu,power.draw,clocks.gr,clocks.mem,utilization.gpu,memory.used --format=csv,noheader,nounits

# Nsight Systems: inexpensive 2K timeline development run.
CUDA_VISIBLE_DEVICES=0 nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --cuda-memory-usage=true \
  --force-overwrite=true \
  --output=results/phase2/profiles/nsys-diagnostic-2k-dkdv \
  conda run -n research python -m phase2.profile_target \
    --length 2048 --pattern uniform --count-mode fixed --index-order sorted \
    --stage dk_dv --warmup 3 --iterations 5

# Nsight Systems: first headline timeline after the diagnostic trace is accepted.
CUDA_VISIBLE_DEVICES=0 nsys profile \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --cuda-memory-usage=true \
  --force-overwrite=true \
  --output=results/phase2/profiles/nsys-headline-8k-backward \
  conda run -n research python -m phase2.profile_target \
    --length 8192 --pattern uniform --count-mode fixed --index-order sorted \
    --stage backward_total --warmup 3 --iterations 5

# Nsight Compute commands require non-admin performance-counter access.
# Current driver state is RmProfilingAdminOnly=1, so do not run these until an
# administrator changes the profiling policy. No sudo workaround is proposed.

CUDA_VISIBLE_DEVICES=0 ncu \
  --target-processes all \
  --set detailed \
  --kernel-name-base function \
  --kernel-name regex:parallel_nsa_bwd_kernel_dq \
  --launch-skip-before-match 3 \
  --launch-count 1 \
  --force-overwrite \
  --export results/phase2/profiles/ncu-diagnostic-2k-dq \
  conda run -n research python -m phase2.profile_target \
    --length 2048 --pattern uniform --count-mode fixed --index-order sorted \
    --stage dq --warmup 3 --iterations 1

CUDA_VISIBLE_DEVICES=0 ncu \
  --target-processes all \
  --set detailed \
  --kernel-name-base function \
  --kernel-name regex:parallel_nsa_bwd_kernel_dkv \
  --launch-skip-before-match 3 \
  --launch-count 1 \
  --force-overwrite \
  --export results/phase2/profiles/ncu-diagnostic-2k-dkdv \
  conda run -n research python -m phase2.profile_target \
    --length 2048 --pattern uniform --count-mode fixed --index-order sorted \
    --stage dk_dv --warmup 3 --iterations 1

CUDA_VISIBLE_DEVICES=0 ncu \
  --target-processes all \
  --set detailed \
  --kernel-name-base function \
  --kernel-name regex:parallel_nsa_bwd_kernel_dkv \
  --launch-skip-before-match 3 \
  --launch-count 1 \
  --force-overwrite \
  --export results/phase2/profiles/ncu-headline-8k-dkdv \
  conda run -n research python -m phase2.profile_target \
    --length 8192 --pattern uniform --count-mode fixed --index-order sorted \
    --stage dk_dv --warmup 3 --iterations 1

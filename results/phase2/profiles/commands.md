# Phase 2B Commands

Environment prefix for profiler commands:

```bash
module load cuda-12.8
export CUDA_VISIBLE_DEVICES=0
```

Nsight Systems was run for each `T` in `8192 32768 65536`:

```bash
nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --cuda-memory-usage=true --force-overwrite=true \
  --output=results/phase2/profiles/nsys-${LABEL}-backward \
  conda run -n research python -m phase2.profile_target \
  --length ${T} --pattern uniform --count-mode fixed --index-order sorted \
  --stage backward_total --warmup 3 --iterations 5
```

Exports and summaries:

```bash
nsys export --type sqlite --force-overwrite=true \
  --output results/phase2/profiles/nsys-${LABEL}-backward.sqlite \
  results/phase2/profiles/nsys-${LABEL}-backward.nsys-rep
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum --format csv \
  results/phase2/profiles/nsys-${LABEL}-backward.nsys-rep
python phase2/analyze_profiles.py
python phase2/generate_launch_map.py
```

Nsight Compute permission probe:

```bash
ncu --target-processes all --set basic --kernel-name-base function \
  --kernel-name regex:parallel_nsa_bwd_kernel_dkv --launch-count 1 \
  --force-overwrite --export results/phase2/profiles/ncu-permission-probe \
  conda run -n research python -m phase2.profile_target \
  --length 2048 --pattern uniform --count-mode fixed --index-order sorted \
  --stage dk_dv --warmup 3 --iterations 1
```

The probe failed with `ERR_NVGPUCTRPERM`; no `.ncu-rep` exists. Had counters
been authorized, the next commands would use `--set basic` first, then
`--set detailed`, separately filtering `parallel_nsa_bwd_kernel_dq` and
`parallel_nsa_bwd_kernel_dkv` at 8K, 32K, and 64K.

Compile inspection was process-local:

```bash
TRITON_KERNEL_DUMP=1 TRITON_DUMP_PTXAS_LOG=1 \
TRITON_CACHE_DIR=$PWD/results/phase2/profiles/triton-cache-${LABEL} \
TRITON_DUMP_DIR=$PWD/results/phase2/profiles/triton-dump-${LABEL} \
conda run -n research python -m phase2.profile_target \
  --length ${T} --pattern uniform --count-mode fixed --index-order sorted \
  --stage dk_dv --warmup 0 --iterations 1
```

Selection and telemetry controls:

```bash
nvidia-smi -i 0 --query-gpu=timestamp,pstate,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,utilization.memory,clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap --format=csv,nounits -lms 200 -f results/phase2/profiles/gpu-state/control-run-telemetry.csv
conda run -n research python -m phase2.measure_controls
python -m phase2.summarize_phase2b
```

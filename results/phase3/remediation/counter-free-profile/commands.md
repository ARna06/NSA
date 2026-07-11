# Counter-Free Profile Commands

All GPU commands used only logical CUDA device 0 through
`CUDA_VISIBLE_DEVICES=0`. The research Python environment is
`/home/scdlds_abhikrana/miniconda3/envs/research`.

## CUDA-Event Matrix

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.counter_free_benchmark \
  --output results/phase3/remediation/counter-free-profile/raw/cuda-event-samples.json
```

## Nsight Systems

The following was run once with `PATTERN=uniform` and once with `PATTERN=sink`:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /Datastorage/apps/codes/cuda-12.8/bin/nsys profile \
  --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
  --cuda-memory-usage=true --force-overwrite=true \
  --output=results/phase3/remediation/counter-free-profile/nsys/t32k-${PATTERN} \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.counter_free_profile_case \
  --length 32768 --pattern ${PATTERN} --iterations 5

/Datastorage/apps/codes/cuda-12.8/bin/nsys export \
  --type sqlite --force-overwrite=true \
  --output results/phase3/remediation/counter-free-profile/nsys/t32k-${PATTERN}.sqlite \
  results/phase3/remediation/counter-free-profile/nsys/t32k-${PATTERN}.nsys-rep
```

## Compiler Artifacts

```bash
TRITON_KERNEL_DUMP=1 TRITON_DUMP_PTXAS_LOG=1 \
TRITON_CACHE_DIR=$PWD/results/phase3/remediation/counter-free-profile/compiler/triton-cache \
TRITON_DUMP_DIR=$PWD/results/phase3/remediation/counter-free-profile/compiler/triton-dump \
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.counter_free_profile_case \
  --length 2048 --pattern uniform --iterations 1
```

No Nsight Compute command was used. No GPU performance counter was collected.

## Controlled Experiments And Sweeps

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.expanded_experiments \
  --output-dir results/phase3/remediation/counter-free-profile
```

Each timed exploratory shape first ran the independent tiny oracle gate.
Compilation and warmups precede 10 synchronized CUDA-event samples.

## PyTorch Profiler

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.pytorch_profile_cases \
  --output-dir results/phase3/remediation/counter-free-profile/traces/pytorch
```

The profiler enabled CPU and CUDA activities, shape recording, and memory
profiling after three compilation warmups.

The selected cubins were also inspected with Triton's bundled tools:

```bash
cuobjdump --dump-resource-usage KERNEL.cubin
nvdisasm KERNEL.cubin
```

## Final Gates

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase1.run_correctness --output-dir /tmp/phase31-expanded-phase1

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.run_correctness \
  --phase1-json /tmp/phase31-expanded-phase1/correctness.json \
  --output results/phase3/remediation/counter-free-profile/correctness-rerun/correctness.json

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.measure_memory \
  --output results/phase3/remediation/counter-free-profile/workspace-rerun.csv
```

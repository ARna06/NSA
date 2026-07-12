# Minimal Reproduction

The executable reproducer is `phase4/end_to_end_preflight.py`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase4.end_to_end_preflight --mode baseline \
  --output results/phase4/end-to-end-raw/preflight-baseline.json
```

Replace `baseline` with `auto` or `a1` to reproduce the identical failure.
The failure occurs during the first unconditional `mean_pooling(k, ...)` call
inside broad `parallel_nsa`, before `parallel_nsa_fwd` or any backward function.

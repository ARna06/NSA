# FLA Selected-Attention Benchmark Result

Command, run unchanged from `fla-native-sparse-attention/`:

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n research python benchmarks/benchmark_nsa.py
```

- Result: failed during module import
- Wall time: 2.86 seconds
- Exit status: 1
- Error: `ModuleNotFoundError: No module named 'flash_attn'`
- Compilation warm-up: not reached
- Forward/backward timing rows: none

Raw output: `fla-benchmark-nsa-raw.txt`.

The benchmark imports FlashAttention unconditionally, although it is not declared
in the project dependencies. An installation attempt with CUDA 12.8 and the
default GCC 8.5 failed because PyTorch 2.11 requires GCC 9 or newer. A retry using
the installed GCC 11.4 module was interrupted before producing a wheel; the final
environment probe confirms `flash_attn` is not installed.

Even with FlashAttention available, the benchmark currently calls `parallel_nsa`
using the obsolete signature that omits required `g_cmp`. No benchmark parameters,
providers, imports, or source were changed.

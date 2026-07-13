# Phase 0 FLA Code Map

Implementation checkout: `fla-native-sparse-attention/`, upstream
`https://github.com/fla-org/native-sparse-attention.git`, commit `bd67af5`.

| Responsibility | File / symbol |
| --- | --- |
| Public NSA composition API | `native_sparse_attention/ops/parallel.py:1319`, `parallel_nsa`; combines compressed, selected, and sliding-window outputs |
| Selected-attention forward kernel | `native_sparse_attention/ops/parallel.py:472`, `parallel_nsa_fwd_kernel` |
| Selected forward launcher | `native_sparse_attention/ops/parallel.py:1052`, `parallel_nsa_fwd` |
| Backward preprocessing kernel | `native_sparse_attention/ops/parallel.py:587`, `parallel_nsa_bwd_kernel_preprocess` |
| Selected-attention dQ kernel | `native_sparse_attention/ops/parallel.py:617`, `parallel_nsa_bwd_kernel_dq` |
| Selected-attention dK/dV kernel | `native_sparse_attention/ops/parallel.py:724`, `parallel_nsa_bwd_kernel_dkv` |
| Selected backward launcher | `native_sparse_attention/ops/parallel.py:1149`, `parallel_nsa_bwd` |
| Autograd bridge | `native_sparse_attention/ops/parallel.py:1245`, `ParallelNSAFunction` |
| Selection/top-k kernel | `native_sparse_attention/ops/parallel.py:339`, `parallel_nsa_kernel_topk` |
| Compression forward/backward | `native_sparse_attention/ops/parallel.py:38`, `:140`, and `:242` |
| PyTorch reference | `native_sparse_attention/ops/naive.py:29`, `naive_nsa`; compression reference begins at `:173` |
| Selected-attention tests | `tests/test_nsa.py`; fixed-length and variable-length forward/backward comparisons |
| Compression/selection tests | `tests/test_nsa_with_compression.py`; forward/backward reference comparisons |
| Benchmark | `benchmarks/benchmark_nsa.py`; NSA and FlashAttention forward/backward timing |

The root-level `fla`, `tests/fla`, and `benchmarks/fla` paths are symlinks to the
pinned `3rdparty/flash-linear-attention/fla` submodule.

At this commit, `parallel_nsa` requires positional `g_cmp`, but
`tests/test_nsa.py` and `benchmarks/benchmark_nsa.py` call the older signature.
The compression test imports `parallel_nsa_with_compression`, which is absent.

# FLA Correctness Test Results

All commands ran from `fla-native-sparse-attention/` with the `research` Conda
environment. `CUDA_VISIBLE_DEVICES=0` exposed only physical GPU 0.

## Selected attention

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n research pytest tests/test_nsa.py
```

- Collected: 52
- Passed: 0
- Failed: 52
- Pytest runtime: 32.18 seconds
- Wall time: 34.85 seconds
- Exit status: 1
- Common failure: `TypeError: parallel_nsa() missing 1 required positional argument: 'g_cmp'`

Raw output: `fla-test-nsa-raw.txt`.

## NSA with compression

```bash
CUDA_VISIBLE_DEVICES=0 conda run -n research pytest tests/test_nsa_with_compression.py
```

- Collected: 0
- Passed: 0
- Failed: 0
- Collection errors: 1
- Pytest runtime: 3.36 seconds
- Wall time: 5.49 seconds
- Exit status: 2
- Error: the test imports `parallel_nsa_with_compression`, which does not exist in `native_sparse_attention.ops.parallel`

Raw output: `fla-test-nsa-with-compression-raw.txt`.

No test or implementation source was modified to bypass these failures.

# G4-2A Frozen GQA16 Regression

## Result

**No GQA16 regression observed.**

The portable checkpoint remains
`6bf967542a5228e40611f73e3e65ba063fdd8083`. Frozen source hashes match the
G4-0 records for A1, remediated A1, dispatcher, Phase 1 oracle, Track B, and
the upstream selected-attention implementation.

## Commands and results

The complete frozen A1 matrix was run after GQA4 correctness:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=fla-native-sparse-attention:. \
TRITON_CACHE_DIR=/tmp/nsa-gqa4-g4-2a-cache \
/tmp/nsa-gqa4-g4-0-venv/bin/python phase3/a1/run_correctness.py \
  --output-dir results/gqa4/g4-2a-raw/gqa16-a1
```

Result: **36/36 passed**. Worst relative RMSE was 0.2346% O, 0.2892% dQ,
0.3349% dK, and 0.2673% dV.

Frozen A1, remediated A1, and dispatcher unit/regression tests:

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=fla-native-sparse-attention:. \
/tmp/nsa-gqa4-g4-0-venv/bin/python -m pytest -q \
  phase3/a1/test_a1.py phase3/remediation/test_remediation.py \
  phase4/test_dispatcher.py
```

Result: **48 passed**.

The original Phase 1 support-boundary tests report **1 passed, 4 xfailed**.
The strict xfails remain the unchanged baseline's GQA1/2/4/8 dK/dV compile
limitation; GQA16 continues to compile.

Raw logs and the 36-row JSON/CSV are under `g4-2a-raw/`.

## Dispatch isolation

`phase4/dispatcher.py` is byte-identical to the frozen checkpoint and contains
no import or reference to the GQA4 module. Its automatic eligibility still
requires `Hq=64`, `Hkv=4`, and GQA16. The new specialization requires the
literal development flag `gqa4_padded_reduction` and cannot be selected by
the existing runtime dispatcher.

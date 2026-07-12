# Phase 4B Dispatch Verification

## Result

**PASS.** A1 is integrated into the existing selected-attention autograd
backward through a conservative runtime dispatcher. The existing
`parallel_nsa` signature and `ParallelNSAFunction` forward behavior are
unchanged. The original `parallel_nsa_bwd` body remains unchanged and callable;
all fallback and forced-baseline calls use it directly.

No A1 kernel, Phase 1 oracle, Track B source, or autotuning configuration was
changed. End-to-end model integration was not started.

The dispatcher and A1 remain repository-local research modules in this phase.
If the upstream FLA package is installed without them, the autograd helper
conservatively calls the original baseline rather than breaking the public API.

## Automatic Predicate

Automatic A1 dispatch requires every condition below:

- CUDA device with capability `(9, 0)` and an NVIDIA H100 device name.
- BF16 contiguous `q/k/v/o/do`, FP32 contiguous `lse`, BTHD layout.
- Batch 1, `Hq=64`, `Hkv=4`, GQA 16, `Dqk=192`, `Dv=128`.
- Block size 64 and top-k 16.
- Sequence length exactly one of `{2048,4096,8192,16384,32768,65536}`.
  Intermediate and neighboring lengths are not inferred from the tested set.
- Scale equal to `192**-0.5`.
- Contiguous CUDA int64 block indices shaped `[B,T,Hkv,16]`.
- Contiguous CUDA int64 tensor block counts shaped `[B,T,Hkv]`, with every
  count in `[1,16]`. Scalar counts fall back.
- No `offsets`, `token_indices`, or variable-length packed representation.
- Every active block ID is nonnegative, in range, causal, and unique within its
  query/KV-head row.

Batch 2 falls back even though six uniform/fixed/sorted controls were favorable:
its full selection/count/order factorial was not tested. Exploratory Dqk, Dv,
block-size, and top-k cases also remain fallback-only. The complete table is in
`results/phase4/dispatch-decision-table.csv`.

Malformed shapes, count ranges, device placement, and active block IDs raise a
clear `ValueError`. Duplicate active IDs are not malformed for baseline
purposes: automatic mode selects baseline, while forced A1 rejects them.

## Overrides

The default is automatic dispatch. Research code can use the process-wide
context override:

```python
from phase4.dispatcher import nsa_backward_dispatch

with nsa_backward_dispatch("baseline"):
    output = parallel_nsa(...)

with nsa_backward_dispatch("a1"):
    output = parallel_nsa(...)
```

Accepted modes are `auto`, `baseline`, and `a1`. The environment variable
`NSA_BACKWARD_DISPATCH` provides the same choices when no context override is
active. Forced A1 still enforces the full static predicate and validates active
indices; it cannot widen support.

## Validation And Compile Caching

The dispatcher uses a fixed-K16 Triton validation launch to check count range,
causality, range, and duplicate active IDs. Only successful validation is
cached. The cache key includes tensor identity, data pointer, and PyTorch
mutation version for both indices and counts. An in-place mutation therefore
invalidates the entry and forces revalidation.

The dispatch function is marked `torch.compiler.disable`, so path choice is a
runtime graph break rather than a compiled shape specialization. A test compiles
one same-shape call, selects A1 for unique indices, mutates those indices to
introduce a duplicate, and confirms the next compiled call selects baseline.

## Correctness And API Tests

Command:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  conda run -n research pytest -q phase4/test_dispatcher.py -ra
```

Result: **32 passed**. Coverage includes:

- all six eligible lengths and both measured index orders/count modes;
- length boundaries, batch 2, dtypes, capability/name, GQA, dimensions,
  block size, top-k, scalar counts, layout, offsets, and scale fallback;
- automatic duplicate fallback and forced-A1 duplicate rejection;
- malformed counts and noncausal IDs;
- forced baseline, forced A1, and automatic mode;
- baseline-versus-A1 dQ/dK/dV equivalence at the unchanged 2% threshold;
- actual fallback autograd at an unmeasured length;
- the existing `parallel_nsa` signature and selected-attention autograd path;
- compile-cache mutation invalidation.

The public `parallel_nsa` smoke test bypasses dead mean-pooling values when
`g_cmp=None`. The unmodified mean-pooling helper has a pre-existing Triton 3.6
`constexpr`/`do_not_specialize` compilation fault before selected attention is
reached. That unrelated helper was not changed in Phase 4B.

Existing regression command:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  conda run -n research pytest -q \
  phase3/a1/test_a1.py phase3/remediation/test_remediation.py \
  phase1/test_expected_failures.py -rxX
```

Result: **17 passed, 4 expected xfailed**. The full Phase 1 runner also
completed with its original classifications: two supported/correct GQA16
non-duplicate cases, four unsupported small-GQA cases, and two expected
duplicate-semantics failures. FP64/FP32 finite differences and FP64 gradcheck
remain passing.

## Dispatch Overhead

Compilation is excluded. Cold means the fixed index pair is not in the
validation cache. Cached includes the complete compiler-disabled dispatcher
wrapper and a stub call, without kernel execution.

| T | A1 total reference | Cold median | Cold / A1 | Cached median | Cached / A1 |
|---:|---:|---:|---:|---:|---:|
| 2K | 4.340 ms | 0.093 ms | 2.14% | 0.0318 ms | 0.73% |
| 8K | 13.599 ms | 0.117 ms | 0.86% | 0.0329 ms | 0.24% |
| 64K | 92.011 ms | 0.338 ms | 0.37% | 0.0317 ms | 0.03% |

Raw samples, p95, and variance are in `results/phase4/dispatch-overhead.json`;
the compact table is `results/phase4/dispatch-overhead.csv`. Cached overhead is
below 0.75% everywhere; one-time validation is at most 2.14% of A1 total.

## Source Integrity

- Phase 1 oracle SHA-256:
  `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a`.
- Original A1 SHA-256:
  `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240`.
- Deferred-map A1 selector SHA-256:
  `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1`.
- Track B SHA-256:
  `788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee`.
- FLA base commit:
  `bd67af59b90afa34b25f61d2922e612d10dba3bd`.

The FLA diff contains only `parallel_nsa_bwd_dispatched` and the autograd
backward call-site change. `parallel_nsa_bwd` itself is untouched.

## Files

- Dispatcher: `phase4/dispatcher.py`
- Autograd integration: `native_sparse_attention/ops/parallel.py`
- Tests: `phase4/test_dispatcher.py`
- Overhead harness: `phase4/benchmark_dispatch.py`
- Decision table: `results/phase4/dispatch-decision-table.csv`
- Overhead results: `results/phase4/dispatch-overhead.{csv,json}`

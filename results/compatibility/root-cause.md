# Triton 3.6 Mean-Pooling Compatibility

## Result

`CURRENT_ENV_MINIMAL_PATCH`

The current PyTorch 2.11/Triton 3.6 research environment is safe with a
two-signature-line compatibility patch in the FLA mean-pooling helper. No A1,
dispatcher, selected-attention kernel, oracle, tolerance, driver, CUDA toolkit,
or environment package changed.

## Isolation And Ownership

Three matching compatibility branches isolate the work:

- Outer research repository: `compat/triton36-mean-pooling`, parent
  `e621f48091934592c3ac9d912dd29e1b02d2e1fd`.
- Nested NSA repository: `compat/triton36-mean-pooling`, parent
  `2e15b13dcb6fa371f906ce077be2e17d6a93500f`, compatibility commit
  `135cf9ab3aaa61e0b047679d51a79ecf714e8293`.
- `3rdparty/flash-linear-attention` helper submodule:
  `compat/triton36-mean-pooling`, parent
  `7a21647cf63d8ac396947300b8777767067e6269`, compatibility commit
  `1db7dea53b612c70f9389a5e0d1833e76fda1f2b`.

The NSA repository's `fla` path is a symlink into that helper submodule. The
patch therefore belongs to Flash Linear Attention's pooling utility, not the
NSA selected-attention module.

The complete initial outer diff/status and the initially empty nested/helper
diffs are preserved as `initial-*-diff.patch` and `initial-*-status.txt` under
`results/compatibility/`. The only pre-existing tracked outer diff was the
user's `.gitignore` change; it was not staged, reverted, or modified.

## Environment

- Python 3.11.15
- PyTorch `2.11.0+cu128`
- Triton 3.6.0 wheel; an exact Triton Git commit is not embedded in package
  metadata and is recorded as unavailable rather than inferred
- CUDA runtime 12.8
- nvcc 12.8.93, build `cuda_12.8.r12.8/compiler.35583870_0`
- NVIDIA driver 570.124.06
- NVIDIA H100 NVL, SM90

The repository declares only `torch>=2.5` and `triton>=3.0`; it has no upper
bound or lock selecting the March 2025 helper's compiler semantics.

## Minimal Reproduction

`minimal-reproducer/repro_mean_pooling.py` calls only `mean_pooling` with a
deterministic contiguous BF16 `[1,1,1,1]` BTHD tensor and chunk size 1. It does
not import or invoke selected attention, A1, or the dispatcher. The unchanged
helper fails before forward returns:

```text
T marked as constexpr and listed in do_not_specialize/do_not_specialize_on_alignment.
Remove constexpr designation to skip specialization.
```

The trace enters Triton's `ASTSource.make_ir` / `ast_to_ttir` and stops on the
`T: tl.constexpr` declaration. With kernel dumping enabled, the failing run
emits zero TTIR, TTGIR, LLVM IR, PTX, cubin, or SASS files. Thus the failure is
front-end semantic validation during compilation, before IR lowering output
and before launch.

`minimal-reproducer/repro_declaration_only.py` removes all repository and
pooling dependencies while retaining the exact annotation conflict. It fails
under Triton 3.6 and compiles/launches under Triton 3.4.

## Mathematical Contract

The independent ordinary-PyTorch oracle is
`compatibility/mean_pooling_reference.py`:

- Input layout: contiguous `[B,T,H,D]`.
- Output layout: `[B,ceil(T/chunk),H,D]`; variable-length input uses one packed
  chunk axis containing the sum of per-sequence chunk counts.
- Reduction: arithmetic mean over each contiguous, nonoverlapping token chunk.
- Sequence boundaries: chunks restart at every `cu_seqlens` boundary and never
  mix tokens from different sequences.
- Padding/masking: out-of-range lanes are excluded; a partial final chunk
  divides by its valid-token count, not the nominal chunk size.
- Accumulation: FP32 for BF16/FP32 inputs; FP64 for high-precision oracle checks.
- Output dtype: input dtype.
- Backward: every valid input token receives its chunk's upstream gradient
  divided by the number of valid tokens in that chunk.
- Causality: not applicable to pooling; boundary isolation replaces an
  attention-style causal condition.

Both fixed and variable-length FP64 gradchecks pass. The explicit analytical
partial-chunk gradient test passes exactly.

## Root Cause

The pinned helper simultaneously declares:

```python
@triton.jit(do_not_specialize=['T'])
def mean_pooling_fwd_kernel(..., T: tl.constexpr, ...):
```

`do_not_specialize` requires `T` to remain a runtime scalar so different
sequence lengths can reuse one compiled kernel. `tl.constexpr` requires `T` to
be a compile-time specialization parameter. Triton 3.6 rejects this
contradictory contract explicitly during AST-to-TTIR validation.

This is a Triton API/semantic validation change exposed by repository dependency
drift. It is not caused by `tl.dot`, reduction width, masking, dtype promotion,
pointer arithmetic, tensor layout/encoding, or generated-code regression:
none of those operations is lowered before the exception.

Local upstream history corroborates the result. The pinned helper commit is
dated March 17, 2025. Flash Linear Attention commit
`0690a6f865a429a676dcb0cd38f84c484080f85a` from April 18, 2025 is titled
"Delete tl.constexpr for all Ts" and makes the same `T: tl.constexpr` to `T`
change in both pooling kernels. That later commit is not an ancestor of the
pinned submodule commit.

## Compatibility Options

### A. Triton 3.6, No Patch

Reproduced with both the full helper and declaration-only source. It fails
deterministically at the annotation before TTIR exists.

### B. Triton 3.6, Minimal Patch

Selected. The patch retains `do_not_specialize=['T']` and removes only the
`tl.constexpr` annotation from `T` in forward and backward. One comment records
the Triton 3.6 reason. Public interfaces, computation, masking, autotuning,
launch grids, and all other annotations remain unchanged.

After the patch the minimal case emits TTIR, TTGIR, LLVM IR, PTX, cubin, and
SASS, then completes forward and backward. The generated artifacts are under
`minimal-reproducer/patched-triton-dump/`.

### C. Separate Historical Environment

The existing isolated `nsa-phase2c-fsa` environment has PyTorch 2.8.0 and
Triton 3.4.0. The unpatched declaration-only kernel compiles and launches,
confirming older compiler acceptance. The full pinned FLA package was not
installed or modified there and its source import requires an absent
`transformers` dependency, so no full-helper correctness claim is made for
that environment. A downgrade is unnecessary because option B passes the full
current-environment validation.

## Patch Scope And Integrity

`patch-diff.txt` contains the complete change: two removed annotations and one
two-line compatibility comment in `fla/ops/utils/pooling.py`. The public helper
interface is unchanged and the same helper is used by forced baseline,
automatic dispatch, and forced A1.

Protected SHA-256 values remain:

- Phase 1 oracle:
  `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a`
- Original A1:
  `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240`
- Deferred A1:
  `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1`
- Track B:
  `788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee`
- Dispatcher:
  `f84d12b54d8db5c3f09035aa9f683603a545eb155020c36244d5c7a2064611bd`
- NSA autograd integration:
  `9d032c5167dce989117d694fd66847b2e2e029ca54fc3a2a95590faff670b8a2`

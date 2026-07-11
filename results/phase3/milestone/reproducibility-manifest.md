# Phase 3 A1 Reproducibility Manifest

## Milestone Status

- Classification: **SUCCESS**, as recorded in `results/phase3/reverification.md`
  and `results/phase3/reverification.json`.
- Content checkpoint commit:
  `49e570b59147229be132de7d86a4594a92f1aa67`.
- Checkpoint parent: `4b95fabc87623e995d904502617bb6be928ec89e`.
- Branch at freeze: `phase2a-profiling`.
- Suggested milestone tag: `phase3-a1-h100-success`.
- Complete checkpoint patch: `a1-checkpoint.diff` (generated with
  `git show --format=fuller --binary --no-ext-diff 49e570b59147229be132de7d86a4594a92f1aa67`).
- Raw artifact checksums and sizes: `results-phase3.sha256` and
  `results-phase3-sizes.txt`. Generated CSV line endings are intentionally
  preserved byte-for-byte.

## Source Integrity

- Original FLA checkout: clean at
  `bd67af59b90afa34b25f61d2922e612d10dba3bd`; its production-kernel diff is
  empty.
- Independent Phase 1 oracle SHA-256:
  `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a`.
- Phase 1 correctness contract SHA-256:
  `31d91826b49db248e99b542f91d3e432d45aaddcbeca987f39445b9a34e6b540`.
- Original A1 implementation SHA-256:
  `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240`.
- Deferred-map selector/remediation SHA-256:
  `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1`.
- Track B implementation SHA-256:
  `788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee`.
  Track B remains frozen, requires the explicit
  `development_flag="track_b_padded_gqa"`, and is not selected by default.
- The A1 prototype remains explicit. Original A1 is callable with
  `variant="original"`; remediation requires `variant="deferred_map"` and
  `development_flag="a1_deferred_reverse_map"`.

At freeze time, `nvidia-smi` reported no active compute process and process
inspection found no benchmark, Nsight Systems, Nsight Compute, or profiling
job. The outer repository's pre-existing `.gitignore` modification and all
other unrelated/untracked files were excluded from the checkpoint.

## Environment

- Host Python: 3.13.13 (Anaconda, GCC 14.3.0).
- Research Python: 3.11.15 (GCC 14.3.0), executable
  `/home/scdlds_abhikrana/miniconda3/envs/research/bin/python`.
- PyTorch: `2.11.0+cu128`.
- Triton: `3.6.0`.
- PyTorch CUDA runtime: `12.8`.
- System CUDA compiler: CUDA 12.8, build
  `cuda_12.8.r12.8/compiler.35583870_0`, at
  `/Datastorage/apps/codes/cuda-12.8/bin/nvcc`.
- NVIDIA driver: `570.124.06`.
- GPU used: logical CUDA device 0, NVIDIA H100 NVL, compute capability 9.0,
  95,830 MiB, UUID `GPU-67a75ed1-6bf2-4e50-97d4-46e6a73466af`.
- Nsight Systems: `2024.6.2.225-246235244400v0`.
- Nsight Compute: `2025.1.1.0` build 35528883.
- `CUDA_VISIBLE_DEVICES=0` is set explicitly on every GPU command below.

## Correctness Commands

Run from the repository root. The Phase 1 and A1 accuracy seeds are exactly
`17`, `41`, and `97`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase1.run_correctness \
  --output-dir /tmp/phase31-expanded-phase1

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.run_correctness \
  --phase1-json /tmp/phase31-expanded-phase1/correctness.json \
  --output results/phase3/remediation/counter-free-profile/correctness-rerun/correctness.json

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/pytest -q \
  phase3/a1/test_a1.py phase3/remediation/test_remediation.py \
  phase1/test_expected_failures.py -rxX

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=third_party/Flash-Sparse-Attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/nsa-phase2c-fsa/bin/python \
  phase3/track_b/verify_fsa.py \
  --output results/phase3/track-b/correctness/fsa-exact-topk16.json
```

The recorded final result is 36/36 A1 rows passing, the full Phase 1 GQA16
non-duplicate regression passing, no NaN/Inf, and focused pytest reporting
17 passed plus 4 expected xfails. Fixed thresholds are O relative RMSE at
most 1.5% and each gradient relative RMSE at most 2.0%.

## Benchmark Commands

Headline reverification uses three independent processes. Each process runs
three compilation-excluding warmups and ten synchronized CUDA-event samples
per case. Inputs use seeds `9000 + T`, with T in 8192, 16384, 32768, and
65536, and cover uniform, local, and sink selection. Reverse-map construction,
delta, dQ, dK/dV, allocations, and reductions are included in total time.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.counter_free_benchmark \
  --output /tmp/phase3-reverify-perf-run1.json

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.counter_free_benchmark \
  --output /tmp/phase3-reverify-perf-run2.json

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.counter_free_benchmark \
  --output /tmp/phase3-reverify-perf-run3.json

CUDA_VISIBLE_DEVICES=0 PYTHONPATH=fla-native-sparse-attention:. \
  /home/scdlds_abhikrana/miniconda3/envs/research/bin/python \
  -m phase3.remediation.measure_memory \
  --output results/phase3/remediation/counter-free-profile/workspace-rerun.csv
```

The original A1 Gate 3/4 results used three independent repetitions, three
warmups per repetition, and seven synchronized samples (21 post-warmup samples
per row). The final reverification procedure above supersedes that timing
sample count for milestone acceptance.

## Workspace Contract

The unchanged definition is post-compilation peak incremental
`torch.cuda.memory_allocated()` above persistent inputs and saved forward
state. Peak reserved memory is recorded separately and is never substituted.
After compilation warm-up, the measurement synchronizes, releases temporary
references, runs garbage collection, empties unused cache blocks, synchronizes,
resets peak statistics, executes one measured iteration, synchronizes, and
then reads current and peak allocated/reserved memory. Returned gradients and
the persistent map remain live until the reading.

The fixed ceiling is 3,088 MiB (`3,238,002,688` bytes). Three independent 64K
runs of deferred-map A1 each measured exactly `3,238,002,688` incremental
allocated bytes. Original A1 remains callable and reproduces its failure at
`3,254,673,920` bytes in all three runs.

## Strongest Baselines

- FLA paper-shape baseline: commit
  `bd67af59b90afa34b25f61d2922e612d10dba3bd`.
- Flash Sparse Attention: upstream commit
  `7ff144fd7ff485dc4220d439f31cc1708b64fef3`, plus the recorded one-line
  `lse_ptrs` compatibility patch in
  `results/phase2/comparison/fsa-compatibility.patch`; isolated environment
  PyTorch 2.8.0 / Triton 3.4.0.
- FSA is not a valid paper-shape comparator because it requires Dqk equal to
  Dv. For GQA16 Dqk192/Dv128, unchanged FLA is the strongest valid specialized
  public baseline; the independently correct Flex comparator is slower.
- Track B is a documented negative result. FSA wins seven of eight common
  small-GQA configurations; Track B's sole win is the pre-existing 8K GQA8
  fixed-count case and has no post-hoc dispatch.

## Supported And Unsupported Inputs

The frozen A1 performance contract is BF16 inputs, FP32 accumulation, causal
fixed-index selected attention, unique active block IDs, GQA16, Hq64/Hkv4,
Dqk192, Dv128, block size 64, and top-k 16. Correctness covers partial causal
blocks, variable counts, sorted/unsorted unique indices, and uniform/local/sink
selection.

- Duplicate active blocks are outside the contract and remain expected
  failures; the prototype rejects them rather than repairing semantics.
- GQA1/2/4/8 dK/dV remain unsupported by original FLA and A1. Track B remains
  frozen and disabled, with no PyTorch or dense fallback.
- No automatic dispatch or autotuning was added.
- Variable-length batches and shapes outside the explicit A1 contract are not
  promoted by this milestone.
- FSA does not support the paper target where Dqk192 differs from Dv128; no
  substituted dimensions are reported.

## Protected-Counter Limitation

NVIDIA hardware performance counters remain protected
(`RmProfilingAdminOnly=1`). The fresh Nsight Compute probe returned
`ERR_NVGPUCTRPERM`; no usable `.ncu-rep` exists. Achieved occupancy,
tensor-core utilization, cache hit rates, and warp stalls are unmeasured.
Static instruction presence, compiler resources, and modeled theoretical
occupancy are not represented as measured counter evidence. Milestone
acceptance rests on correctness, synchronized CUDA-event latency, workspace,
raw samples, variance, and counter-free Nsight Systems tracing.

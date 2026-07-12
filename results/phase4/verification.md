# Independent Phase 4 Verification

## Classification

`RESEARCH-PROTOTYPE`

Phase 4 is correct, conservative, reproducible, and end-to-end beneficial for
the measured broad `parallel_nsa` training workload. It is not classified as a
production candidate because the unchanged Python oracle was evaluated at a
shape-equivalent partial-causal length rather than at each dispatched 2K-64K
length, and the end-to-end workload is not the repository's higher-level
`NativeSparseAttention` model layer. That module cannot represent the frozen
Dqk192/Dv128 target without substituting dimensions.

No implementation code was modified during this verification.

## Audit Results

| # | Requirement | Result | Evidence |
|---:|---|---|---|
| 1 | Phase 3 SUCCESS checkpoint is reproducible | PASS | Milestone commit `49e570b59147229be132de7d86a4594a92f1aa67` and its four-file checksum manifest verify. Protected hashes match. Fresh focused tests report 17 passed and 4 expected xfailed. Fresh 64K memory runs reproduce deferred-map A1 at the unchanged 3,238,002,688-byte ceiling in 3/3 runs and original A1 at 3,254,673,920 bytes in 3/3 runs. |
| 2 | A1 was not tuned during Phase 4A | PASS | Original and remediated A1 hashes match the Phase 3 checkpoint. Their diffs after the checkpoint are empty. `matrix.json` records the 88-case design before measurement; no A1 source or autotune change appears in Phase 4. |
| 3 | Every supported dispatch shape passed unchanged oracle | PASS WITH LIMITATION | All 72 production-factorial configurations and 216/216 seed gates pass the unchanged oracle over seeds 17/41/97. Maximum relative RMSE is 0.236% O, 0.291% dQ, 0.336% dK, and 0.266% dV. However, every oracle gate uses T=193 shape-equivalent partial-causal inputs; requested T=2K-64K runs check finiteness and performance, not a full-length Python oracle. |
| 4 | Predicate is no broader than measured support | PASS | Automatic dispatch is restricted to B1, BF16/FP32 state, H100 SM90, Hq64/Hkv4 GQA16, Dqk192/Dv128, B64/K16, six exact lengths, contiguous BTHD tensors, int64 tensor counts, fixed-layout inputs, expected scale, and unique causal IDs. Measured batch-2 and exploratory dimension cases remain excluded. |
| 5 | Unsupported and duplicates fall back or fail clearly | PASS | Fresh 32-test dispatcher suite passes. Automatic mode falls back for unsupported length, batch 2, scalar counts, unsupported dtype/layout/dimensions, and duplicate active IDs. Forced A1 rejects out-of-contract inputs. Malformed counts and noncausal/out-of-range IDs raise `ValueError`. |
| 6 | Baseline remains callable | PASS | The original `parallel_nsa_bwd` body is unchanged. The integration diff adds a wrapper and changes only the autograd backward call site. Fresh forced-baseline preflight and correctness runs complete with dispatch path `baseline`. |
| 7 | Dispatch overhead is included | PASS | Phase 4C's selected-backward event wraps `parallel_nsa_bwd_dispatched`, so static checks, validation, reverse-map construction, and kernel work are inside selected backward and complete step. Separate post-compat measurements report cached wrapper medians of 0.0208-0.0217 ms and cold validation of 0.068-0.317 ms. |
| 8 | End-to-end comparison changes only selected backward | PASS | Baseline and automatic modes share q/k/v, selections, gates, affine parameters, loss, optimizer, mean pooling, selected forward, and timing instrumentation. The mode context changes only the backward dispatch. Selected-forward and mean-pooling medians are effectively unchanged. |
| 9 | Timing excludes compilation warm-up | PASS | Phase 4A uses three warmups and five CUDA-event samples per seed. Phase 4C uses three warmups followed by ten alternating baseline/auto samples for eligible rows. Source order confirms warmup completes before samples. The independent subset repeated three warmups before three samples. |
| 10 | Workspace and preprocessing included | PASS | Phase 4A total calls construct delta/reverse map inside the measured call and report peak allocated/reserved separately. Phase 4C complete-step events include shared mean pooling, dispatcher, reverse-map processing, gradients, loss, and optimizer. Persistent A1 map bytes and full peak memory are reported separately. |
| 11 | Raw samples and environment metadata exist | PASS | Phase 4A has 264 nonempty raw JSON files plus a 340-entry verified checksum inventory. Phase 4C has raw samples for every mode/case and a verified 47-entry checksum inventory. Environment reports identify Python 3.11.15, PyTorch 2.11.0+cu128, Triton 3.6.0, CUDA 12.8, driver 570.124.06, and H100 NVL SM90. |
| 12 | No modeled counter value is claimed as measured | PASS | Phase 4 reports explicitly state protected counters are unavailable and make no achieved-occupancy, tensor-utilization, cache-hit, or warp-stall claim. Search found no contrary Phase 4 statement. |

## Source Integrity

| Component | Verified SHA-256 |
|---|---|
| Phase 1 oracle | `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a` |
| Original A1 | `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240` |
| Remediated A1 | `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1` |
| Track B | `788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee` |
| Dispatcher | `f84d12b54d8db5c3f09035aa9f683603a545eb155020c36244d5c7a2064611bd` |
| Selected-attention integration | `9d032c5167dce989117d694fd66847b2e2e029ca54fc3a2a95590faff670b8a2` |

The Triton 3.6 mean-pooling compatibility helper remains a separate shared
dependency commit (`1db7dea53b612c70f9389a5e0d1833e76fda1f2b`) and is not
attributed as A1 performance.

## Generalization And Predicate

The production-factorial matrix contains 72 configurations:

- T in 2048, 4096, 8192, 16384, 32768, and 65536;
- uniform, local, and sink selection;
- fixed and variable counts;
- sorted and unsorted unique indices;
- seeds 17, 41, and 97.

All 72 are classified supported and faster, with all 216 seed gates passing.
The dispatcher admits the shared dimensional/layout contract but does not
branch on selection pattern, count distribution, or order; every combination
of those dimensions was measured. It deliberately rejects batch 2 and all
one-variable exploratory dimensions despite favorable measurements because
their full factorial support was not established.

## Independent Reruns

| Verification rerun | Result |
|---|---|
| Phase 3 focused tests | 17 passed, 4 expected xfailed |
| Phase 3 64K workspace | baseline pass 3/3; deferred A1 pass 3/3; original A1 fail 3/3 as recorded |
| Dispatcher suite | 32 passed |
| End-to-end correctness | 3 seeds, 3 stability steps, and 3 fallback controls pass |
| 2K complete-step subset | baseline 7.645 ms, auto 6.514 ms, 1.174x, 100% A1 hit |
| 16K complete-step subset | baseline 52.424 ms, auto 37.869 ms, 1.384x, 100% A1 hit |
| 64K complete-step subset | baseline 322.797 ms, auto 142.321 ms, 2.268x, 100% A1 hit |
| 12K unsupported subset | automatic A1 hit rate 0%; baseline path retained |

The independent timing subset uses only three measured repetitions and is not
a replacement for the ten-sample headline data. It reproduces the performance
direction, scaling, and dispatch hit behavior with no competing GPU process.

## End-To-End Scope

The Phase 4C workload includes the broad NSA operation, shared mean pooling,
gate application, a trainable value-channel affine, FP32 loss reduction,
autograd, and SGD update. Input and parameter gradients and updated parameters
are checked. This is a legitimate complete training step for the supported
paper-shape operation, so the result is not kernel-only performance.

It remains a research integration rather than a production model integration:
the repository's `NativeSparseAttention` module has a single shared head
dimension and cannot instantiate Dqk192 with Dv128. The reports correctly avoid
claiming model convergence or performance for an altered equal-D shape.

## Limitations

1. Full-length Python-oracle comparisons were not performed at the six exact
   dispatched lengths; T=193 shape-equivalent partial-causal oracle gates were
   used for every production-factorial row.
2. Phase 4C evaluates the broad operation training workload rather than a full
   `NativeSparseAttention`/transformer block, because the frozen unequal-D
   paper shape is not expressible by that module.
3. The dispatcher and A1 remain research modules with explicit overrides; no
   claim of general support outside the exact predicate is justified.
4. Protected hardware counters remain unavailable, with all affected claims
   explicitly left unmeasured.

These limitations do not indicate a correctness regression or a need to
narrow the existing measured predicate, but they prevent a production-
candidate classification.

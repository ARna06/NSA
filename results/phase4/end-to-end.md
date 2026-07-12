# Phase 4C End-to-End Evaluation

## Classification

`END_TO_END_SUCCESS`

The conservative automatic dispatcher is correct in the representative
paper-shape training workload and produces a reproducible whole-step benefit
at short, medium, and long eligible sequence lengths. Unsupported inputs
continue to use unchanged FLA without measurable regression.

## Evaluation Unit

The repository's broad `parallel_nsa` training path is the smallest supported
workload that can express the paper target Dqk192/Dv128 shape. The higher-level
`NativeSparseAttention` module has one shared `head_dim` and therefore requires
Dqk equal to Dv; substituting dimensions would violate the contract.

The evaluated layer workload uses BF16 q/k/v and gate inputs, the shared
mean-pooling helper, fixed causal unique selections, selected attention, a
trainable per-value-channel affine output, FP32 scalar loss reduction, full
autograd, and an SGD parameter update. Input gradients, all affected parameter
gradients, and updated parameters are checked. This is a short integration
stability test, not a training-convergence claim.

## Correctness

At T=2048, seeds 17, 41, and 97 compare forced baseline, automatic, and forced
A1 with identical tensors, indices, counts, gates, loss, learning rate, and
initial parameters. Each mode uses B1, Hq64/Hkv4, Dqk192/Dv128, B64/K16 and
BF16 inputs.

All comparisons pass:

- selected-attention output and layer output;
- q, k, v, and gate input gradients;
- gain and bias parameter gradients;
- scalar loss;
- gain and bias after the optimizer step;
- three consecutive stability steps;
- NaN/Inf checks at every comparison.

The unchanged Phase 1 thresholds are used: output relative RMSE at most 1.5%
and each gradient relative RMSE at most 2.0%. The observed compared tensors
were bit-identical after BF16 materialization in this integration workload.

Negative controls all completed on baseline:

| Control | Automatic path | Reason |
|---|---|---|
| T=12288 | baseline | sequence length is not one of the six proven lengths |
| batch size 2 | baseline | A1 automatic dispatch requires batch 1 |
| duplicate active IDs | baseline | duplicates remain outside the A1 contract |

Full results are in `results/phase4/end-to-end-correctness.json`.

## Prediction Protocol

Forced-baseline and forced-A1 calibration was completed first. The Amdahl
prediction was then written to
`end-to-end-raw/amdahl-prediction.json` before any automatic-dispatch headline
sample. The prediction replaces only baseline selected-backward time with A1
selected-backward time:

```text
baseline_step / (baseline_step - baseline_selected_backward + A1_selected_backward)
```

Mean pooling is common to both modes and receives no A1 speedup credit.

## Performance

Each eligible row has three compilation/autotuning warmups and ten synchronized
CUDA-event samples. Baseline and automatic order alternates each repetition.
The unsupported control has five post-warmup samples. No other GPU process was
present before any headline case.

| T | Baseline selected bwd | Auto selected bwd | Selected-bwd speedup | Baseline step | Auto step | Predicted step speedup | Measured step speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2K | 5.542 ms | 4.401 ms | 1.259x | 7.609 ms | 6.482 ms | 1.173x | 1.174x |
| 16K | 40.344 ms | 24.971 ms | 1.616x | 53.067 ms | 37.690 ms | 1.405x | 1.408x |
| 64K | 271.576 ms | 91.802 ms | 2.958x | 321.998 ms | 142.234 ms | 2.262x | 2.264x |
| 12K unsupported | 29.788 ms | 29.722 ms | 1.002x | 39.539 ms | 39.457 ms | n/a | 1.002x |

Prediction error is 0.12%, 0.19%, and 0.07% at 2K, 16K, and 64K
respectively. This agreement supports the attribution to selected backward.

Layer-backward speedups are 1.231x, 1.561x, and 2.785x. Automatic A1 hit rate
is 100% for all eligible samples and 0% for the unsupported control.

## Shared Work And Overhead

The compatibility helper is shared and is not counted as A1 work:

| T | Baseline mean-pool preprocessing | Auto mean-pool preprocessing | Baseline selected fwd | Auto selected fwd |
|---:|---:|---:|---:|---:|
| 2K | 0.244 ms | 0.245 ms | 0.944 ms | 0.944 ms |
| 16K | 0.246 ms | 0.245 ms | 8.300 ms | 8.296 ms |
| 64K | 0.270 ms | 0.268 ms | 34.709 ms | 34.715 ms |

Post-compatibility dispatch measurements report cached wrapper medians of
0.0208-0.0217 ms. Cold validation is 0.068 ms at 2K, 0.092 ms at 8K, and
0.317 ms at 64K. Actual warm automatic steps record 0.071-0.074 ms median
dispatcher decision wall time including static contract checks.

## Variance And Memory

Automatic complete-step p95 and coefficient of variation are:

| T | Median | p80 | p95 | CV |
|---:|---:|---:|---:|---:|
| 2K | 6.482 ms | 6.491 ms | 6.542 ms | 0.34% |
| 16K | 37.690 ms | 37.916 ms | 37.970 ms | 0.43% |
| 64K | 142.234 ms | 142.249 ms | 142.339 ms | 0.03% |

Baseline and automatic modes have the same measured full-step peak allocated
and reserved memory at each length. Peak allocated is 374.8 MiB, 2236.5 MiB,
and 8946.0 MiB; peak reserved is 4028 MiB, 2506 MiB, and 10180 MiB. The A1
persistent reverse-map representation is separately 0.383 MiB, 3.887 MiB, and
15.898 MiB. Its lifetime fits below another full-step allocation peak, so it
does not raise the observed aggregate peak. Sort temporaries, delta, dQ/dK/dV,
and reductions remain included in measured selected-backward latency and peak
memory.

## Integrity And Limitations

- Mean-pooling compatibility is a separate shared-dependency commit and is not
  attributed as A1 speedup.
- PyTorch 2.11, Triton 3.6, CUDA 12.8, and driver 570.124.06 are unchanged from
  the successful Phase 3 environment.
- Forced baseline never invokes A1.
- Automatic dispatch is unchanged and remains limited to the six explicit
  Phase 4A lengths and the complete Phase 4B predicate.
- Protected performance counters remain unavailable. No achieved occupancy,
  tensor-core utilization, cache-hit, or warp-stall claim is made.
- Performance was sampled at the required short, medium, and long eligible
  lengths, not all six eligible lengths.
- The short multi-step test establishes numerical stability only, not model
  convergence.

Raw post-warmup samples and memory records are in
`results/phase4/end-to-end-raw/benchmark-results.json`; the compact table is
`results/phase4/end-to-end.csv`.

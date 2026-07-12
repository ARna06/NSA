"""Phase 4C correctness and end-to-end evaluation for the frozen dispatcher."""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import json
import math
import os
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch

import native_sparse_attention.ops.parallel as parallel_module
from phase2.profiling_matrix import ProfileCase, make_selection
import phase4.dispatcher as dispatcher_module
from phase4.dispatcher import (
    clear_dispatch_validation_cache,
    get_last_dispatch_decision,
    nsa_backward_dispatch,
)


SCALE = 192**-0.5
CORRECTNESS_SEEDS = (17, 41, 97)
PERFORMANCE_LENGTHS = (2048, 16384, 65536)
UNSUPPORTED_LENGTH = 12288


def distribution(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)

    def percentile(value: float) -> float:
        index = max(0, min(len(ordered) - 1, math.ceil(value * len(ordered)) - 1))
        return ordered[index]

    mean = statistics.mean(samples)
    return {
        "median_ms": statistics.median(samples),
        "p80_ms": percentile(0.80),
        "p95_ms": percentile(0.95),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "mean_ms": mean,
        "coefficient_of_variation": statistics.pstdev(samples) / mean if mean else 0.0,
        "samples_ms": samples,
    }


def relative_rmse(reference: torch.Tensor, actual: torch.Tensor) -> float:
    reference_fp32 = reference.detach().float()
    actual_fp32 = actual.detach().float()
    error = (actual_fp32 - reference_fp32).square().mean().sqrt()
    denominator = reference_fp32.square().mean().sqrt().clamp_min(1e-12)
    return float((error / denominator).item())


def finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor.detach()).all().item())


def gpu_processes() -> dict[str, Any]:
    result = subprocess.run(
        [
            "nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    processes = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",", maxsplit=2)]
        pid = int(fields[0])
        processes.append({
            "pid": pid,
            "process_name": fields[1],
            "used_memory": fields[2],
            "is_current_harness": pid == os.getpid(),
        })
    return {
        "processes": processes,
        "other_processes": [item for item in processes if not item["is_current_harness"]],
    }


@dataclass
class WorkloadData:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    gate: torch.Tensor
    indices: torch.Tensor
    counts: torch.Tensor
    length: int
    batch: int


@dataclass
class WorkloadState:
    data: WorkloadData
    gain: torch.Tensor
    bias: torch.Tensor
    optimizer: torch.optim.Optimizer


def make_data(
    length: int,
    seed: int,
    *,
    batch: int = 1,
    duplicate: bool = False,
) -> WorkloadData:
    torch.manual_seed(seed)
    case = ProfileCase(
        f"phase4c_t{length}", length, "uniform", "fixed", "sorted",
        batch=batch, query_heads=64, kv_heads=4, qk_dim=192, value_dim=128,
        block_size=64, topk=16, seed=seed,
    )
    indices, counts = make_selection(case, "cuda")
    if batch > 1:
        indices = indices.expand(batch, -1, -1, -1).clone().contiguous()
        counts = counts.expand(batch, -1, -1).clone().contiguous()
    if duplicate:
        duplicate_query = 64
        if not bool((counts[:, duplicate_query] >= 2).all().item()):
            raise AssertionError("duplicate control requires two active blocks")
        indices[:, duplicate_query, :, 1] = indices[:, duplicate_query, :, 0]
    q = torch.randn(
        (batch, length, 64, 192), device="cuda", dtype=torch.bfloat16,
        requires_grad=True,
    )
    k = torch.randn(
        (batch, length, 4, 192), device="cuda", dtype=torch.bfloat16,
        requires_grad=True,
    )
    v = torch.randn(
        (batch, length, 4, 128), device="cuda", dtype=torch.bfloat16,
        requires_grad=True,
    )
    gate = torch.rand(
        (batch, length, 64), device="cuda", dtype=torch.bfloat16,
        requires_grad=True,
    )
    return WorkloadData(q, k, v, gate, indices, counts, length, batch)


def clone_data(data: WorkloadData) -> WorkloadData:
    def clone_leaf(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.detach().clone().requires_grad_(tensor.requires_grad)

    return WorkloadData(
        clone_leaf(data.q), clone_leaf(data.k), clone_leaf(data.v),
        clone_leaf(data.gate), data.indices.clone(), data.counts.clone(),
        data.length, data.batch,
    )


def make_state(data: WorkloadData) -> WorkloadState:
    gain = torch.ones((128,), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    bias = torch.zeros((128,), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    optimizer = torch.optim.SGD((gain, bias), lr=1e-2)
    return WorkloadState(data, gain, bias, optimizer)


def reset_state_parameters(state: WorkloadState) -> None:
    with torch.no_grad():
        state.gain.fill_(1)
        state.bias.zero_()
    state.optimizer.state.clear()
    state.optimizer.zero_grad(set_to_none=True)


def clear_gradients(state: WorkloadState) -> None:
    for tensor in (state.data.q, state.data.k, state.data.v, state.data.gate):
        tensor.grad = None
    state.optimizer.zero_grad(set_to_none=True)


class Instrumentation:
    """CUDA-event instrumentation around the existing broad operation."""

    def __init__(self) -> None:
        self.active = False
        self.capture = False
        self.pairs: dict[str, list[tuple[torch.cuda.Event, torch.cuda.Event]]] = {}
        self.dispatch_wall_ms: list[float] = []
        self.captured_selected: torch.Tensor | None = None

    def reset(self, *, capture: bool) -> None:
        self.active = True
        self.capture = capture
        self.pairs = {"preprocessing": [], "selected_forward": [], "selected_backward": []}
        self.dispatch_wall_ms = []
        self.captured_selected = None

    def stop(self) -> None:
        self.active = False

    def timed_call(self, name: str, function, *args, **kwargs):
        if not self.active:
            return function(*args, **kwargs)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = function(*args, **kwargs)
        end.record()
        self.pairs[name].append((start, end))
        return result

    def elapsed(self, name: str) -> float:
        return sum(start.elapsed_time(end) for start, end in self.pairs[name])

    @contextlib.contextmanager
    def installed(self) -> Iterator[None]:
        original_pool = parallel_module.mean_pooling
        original_forward = parallel_module.parallel_nsa_fwd
        original_backward = parallel_module.parallel_nsa_bwd_dispatched
        original_decision = dispatcher_module.make_dispatch_decision

        def wrapped_pool(*args, **kwargs):
            return self.timed_call("preprocessing", original_pool, *args, **kwargs)

        def wrapped_forward(*args, **kwargs):
            result = self.timed_call("selected_forward", original_forward, *args, **kwargs)
            if self.active and self.capture:
                self.captured_selected = result[0].detach().clone()
            return result

        def wrapped_backward(*args, **kwargs):
            return self.timed_call("selected_backward", original_backward, *args, **kwargs)

        def wrapped_decision(*args, **kwargs):
            start = time.perf_counter_ns()
            result = original_decision(*args, **kwargs)
            if self.active:
                self.dispatch_wall_ms.append((time.perf_counter_ns() - start) / 1e6)
            return result

        parallel_module.mean_pooling = wrapped_pool
        parallel_module.parallel_nsa_fwd = wrapped_forward
        parallel_module.parallel_nsa_bwd_dispatched = wrapped_backward
        dispatcher_module.make_dispatch_decision = wrapped_decision
        try:
            yield
        finally:
            parallel_module.mean_pooling = original_pool
            parallel_module.parallel_nsa_fwd = original_forward
            parallel_module.parallel_nsa_bwd_dispatched = original_backward
            dispatcher_module.make_dispatch_decision = original_decision


def run_step(
    state: WorkloadState,
    mode: str,
    instrumentation: Instrumentation,
    *,
    capture: bool = False,
) -> dict[str, Any]:
    clear_gradients(state)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    reserved_before = torch.cuda.memory_reserved()
    instrumentation.reset(capture=capture)

    step_start = torch.cuda.Event(enable_timing=True)
    forward_start = torch.cuda.Event(enable_timing=True)
    forward_end = torch.cuda.Event(enable_timing=True)
    backward_start = torch.cuda.Event(enable_timing=True)
    backward_end = torch.cuda.Event(enable_timing=True)
    optimizer_start = torch.cuda.Event(enable_timing=True)
    optimizer_end = torch.cuda.Event(enable_timing=True)
    step_end = torch.cuda.Event(enable_timing=True)

    step_start.record()
    forward_start.record()
    with nsa_backward_dispatch(mode):
        selected_output = parallel_module.parallel_nsa(
            q=state.data.q,
            k=state.data.k,
            v=state.data.v,
            g_cmp=None,
            g_slc=state.data.gate,
            g_swa=None,
            block_indices=state.data.indices,
            block_counts=state.data.counts,
            block_size=64,
            window_size=0,
            scale=SCALE,
        )
        layer_output = selected_output * state.gain.view(1, 1, 1, -1)
        layer_output = layer_output + state.bias.view(1, 1, 1, -1)
        forward_end.record()
        loss = layer_output.float().mean()
        backward_start.record()
        loss.backward()
        backward_end.record()
        parameter_gradients = {
            "gain": state.gain.grad.detach().clone() if capture else None,
            "bias": state.bias.grad.detach().clone() if capture else None,
        }
        optimizer_start.record()
        state.optimizer.step()
        optimizer_end.record()
    step_end.record()
    torch.cuda.synchronize()
    instrumentation.stop()

    decision = get_last_dispatch_decision()
    result: dict[str, Any] = {
        "mode": mode,
        "dispatch": None if decision is None else {
            "path": decision.path,
            "mode": decision.mode,
            "reasons": list(decision.reasons),
            "validation_cached": decision.validation_cached,
        },
        "timing_ms": {
            "preprocessing": instrumentation.elapsed("preprocessing"),
            "selected_forward": instrumentation.elapsed("selected_forward"),
            "selected_backward": instrumentation.elapsed("selected_backward"),
            "dispatcher_validation_wall": sum(instrumentation.dispatch_wall_ms),
            "layer_forward": forward_start.elapsed_time(forward_end),
            "layer_backward": backward_start.elapsed_time(backward_end),
            "optimizer": optimizer_start.elapsed_time(optimizer_end),
            "complete_step": step_start.elapsed_time(step_end),
        },
        "memory_bytes": {
            "allocated_before": allocated_before,
            "reserved_before": reserved_before,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "incremental_peak_allocated": torch.cuda.max_memory_allocated() - allocated_before,
            "incremental_peak_reserved": torch.cuda.max_memory_reserved() - reserved_before,
        },
        "loss": float(loss.detach().item()),
    }
    if decision is not None and decision.path == "a1":
        edges = int(state.data.counts.sum().item())
        blocks = math.ceil(state.data.length / 64)
        offsets = state.data.batch * 4 * (blocks + 1)
        result["explicit_a1_workspace_bytes"] = 4 * (offsets + edges)
    else:
        result["explicit_a1_workspace_bytes"] = 0

    if capture:
        if instrumentation.captured_selected is None:
            raise AssertionError("selected forward capture was not reached")
        result["tensors"] = {
            "selected_output": instrumentation.captured_selected,
            "layer_output": layer_output.detach().clone(),
            "q_gradient": state.data.q.grad.detach().clone(),
            "k_gradient": state.data.k.grad.detach().clone(),
            "v_gradient": state.data.v.grad.detach().clone(),
            "gate_gradient": state.data.gate.grad.detach().clone(),
            "gain_gradient": parameter_gradients["gain"],
            "bias_gradient": parameter_gradients["bias"],
            "updated_gain": state.gain.detach().clone(),
            "updated_bias": state.bias.detach().clone(),
        }
    return result


def compare_steps(reference: dict[str, Any], actual: dict[str, Any]) -> dict[str, Any]:
    output_names = ("selected_output", "layer_output")
    gradient_names = (
        "q_gradient", "k_gradient", "v_gradient", "gate_gradient",
        "gain_gradient", "bias_gradient", "updated_gain", "updated_bias",
    )
    metrics = {}
    passed = True
    for name in output_names + gradient_names:
        tolerance = 0.015 if name in output_names else 0.02
        reference_tensor = reference["tensors"][name]
        actual_tensor = actual["tensors"][name]
        error = relative_rmse(reference_tensor, actual_tensor)
        item_pass = finite(reference_tensor) and finite(actual_tensor) and error <= tolerance
        metrics[name] = {
            "relative_rmse": error,
            "tolerance": tolerance,
            "finite": finite(actual_tensor),
            "pass": item_pass,
        }
        passed &= item_pass
    loss_abs_error = abs(reference["loss"] - actual["loss"])
    loss_pass = math.isfinite(actual["loss"]) and loss_abs_error <= 1e-5
    metrics["loss"] = {
        "absolute_error": loss_abs_error,
        "tolerance": 1e-5,
        "finite": math.isfinite(actual["loss"]),
        "pass": loss_pass,
    }
    passed &= loss_pass
    return {"pass": passed, "metrics": metrics, "dispatch": actual["dispatch"]}


def run_correctness(output: Path) -> None:
    payload: dict[str, Any] = {
        "contract": {
            "dtype": "bfloat16",
            "accumulation": "FP32 where implemented by FLA/A1",
            "causal": True,
            "fixed_unique_indices": True,
            "shape": "B1,Hq64,Hkv4,Dqk192,Dv128,B64,K16,T2048",
            "output_relative_rmse_threshold": 0.015,
            "gradient_relative_rmse_threshold": 0.02,
        },
        "single_step": [],
        "multi_step": [],
        "negative_controls": [],
    }
    instrumentation = Instrumentation()
    with instrumentation.installed():
        for seed in CORRECTNESS_SEEDS:
            base = make_data(2048, seed)
            states = {mode: make_state(clone_data(base)) for mode in ("baseline", "auto", "a1")}
            results = {
                mode: run_step(state, mode, instrumentation, capture=True)
                for mode, state in states.items()
            }
            comparisons = {
                mode: compare_steps(results["baseline"], results[mode])
                for mode in ("auto", "a1")
            }
            payload["single_step"].append({
                "seed": seed,
                "pass": all(item["pass"] for item in comparisons.values()),
                "baseline_dispatch": results["baseline"]["dispatch"],
                "comparisons": comparisons,
            })
            del results, states, base
            gc.collect()
            torch.cuda.empty_cache()

        base = make_data(2048, 17)
        states = {mode: make_state(clone_data(base)) for mode in ("baseline", "auto", "a1")}
        for step in range(3):
            results = {
                mode: run_step(state, mode, instrumentation, capture=True)
                for mode, state in states.items()
            }
            comparisons = {
                mode: compare_steps(results["baseline"], results[mode])
                for mode in ("auto", "a1")
            }
            payload["multi_step"].append({
                "step": step,
                "pass": all(item["pass"] for item in comparisons.values()),
                "comparisons": comparisons,
            })
            del results
        del states, base
        gc.collect()
        torch.cuda.empty_cache()

        controls = (
            ("unsupported_length", UNSUPPORTED_LENGTH, 1, False),
            ("batch_two", 2048, 2, False),
            ("duplicate_active_blocks", 2048, 1, True),
        )
        for name, length, batch, duplicate in controls:
            data = make_data(length, 17, batch=batch, duplicate=duplicate)
            state = make_state(data)
            result = run_step(state, "auto", instrumentation, capture=False)
            decision = result["dispatch"]
            payload["negative_controls"].append({
                "name": name,
                "length": length,
                "batch": batch,
                "duplicate": duplicate,
                "status": "pass" if decision and decision["path"] == "baseline" else "fail",
                "dispatch": decision,
                "forward_backward_completed": True,
            })
            del result, state, data
            gc.collect()
            torch.cuda.empty_cache()

    payload["pass"] = (
        all(item["pass"] for item in payload["single_step"])
        and all(item["pass"] for item in payload["multi_step"])
        and all(item["status"] == "pass" for item in payload["negative_controls"])
        and all(item["baseline_dispatch"]["path"] == "baseline" for item in payload["single_step"])
    )
    payload["training_convergence_claimed"] = False
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "pass": payload["pass"],
        "single_step": len(payload["single_step"]),
        "multi_step": len(payload["multi_step"]),
        "negative_controls": len(payload["negative_controls"]),
    }, sort_keys=True))
    if not payload["pass"]:
        raise SystemExit(1)


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    timing_names = tuple(samples[0]["timing_ms"])
    return {
        "count": len(samples),
        "timings": {
            name: distribution([sample["timing_ms"][name] for sample in samples])
            for name in timing_names
        },
        "memory": {
            name: distribution([float(sample["memory_bytes"][name]) / 2**20 for sample in samples])
            for name in samples[0]["memory_bytes"]
        },
        "explicit_a1_workspace_mib": distribution([
            float(sample["explicit_a1_workspace_bytes"]) / 2**20 for sample in samples
        ]),
        "a1_dispatch_percent": 100.0 * sum(
            sample["dispatch"] is not None and sample["dispatch"]["path"] == "a1"
            for sample in samples
        ) / len(samples),
        "raw_samples": samples,
    }


def warm_up(
    state: WorkloadState,
    mode: str,
    instrumentation: Instrumentation,
    count: int,
) -> None:
    for _ in range(count):
        run_step(state, mode, instrumentation, capture=False)
    reset_state_parameters(state)
    clear_gradients(state)
    torch.cuda.synchronize()


def calibration(
    length: int,
    instrumentation: Instrumentation,
    warmups: int,
    repetitions: int,
) -> dict[str, Any]:
    processes_before = gpu_processes()
    data = make_data(length, 7000 + length)
    states = {mode: make_state(data) for mode in ("baseline", "a1")}
    for mode, state in states.items():
        warm_up(state, mode, instrumentation, warmups)
    samples = {"baseline": [], "a1": []}
    for repetition in range(repetitions):
        order = ("baseline", "a1") if repetition % 2 == 0 else ("a1", "baseline")
        for mode in order:
            samples[mode].append(run_step(states[mode], mode, instrumentation))
    result = {
        "gpu_processes_before": processes_before,
        "modes": {mode: summarize_samples(values) for mode, values in samples.items()},
    }
    del states, data
    gc.collect()
    torch.cuda.empty_cache()
    return result


def alternating_measurement(
    length: int,
    instrumentation: Instrumentation,
    warmups: int,
    repetitions: int,
    *,
    unsupported: bool = False,
) -> dict[str, Any]:
    processes_before = gpu_processes()
    data = make_data(length, 8000 + length)
    states = {mode: make_state(data) for mode in ("baseline", "auto")}
    for mode, state in states.items():
        warm_up(state, mode, instrumentation, warmups)
    samples = {"baseline": [], "auto": []}
    for repetition in range(repetitions):
        order = ("baseline", "auto") if repetition % 2 == 0 else ("auto", "baseline")
        for mode in order:
            samples[mode].append(run_step(states[mode], mode, instrumentation))
    result = {
        "length": length,
        "unsupported_fallback": unsupported,
        "gpu_processes_before": processes_before,
        "modes": {mode: summarize_samples(values) for mode, values in samples.items()},
    }
    del states, data
    gc.collect()
    torch.cuda.empty_cache()
    return result


def write_benchmark_csv(payload: dict[str, Any], output: Path) -> None:
    fields = [
        "length", "unsupported_fallback", "mode", "samples", "a1_dispatch_percent",
        "preprocessing_median_ms", "selected_forward_median_ms",
        "selected_backward_median_ms", "layer_forward_median_ms",
        "layer_backward_median_ms", "optimizer_median_ms", "complete_step_median_ms",
        "complete_step_p80_ms", "complete_step_p95_ms", "complete_step_cv",
        "peak_allocated_mib", "peak_reserved_mib", "incremental_peak_allocated_mib",
        "explicit_a1_workspace_mib",
    ]
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for case in payload["measurements"]:
            for mode, result in case["modes"].items():
                timings = result["timings"]
                memory = result["memory"]
                writer.writerow({
                    "length": case["length"],
                    "unsupported_fallback": case["unsupported_fallback"],
                    "mode": mode,
                    "samples": result["count"],
                    "a1_dispatch_percent": result["a1_dispatch_percent"],
                    "preprocessing_median_ms": timings["preprocessing"]["median_ms"],
                    "selected_forward_median_ms": timings["selected_forward"]["median_ms"],
                    "selected_backward_median_ms": timings["selected_backward"]["median_ms"],
                    "layer_forward_median_ms": timings["layer_forward"]["median_ms"],
                    "layer_backward_median_ms": timings["layer_backward"]["median_ms"],
                    "optimizer_median_ms": timings["optimizer"]["median_ms"],
                    "complete_step_median_ms": timings["complete_step"]["median_ms"],
                    "complete_step_p80_ms": timings["complete_step"]["p80_ms"],
                    "complete_step_p95_ms": timings["complete_step"]["p95_ms"],
                    "complete_step_cv": timings["complete_step"]["coefficient_of_variation"],
                    "peak_allocated_mib": memory["peak_allocated"]["median_ms"],
                    "peak_reserved_mib": memory["peak_reserved"]["median_ms"],
                    "incremental_peak_allocated_mib": memory["incremental_peak_allocated"]["median_ms"],
                    "explicit_a1_workspace_mib": result["explicit_a1_workspace_mib"]["median_ms"],
                })


def run_benchmark(
    output: Path,
    csv_output: Path,
    prediction_output: Path,
    *,
    warmups: int,
    repetitions: int,
    calibration_repetitions: int,
) -> None:
    payload: dict[str, Any] = {
        "protocol": {
            "warmups": warmups,
            "repetitions": repetitions,
            "calibration_repetitions": calibration_repetitions,
            "timing": "synchronized CUDA events after compilation/autotuning warm-up",
            "order": "baseline/auto alternating by repetition",
            "mean_pooling_attribution": "shared preprocessing; excluded from A1 component speedup",
        },
        "calibration": {},
        "measurements": [],
    }
    instrumentation = Instrumentation()
    with instrumentation.installed():
        for length in PERFORMANCE_LENGTHS:
            payload["calibration"][str(length)] = calibration(
                length, instrumentation, warmups, calibration_repetitions,
            )

        predictions = []
        for length in PERFORMANCE_LENGTHS:
            item = payload["calibration"][str(length)]["modes"]
            baseline_step = item["baseline"]["timings"]["complete_step"]["median_ms"]
            baseline_selected = item["baseline"]["timings"]["selected_backward"]["median_ms"]
            a1_selected = item["a1"]["timings"]["selected_backward"]["median_ms"]
            predicted_step = baseline_step - baseline_selected + a1_selected
            predictions.append({
                "length": length,
                "baseline_step_ms": baseline_step,
                "baseline_selected_backward_ms": baseline_selected,
                "forced_a1_selected_backward_ms": a1_selected,
                "baseline_fraction_in_selected_backward": baseline_selected / baseline_step,
                "selected_backward_speedup": baseline_selected / a1_selected,
                "predicted_auto_step_ms": predicted_step,
                "predicted_complete_step_speedup": baseline_step / predicted_step,
            })
        prediction_payload = {
            "recorded_before_automatic_dispatch_measurement": True,
            "formula": "baseline_step / (baseline_step - baseline_selected_backward + a1_selected_backward)",
            "mean_pooling_patch_attribution": "shared dependency preprocessing; no A1 speedup credit",
            "predictions": predictions,
        }
        prediction_output.parent.mkdir(parents=True, exist_ok=True)
        prediction_output.write_text(json.dumps(prediction_payload, indent=2, sort_keys=True) + "\n")

        for length in PERFORMANCE_LENGTHS:
            payload["measurements"].append(alternating_measurement(
                length, instrumentation, warmups, repetitions,
            ))
        payload["measurements"].append(alternating_measurement(
            UNSUPPORTED_LENGTH, instrumentation, warmups,
            max(3, repetitions // 2), unsupported=True,
        ))

    payload["prediction_file"] = str(prediction_output)
    payload["prediction"] = prediction_payload
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_benchmark_csv(payload, csv_output)
    print(json.dumps({
        "lengths": [item["length"] for item in payload["measurements"]],
        "repetitions": repetitions,
        "prediction_recorded_first": True,
    }, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    correctness = subparsers.add_parser("correctness")
    correctness.add_argument("--output", type=Path, required=True)
    benchmark = subparsers.add_parser("benchmark")
    benchmark.add_argument("--output", type=Path, required=True)
    benchmark.add_argument("--csv", type=Path, required=True)
    benchmark.add_argument("--prediction", type=Path, required=True)
    benchmark.add_argument("--warmups", type=int, default=3)
    benchmark.add_argument("--repetitions", type=int, default=10)
    benchmark.add_argument("--calibration-repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.command == "correctness":
        run_correctness(args.output)
    else:
        run_benchmark(
            args.output, args.csv, args.prediction,
            warmups=args.warmups,
            repetitions=args.repetitions,
            calibration_repetitions=args.calibration_repetitions,
        )


if __name__ == "__main__":
    main()

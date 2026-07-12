"""Conservative runtime dispatch for the frozen A1 selected backward path."""

from __future__ import annotations

import contextlib
import math
import os
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterator

import torch
import triton
import triton.language as tl


class DispatchMode(str, Enum):
    AUTO = "auto"
    BASELINE = "baseline"
    A1 = "a1"


class A1DispatchError(ValueError):
    """Raised when forced A1 inputs do not satisfy the frozen contract."""


@dataclass(frozen=True)
class DispatchSpec:
    batch: int
    length: int
    query_heads: int
    kv_heads: int
    qk_dim: int
    value_dim: int
    topk: int
    block_size: int
    dtype: torch.dtype
    output_dtype: torch.dtype
    lse_dtype: torch.dtype
    indices_dtype: torch.dtype
    counts_kind: str
    counts_dtype: torch.dtype | None
    device_type: str
    capability: tuple[int, int] | None
    device_name: str | None
    tensors_contiguous: bool
    indices_contiguous: bool
    counts_contiguous: bool
    offsets_present: bool
    token_indices_present: bool
    scale: float | None
    floating_dtypes_supported: bool


@dataclass(frozen=True)
class DispatchDecision:
    path: str
    mode: str
    reasons: tuple[str, ...]
    validation_cached: bool = False


SUPPORTED_LENGTHS = frozenset((2048, 4096, 8192, 16384, 32768, 65536))
EXPECTED_SCALE = 192**-0.5
DISPATCH_ENV = "NSA_BACKWARD_DISPATCH"

_mode_lock = threading.Lock()
_override_mode: DispatchMode | None = None
_last_decision_global: DispatchDecision | None = None

_VALIDATION_CACHE_LIMIT = 128
_validation_cache: OrderedDict[
    tuple[int, int, int, int, int, int],
    tuple[weakref.ReferenceType[torch.Tensor], weakref.ReferenceType[torch.Tensor]],
] = OrderedDict()
_validation_lock = threading.Lock()


def _coerce_mode(value: str | DispatchMode) -> DispatchMode:
    try:
        return value if isinstance(value, DispatchMode) else DispatchMode(value.lower())
    except (AttributeError, ValueError) as error:
        choices = ", ".join(mode.value for mode in DispatchMode)
        raise ValueError(f"invalid NSA backward dispatch mode {value!r}; expected one of {choices}") from error


def get_dispatch_mode() -> DispatchMode:
    with _mode_lock:
        explicit = _override_mode
    if explicit is not None:
        return explicit
    return _coerce_mode(os.environ.get(DISPATCH_ENV, DispatchMode.AUTO.value))


@contextlib.contextmanager
def nsa_backward_dispatch(mode: str | DispatchMode) -> Iterator[None]:
    """Temporarily set the process-wide research dispatch override."""
    global _override_mode
    with _mode_lock:
        previous = _override_mode
        _override_mode = _coerce_mode(mode)
    try:
        yield
    finally:
        with _mode_lock:
            _override_mode = previous


def get_last_dispatch_decision() -> DispatchDecision | None:
    return _last_decision_global


def clear_dispatch_validation_cache() -> None:
    with _validation_lock:
        _validation_cache.clear()


def _validate_common_shapes(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor | int,
) -> None:
    if any(tensor.ndim != 4 for tensor in (q, k, v, o, do)) or lse.ndim != 3:
        raise ValueError("NSA backward expects rank-4 q/k/v/o/do and rank-3 lse")
    batch, length, query_heads, qk_dim = q.shape
    if k.shape[:2] != (batch, length) or v.shape[:2] != (batch, length):
        raise ValueError("q, k, and v batch/sequence dimensions must match")
    kv_heads = k.shape[2]
    if kv_heads <= 0 or query_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if k.shape[-1] != qk_dim or v.shape[2] != kv_heads:
        raise ValueError("q/k dimensions or k/v KV-head counts do not match")
    expected_output = (batch, length, query_heads, v.shape[-1])
    if o.shape != expected_output or do.shape != expected_output:
        raise ValueError(f"o and do must have shape {expected_output}")
    if lse.shape != (batch, length, query_heads):
        raise ValueError(f"lse must have shape {(batch, length, query_heads)}")
    if block_indices.ndim != 4 or block_indices.shape[:3] != (batch, length, kv_heads):
        raise ValueError("block_indices must have shape [B,T,Hkv,topk]")
    if isinstance(block_counts, torch.Tensor) and block_counts.shape != (batch, length, kv_heads):
        raise ValueError("tensor block_counts must have shape [B,T,Hkv]")
    tensors = (q, k, v, o, lse, do, block_indices)
    if any(tensor.device != q.device for tensor in tensors):
        raise ValueError("all NSA backward tensors must be on the same device")
    if isinstance(block_counts, torch.Tensor) and block_counts.device != q.device:
        raise ValueError("block_counts must be on the same device as q")


def make_dispatch_spec(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor | int,
    block_size: int,
    scale: float | None,
    offsets: torch.Tensor | None,
    token_indices: torch.Tensor | None,
) -> DispatchSpec:
    _validate_common_shapes(q, k, v, o, lse, do, block_indices, block_counts)
    capability = torch.cuda.get_device_capability(q.device) if q.is_cuda else None
    device_name = torch.cuda.get_device_name(q.device) if q.is_cuda else None
    tensors = (q, k, v, o, lse, do)
    return DispatchSpec(
        batch=q.shape[0], length=q.shape[1], query_heads=q.shape[2],
        kv_heads=k.shape[2], qk_dim=q.shape[-1], value_dim=v.shape[-1],
        topk=block_indices.shape[-1], block_size=block_size, dtype=q.dtype,
        output_dtype=o.dtype, lse_dtype=lse.dtype, indices_dtype=block_indices.dtype,
        counts_kind="tensor" if isinstance(block_counts, torch.Tensor) else "scalar",
        counts_dtype=block_counts.dtype if isinstance(block_counts, torch.Tensor) else None,
        device_type=q.device.type, capability=capability, device_name=device_name,
        tensors_contiguous=all(tensor.is_contiguous() for tensor in tensors),
        indices_contiguous=block_indices.is_contiguous(),
        counts_contiguous=block_counts.is_contiguous() if isinstance(block_counts, torch.Tensor) else False,
        offsets_present=offsets is not None, token_indices_present=token_indices is not None,
        scale=scale,
        floating_dtypes_supported=all(
            tensor.dtype == torch.bfloat16 for tensor in (q, k, v, o, do)
        ),
    )


def static_contract_reasons(spec: DispatchSpec) -> tuple[str, ...]:
    """Return every reason a shape is outside the Phase 4A production predicate."""
    reasons: list[str] = []
    if spec.device_type != "cuda":
        reasons.append("device is not CUDA")
    if spec.capability != (9, 0):
        reasons.append("device capability is not SM90")
    if spec.device_name is None or "H100" not in spec.device_name:
        reasons.append("GPU is not an H100")
    if not spec.floating_dtypes_supported:
        reasons.append("q/k/v/o/do must use BF16")
    if spec.lse_dtype != torch.float32:
        reasons.append("lse must use FP32")
    if spec.batch != 1:
        reasons.append("automatic A1 dispatch requires batch size 1")
    if (spec.query_heads, spec.kv_heads) != (64, 4):
        reasons.append("automatic A1 dispatch requires Hq=64 and Hkv=4")
    if spec.query_heads // spec.kv_heads != 16:
        reasons.append("automatic A1 dispatch requires GQA=16")
    if (spec.qk_dim, spec.value_dim) != (192, 128):
        reasons.append("automatic A1 dispatch requires Dqk=192 and Dv=128")
    if spec.block_size != 64 or spec.topk != 16:
        reasons.append("automatic A1 dispatch requires block_size=64 and topk=16")
    if spec.length not in SUPPORTED_LENGTHS:
        reasons.append("sequence length is not one of the six Phase 4A lengths")
    if spec.indices_dtype != torch.int64 or not spec.indices_contiguous:
        reasons.append("block_indices must be contiguous int64")
    if spec.counts_kind != "tensor" or spec.counts_dtype != torch.int64 or not spec.counts_contiguous:
        reasons.append("block_counts must be a contiguous int64 tensor")
    if not spec.tensors_contiguous:
        reasons.append("q/k/v/o/lse/do must use contiguous BTHD layout")
    if spec.offsets_present or spec.token_indices_present:
        reasons.append("variable-length offsets are outside the A1 contract")
    if spec.scale is None or not math.isclose(float(spec.scale), EXPECTED_SCALE, rel_tol=0.0, abs_tol=1e-12):
        reasons.append("scale differs from Dqk**-0.5 used in Phase 4A")
    return tuple(reasons)


def _cache_key(indices: torch.Tensor, counts: torch.Tensor) -> tuple[int, int, int, int, int, int]:
    return (
        id(indices), indices._version, indices.data_ptr(),
        id(counts), counts._version, counts.data_ptr(),
    )


def _validation_cache_hit(indices: torch.Tensor, counts: torch.Tensor) -> bool:
    key = _cache_key(indices, counts)
    with _validation_lock:
        refs = _validation_cache.get(key)
        if refs is None or refs[0]() is not indices or refs[1]() is not counts:
            return False
        _validation_cache.move_to_end(key)
        return True


def _cache_valid_selection(indices: torch.Tensor, counts: torch.Tensor) -> None:
    key = _cache_key(indices, counts)
    with _validation_lock:
        _validation_cache[key] = (weakref.ref(indices), weakref.ref(counts))
        _validation_cache.move_to_end(key)
        while len(_validation_cache) > _VALIDATION_CACHE_LIMIT:
            _validation_cache.popitem(last=False)


@triton.jit
def _validate_selection_kernel(
    block_indices,
    block_counts,
    flags,
    T: tl.constexpr,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    query = (row // H) % T
    count = tl.load(block_counts + row)
    slots = tl.arange(0, TOPK)
    ids = tl.load(block_indices + row * TOPK + slots)
    active = slots < count
    malformed_count = (count < 1) | (count > TOPK)
    malformed_ids = tl.sum(
        tl.where(active & ((ids < 0) | (ids > query // BLOCK_SIZE)), 1, 0)
    ) > 0
    duplicate = False
    for i in tl.static_range(TOPK):
        selected = tl.sum(tl.where(slots == i, ids, 0))
        duplicate |= tl.sum(
            tl.where(active & (slots > i) & (ids == selected), 1, 0)
        ) > 0
    value = malformed_count.to(tl.int32)
    value |= malformed_ids.to(tl.int32) * 2
    value |= duplicate.to(tl.int32) * 4
    tl.atomic_or(flags, value)


@torch.no_grad()
def validate_active_selection(
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    block_size: int,
) -> tuple[bool, bool]:
    """Return `(unique, cached)` or raise for malformed active selections."""
    if _validation_cache_hit(block_indices, block_counts):
        return True, True
    batch, length, heads, topk = block_indices.shape
    flags = torch.zeros((), device=block_indices.device, dtype=torch.int32)
    _validate_selection_kernel[(batch * length * heads,)](
        block_indices, block_counts, flags, T=length, H=heads, TOPK=topk,
        BLOCK_SIZE=block_size, num_warps=1, num_stages=1,
    )
    value = int(flags.item())
    if value & 1:
        raise ValueError("block_counts entries must lie in [1, topk]")
    if value & 2:
        raise ValueError("active block IDs must be in-range and causal")
    if value & 4:
        return False, False
    _cache_valid_selection(block_indices, block_counts)
    return True, False


def make_dispatch_decision(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor | int,
    block_size: int,
    scale: float | None,
    offsets: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    mode: str | DispatchMode | None = None,
) -> DispatchDecision:
    selected_mode = get_dispatch_mode() if mode is None else _coerce_mode(mode)
    spec = make_dispatch_spec(
        q, k, v, o, lse, do, block_indices, block_counts, block_size, scale,
        offsets, token_indices,
    )
    reasons = static_contract_reasons(spec)
    if selected_mode is DispatchMode.BASELINE:
        return DispatchDecision("baseline", selected_mode.value, ("forced baseline",))
    if reasons:
        if selected_mode is DispatchMode.A1:
            raise A1DispatchError("forced A1 rejected input: " + "; ".join(reasons))
        return DispatchDecision("baseline", selected_mode.value, reasons)
    assert isinstance(block_counts, torch.Tensor)
    unique, cached = validate_active_selection(block_indices, block_counts, block_size)
    if not unique:
        if selected_mode is DispatchMode.A1:
            raise A1DispatchError("forced A1 requires unique active block IDs")
        return DispatchDecision(
            "baseline", selected_mode.value, ("duplicate active block IDs",), cached,
        )
    return DispatchDecision("a1", selected_mode.value, (), cached)


@torch.compiler.disable
def dispatch_parallel_nsa_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor | int,
    block_size: int,
    scale: float | None,
    offsets: torch.Tensor | None,
    token_indices: torch.Tensor | None,
    *,
    baseline_fn: Callable,
    a1_fn: Callable | None = None,
):
    """Dispatch backward while preserving the original FLA call contract."""
    global _last_decision_global
    decision = make_dispatch_decision(
        q, k, v, o, lse, do, block_indices, block_counts, block_size, scale,
        offsets, token_indices,
    )
    _last_decision_global = decision
    if decision.path == "baseline":
        return baseline_fn(
            q, k, v, o, lse, do, block_indices, block_counts, block_size,
            scale, offsets, token_indices,
        )
    if a1_fn is None:
        try:
            from phase3.remediation.implementation import (
                A1_REMEDIATION_FLAG,
                parallel_nsa_bwd_a1_selected,
            )
        except ModuleNotFoundError as error:
            if not (error.name or "").startswith("phase3"):
                raise
            if decision.mode == DispatchMode.A1.value:
                raise A1DispatchError("forced A1 implementation is unavailable") from error
            fallback = DispatchDecision(
                "baseline", decision.mode, ("A1 implementation is unavailable",),
                decision.validation_cached,
            )
            _last_decision_global = fallback
            return baseline_fn(
                q, k, v, o, lse, do, block_indices, block_counts, block_size,
                scale, offsets, token_indices,
            )

        def a1_fn(*args):
            return parallel_nsa_bwd_a1_selected(
                *args[:10], variant="deferred_map",
                development_flag=A1_REMEDIATION_FLAG,
                trusted_validated_indices=True,
            )[:3]

    return a1_fn(
        q, k, v, o, lse, do, block_indices, block_counts, block_size, scale,
    )


__all__ = [
    "A1DispatchError", "DispatchDecision", "DispatchMode", "DispatchSpec",
    "SUPPORTED_LENGTHS", "clear_dispatch_validation_cache",
    "dispatch_parallel_nsa_bwd", "get_dispatch_mode",
    "get_last_dispatch_decision", "make_dispatch_decision", "make_dispatch_spec",
    "nsa_backward_dispatch", "static_contract_reasons", "validate_active_selection",
]

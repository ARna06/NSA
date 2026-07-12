"""Independent query-chunked PyTorch oracle for selected attention."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch


@dataclass
class ChunkedOracleResult:
    output: torch.Tensor
    dq: torch.Tensor
    dk: torch.Tensor
    dv: torch.Tensor
    chunk_size: int
    number_of_chunks: int
    wall_time_seconds: float
    peak_allocated_bytes: int
    peak_reserved_bytes: int


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    upstream: torch.Tensor,
    block_size: int,
    query_chunk_size: int,
) -> tuple[int, int, int, int, int, int]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or upstream.ndim != 4:
        raise ValueError("q, k, v, and upstream must be rank-4 BTHD tensors")
    batch, length, query_heads, qk_dim = q.shape
    if batch != 1:
        raise ValueError("the exact-length chunked oracle currently requires batch size 1")
    if k.shape[:2] != (batch, length) or v.shape[:2] != (batch, length):
        raise ValueError("q, k, and v batch/sequence dimensions must match")
    kv_heads = k.shape[2]
    if query_heads % kv_heads:
        raise ValueError("query heads must be divisible by KV heads")
    if k.shape[-1] != qk_dim or v.shape[2] != kv_heads:
        raise ValueError("incompatible q/k/v head dimensions")
    if upstream.shape != (batch, length, query_heads, v.shape[-1]):
        raise ValueError("upstream must match selected-attention output shape")
    if block_indices.ndim != 4 or block_indices.shape[:3] != (batch, length, kv_heads):
        raise ValueError("block_indices must have shape [B,T,Hkv,topk]")
    if block_indices.dtype != torch.int64 or block_indices.requires_grad:
        raise ValueError("block_indices must be a non-differentiable int64 tensor")
    if block_counts.shape != (batch, length, kv_heads) or block_counts.dtype != torch.int64:
        raise ValueError("block_counts must be int64 with shape [B,T,Hkv]")
    if block_size <= 0 or query_chunk_size <= 0:
        raise ValueError("block and query chunk sizes must be positive")
    if any(tensor.device != q.device for tensor in (k, v, upstream, block_indices, block_counts)):
        raise ValueError("all inputs must share one device")
    return length, query_heads, kv_heads, qk_dim, v.shape[-1], block_indices.shape[-1]


def selected_attention_chunked_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    upstream: torch.Tensor,
    block_size: int,
    *,
    query_chunk_size: int,
    scale: float | None = None,
) -> ChunkedOracleResult:
    """Compute complete O/dQ/dK/dV while releasing each query-chunk graph.

    The inputs and fixed selection metadata remain unchanged. Every query chunk
    gathers only its selected KV tokens, computes causal attention in FP32,
    contracts with the fixed upstream gradient, and calls PyTorch autograd.
    Global FP32 K/V leaves retain accumulated gradients across chunks; their
    gradients are initialized only before the first chunk. Each dQ slice and
    output slice is detached into complete result tensors before its graph is
    released.
    """
    length, query_heads, kv_heads, qk_dim, value_dim, topk = _validate_inputs(
        q, k, v, block_indices, block_counts, upstream, block_size, query_chunk_size
    )
    group_size = query_heads // kv_heads
    scale = qk_dim**-0.5 if scale is None else scale
    device = q.device

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    k_reference = k.detach().float().requires_grad_(True)
    v_reference = v.detach().float().requires_grad_(True)
    k_reference.grad = None
    v_reference.grad = None
    output = torch.empty(
        (1, length, query_heads, value_dim), device=device, dtype=torch.float32
    )
    dq = torch.empty((1, length, query_heads, qk_dim), device=device, dtype=torch.float32)
    token_offsets = torch.arange(block_size, device=device, dtype=torch.int64)
    head_indices = torch.arange(kv_heads, device=device, dtype=torch.int64)[None, :, None]
    slot_indices = torch.arange(topk, device=device, dtype=torch.int64)[None, None, :]

    for begin in range(0, length, query_chunk_size):
        end = min(begin + query_chunk_size, length)
        chunk_length = end - begin
        q_chunk = q[:, begin:end].detach().float().requires_grad_(True)
        upstream_chunk = upstream[:, begin:end].detach().float()
        blocks = block_indices[0, begin:end]
        counts = block_counts[0, begin:end]

        positions = blocks[..., None] * block_size + token_offsets
        positions = positions.reshape(chunk_length, kv_heads, topk * block_size)
        active_slots = slot_indices < counts[..., None]
        active_tokens = active_slots[..., None].expand(-1, -1, -1, block_size)
        active_tokens = active_tokens.reshape(chunk_length, kv_heads, topk * block_size)
        nonnegative_blocks = (blocks[..., None] >= 0).expand(-1, -1, -1, block_size)
        nonnegative_blocks = nonnegative_blocks.reshape(
            chunk_length, kv_heads, topk * block_size
        )
        query_positions = torch.arange(begin, end, device=device, dtype=torch.int64)
        valid = (
            active_tokens
            & nonnegative_blocks
            & (positions >= 0)
            & (positions < length)
            & (positions <= query_positions[:, None, None])
        )
        if not bool(valid.any(dim=-1).all().item()):
            raise ValueError("every query/KV-head row must select a causal token")

        safe_positions = positions.clamp(0, length - 1)
        gather_heads = head_indices.expand(chunk_length, -1, topk * block_size)
        selected_k = k_reference[0, safe_positions, gather_heads]
        selected_v = v_reference[0, safe_positions, gather_heads]
        q_grouped = q_chunk.reshape(chunk_length, kv_heads, group_size, qk_dim)
        scores = torch.einsum("chgd,chnd->chgn", q_grouped * scale, selected_k)
        scores = scores.masked_fill(~valid[:, :, None, :], float("-inf"))
        probabilities = torch.softmax(scores, dim=-1)
        output_chunk = torch.einsum("chgn,chnv->chgv", probabilities, selected_v)
        output_chunk = output_chunk.reshape(chunk_length, query_heads, value_dim)
        loss = (output_chunk * upstream_chunk[0]).sum()
        loss.backward()

        output[0, begin:end].copy_(output_chunk.detach())
        dq[0, begin:end].copy_(q_chunk.grad[0].detach())
        del (
            loss,
            output_chunk,
            probabilities,
            scores,
            q_grouped,
            selected_k,
            selected_v,
            gather_heads,
            safe_positions,
            valid,
            positions,
            active_tokens,
            nonnegative_blocks,
            active_slots,
            blocks,
            counts,
            upstream_chunk,
            q_chunk,
        )

    if k_reference.grad is None or v_reference.grad is None:
        raise AssertionError("chunked backward did not produce K/V gradients")
    torch.cuda.synchronize(device)
    wall_time = time.perf_counter() - started
    result = ChunkedOracleResult(
        output=output,
        dq=dq,
        dk=k_reference.grad.detach(),
        dv=v_reference.grad.detach(),
        chunk_size=query_chunk_size,
        number_of_chunks=math.ceil(length / query_chunk_size),
        wall_time_seconds=wall_time,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
    )
    return result


__all__ = ["ChunkedOracleResult", "selected_attention_chunked_reference"]

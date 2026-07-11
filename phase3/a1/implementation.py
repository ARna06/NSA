"""Restricted A1 reverse-query-map backward prototype.

The upstream FLA symbols and dispatcher are intentionally untouched. This module
defines a separately named dK/dV kernel and requires an explicit development
flag before it can run.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl

from native_sparse_attention.ops.parallel import (
    parallel_nsa_bwd_kernel_dq,
    parallel_nsa_bwd_preprocess,
)


A1_DEVELOPMENT_FLAG = "a1_compact_reverse_map"


@dataclass(frozen=True)
class ReverseQueryMap:
    """CSR-like query lists for each `(batch, KV head, KV block)` owner.

    Persistent storage is `O(B*Hkv*ceil(T/BS) + E)`, where `E` is the number
    of active, in-range, causally valid query-to-block edges. Offsets and query
    IDs are int32, so persistent bytes are `4*(B*Hkv*(M+1) + E)`.
    """

    offsets: torch.Tensor
    query_ids: torch.Tensor
    edge_count: int
    num_blocks: int
    persistent_bytes: int
    validated: bool = False


def _require_input_contract(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    block_size: int,
) -> None:
    batch, length, kv_heads, qk_dim = k.shape
    query_heads = q.shape[2]
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("A1 requires BF16 q, k, and v")
    if q.shape != (batch, length, 64, 192):
        raise ValueError(f"A1 requires q=[B,T,64,192], got {tuple(q.shape)}")
    if kv_heads != 4 or qk_dim != 192 or v.shape != (batch, length, 4, 128):
        raise ValueError("A1 requires Hkv=4, Dqk=192, and Dv=128")
    if query_heads // kv_heads != 16:
        raise ValueError("A1 requires GQA=16")
    if block_size != 64 or block_indices.shape != (batch, length, 4, 16):
        raise ValueError("A1 requires block_size=64 and topk=16")
    if block_counts.shape != (batch, length, 4):
        raise ValueError("block_counts must have shape [B,T,Hkv]")
    if block_indices.dtype != torch.int64 or block_counts.dtype != torch.int64:
        raise ValueError("A1 indices and counts must be int64")


def _edge_keys(
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    block_size: int,
    *,
    check_counts: bool = True,
) -> tuple[torch.Tensor, int]:
    """Return deterministic `(destination, query)` keys for valid edges."""
    batch, length, kv_heads, topk = block_indices.shape
    num_blocks = triton.cdiv(length, block_size)
    if check_counts and bool(((block_counts < 0) | (block_counts > topk)).any().item()):
        raise ValueError("block_counts must lie in [0, topk]")

    slots = torch.arange(topk, device=block_indices.device).view(1, 1, 1, topk)
    queries = torch.arange(length, device=block_indices.device).view(1, length, 1, 1)
    active = slots < block_counts[..., None]
    valid = (
        active
        & (block_indices >= 0)
        & (block_indices < num_blocks)
        & (block_indices * block_size <= queries)
    )
    linear = valid.reshape(-1).nonzero(as_tuple=False).flatten()
    flat_blocks = block_indices.reshape(-1)
    blocks = flat_blocks[linear]
    queries_for_edges = torch.div(linear, kv_heads * topk, rounding_mode="floor").remainder(length)
    heads = torch.div(linear, topk, rounding_mode="floor").remainder(kv_heads)
    batches = torch.div(linear, length * kv_heads * topk, rounding_mode="floor")
    destinations = (batches * kv_heads + heads) * num_blocks + blocks
    keys = destinations * length + queries_for_edges
    return keys, num_blocks


def build_reverse_query_map(
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    block_size: int = 64,
    *,
    validate: bool = False,
    trusted_validated_indices: bool = False,
) -> ReverseQueryMap:
    """Build deterministic owner lists ordered by destination then query.

    The construction uses integer filtering, a deterministic sort, and an
    integer histogram. No floating-point atomics or nondeterministic reduction
    order is involved. Temporary sort workspace is measured by the benchmark
    harness rather than included in `persistent_bytes`.
    """
    batch, length, kv_heads, _ = block_indices.shape
    keys, num_blocks = _edge_keys(
        block_indices, block_counts, block_size,
        check_counts=not trusted_validated_indices,
    )
    sorted_keys = torch.sort(keys, stable=True).values
    if sorted_keys.numel() > torch.iinfo(torch.int32).max:
        raise OverflowError("A1 int32 edge offsets overflow")
    if (
        not trusted_validated_indices
        and sorted_keys.numel()
        and bool((sorted_keys[1:] == sorted_keys[:-1]).any().item())
    ):
        raise ValueError("A1 requires unique active block IDs per query/KV-head row")

    destinations = torch.div(sorted_keys, length, rounding_mode="floor")
    query_ids = sorted_keys.remainder(length).to(torch.int32).contiguous()
    owner_count = batch * kv_heads * num_blocks
    counts = torch.bincount(destinations, minlength=owner_count)
    flat_offsets = torch.empty(owner_count + batch * kv_heads, device=block_indices.device, dtype=torch.int32)
    owner_counts = counts.reshape(batch * kv_heads, num_blocks)
    offsets = flat_offsets.reshape(batch * kv_heads, num_blocks + 1)
    offsets[:, 0] = 0
    offsets[:, 1:] = owner_counts.cumsum(-1, dtype=torch.int32)
    base = owner_counts.sum(-1, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    offsets[1:] += base[:-1, None]
    offsets = offsets.reshape(batch, kv_heads, num_blocks + 1).contiguous()

    result = ReverseQueryMap(
        offsets=offsets,
        query_ids=query_ids,
        edge_count=query_ids.numel(),
        num_blocks=num_blocks,
        persistent_bytes=offsets.numel() * offsets.element_size() + query_ids.numel() * query_ids.element_size(),
    )
    if validate:
        validate_reverse_query_map(result, block_indices, block_counts, block_size)
        result = replace(result, validated=True)
    return result


def validate_reverse_query_map(
    reverse_map: ReverseQueryMap,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    block_size: int = 64,
) -> None:
    """Independently verify exact edge coverage, ordering, and CSR bounds."""
    batch, length, kv_heads, _ = block_indices.shape
    expected_keys, num_blocks = _edge_keys(block_indices, block_counts, block_size)
    expected_keys = torch.sort(expected_keys, stable=True).values
    if reverse_map.num_blocks != num_blocks:
        raise AssertionError("reverse-map block extent mismatch")
    if reverse_map.offsets.shape != (batch, kv_heads, num_blocks + 1):
        raise AssertionError("reverse-map offsets shape mismatch")
    flat_offsets = reverse_map.offsets.reshape(batch * kv_heads, num_blocks + 1)
    if bool((flat_offsets[:, 1:] < flat_offsets[:, :-1]).any().item()):
        raise AssertionError("reverse-map offsets are not monotonic")
    starts = torch.cat((flat_offsets[:1, :1].reshape(-1), flat_offsets[:-1, -1]))
    if bool((flat_offsets[:, 0] != starts).any().item()):
        raise AssertionError("reverse-map owner ranges are not contiguous")
    if int(flat_offsets[-1, -1].item()) != reverse_map.edge_count:
        raise AssertionError("reverse-map terminal offset mismatch")
    if reverse_map.query_ids.dtype != torch.int32:
        raise AssertionError("reverse-map query IDs must be int32")
    if reverse_map.edge_count and bool(
        ((reverse_map.query_ids < 0) | (reverse_map.query_ids >= length)).any().item()
    ):
        raise AssertionError("reverse-map query ID out of range")

    owner_counts = flat_offsets[:, 1:] - flat_offsets[:, :-1]
    destinations = torch.arange(
        batch * kv_heads * num_blocks, device=block_indices.device, dtype=torch.int64
    ).repeat_interleave(owner_counts.reshape(-1).to(torch.int64))
    actual_keys = destinations * length + reverse_map.query_ids.to(torch.int64)
    if not torch.equal(actual_keys, expected_keys):
        raise AssertionError("reverse map does not contain every valid edge exactly once")


@triton.jit(do_not_specialize=["T"])
def parallel_nsa_bwd_kernel_dkv_a1(
    q,
    k,
    v,
    lse,
    delta,
    do,
    dk,
    dv,
    reverse_offsets,
    query_ids,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    M: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_s, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H
    bos = i_b * T

    p_k = tl.make_block_ptr(k + (bos * H + i_h) * K, (T, K), (H * K, 1), (i_s * BS, 0), (BS, BK), (1, 0))
    p_v = tl.make_block_ptr(v + (bos * H + i_h) * V, (T, V), (H * V, 1), (i_s * BS, i_v * BV), (BS, BV), (1, 0))
    p_dk = tl.make_block_ptr(dk + (i_v * B * T * H + bos * H + i_h) * K, (T, K), (H * K, 1), (i_s * BS, 0), (BS, BK), (1, 0))
    p_dv = tl.make_block_ptr(dv + (bos * H + i_h) * V, (T, V), (H * V, 1), (i_s * BS, i_v * BV), (BS, BV), (1, 0))

    b_k = tl.load(p_k, boundary_check=(0, 1))
    b_v = tl.load(p_v, boundary_check=(0, 1))
    b_dk = tl.zeros([BS, BK], dtype=tl.float32)
    b_dv = tl.zeros([BS, BV], dtype=tl.float32)

    owner = i_bh * (M + 1) + i_s
    edge_start = tl.load(reverse_offsets + owner)
    edge_end = tl.load(reverse_offsets + owner + 1)
    for edge in range(edge_start, edge_end):
        i = tl.load(query_ids + edge).to(tl.int32)
        p_q = tl.make_block_ptr(q + (bos + i) * HQ * K, (HQ, K), (K, 1), (i_h * G, 0), (G, BK), (1, 0))
        b_q = tl.load(p_q, boundary_check=(0, 1))
        b_q = (b_q * scale).to(b_q.dtype)

        p_do = tl.make_block_ptr(do + (bos + i) * HQ * V, (HQ, V), (V, 1), (i_h * G, i_v * BV), (G, BV), (1, 0))
        p_lse = lse + (bos + i) * HQ + i_h * G + tl.arange(0, G)
        p_delta = delta + (bos + i) * HQ + i_h * G + tl.arange(0, G)
        b_do = tl.load(p_do, boundary_check=(0, 1))
        b_lse = tl.load(p_lse)
        b_delta = tl.load(p_delta)

        b_s = tl.dot(b_k, tl.trans(b_q))
        b_p = tl.exp(b_s - b_lse[None, :])
        b_p = tl.where((i >= (i_s * BS + tl.arange(0, BS)))[:, None], b_p, 0)
        b_dv += tl.dot(b_p.to(b_do.dtype), b_do)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp - b_delta[None, :])
        b_dk += tl.dot(b_ds.to(b_q.dtype), b_q)

    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))


def _launch_dq(q, k, v, lse, delta, do, block_indices, block_counts, block_size, scale):
    batch, length, kv_heads, qk_dim = k.shape
    query_heads, value_dim = q.shape[2], v.shape[-1]
    group_size = query_heads // kv_heads
    bk = triton.next_power_of_2(qk_dim)
    bv = min(128, triton.next_power_of_2(value_dim))
    nv = triton.cdiv(value_dim, bv)
    dq = torch.empty(nv, *q.shape, dtype=q.dtype if nv == 1 else torch.float, device=q.device)
    parallel_nsa_bwd_kernel_dq[(length, nv, batch * kv_heads)](
        q=q, k=k, v=v, lse=lse, delta=delta, do=do, dq=dq,
        block_indices=block_indices, block_counts=block_counts,
        offsets=None, token_indices=None, scale=scale, T=length, B=batch,
        H=kv_heads, HQ=query_heads, G=group_size, K=qk_dim, V=value_dim,
        S=block_indices.shape[-1], BS=block_size, BK=bk, BV=bv,
    )
    return dq.sum(0)


def launch_a1_dkv(q, k, v, lse, delta, do, reverse_map: ReverseQueryMap, block_size, scale):
    batch, length, kv_heads, qk_dim = k.shape
    query_heads, value_dim = q.shape[2], v.shape[-1]
    bk = triton.next_power_of_2(qk_dim)
    bv = min(128, triton.next_power_of_2(value_dim))
    nv = triton.cdiv(value_dim, bv)
    dk = torch.empty(nv, *k.shape, dtype=k.dtype if nv == 1 else torch.float, device=q.device)
    dv = torch.empty_like(v)
    parallel_nsa_bwd_kernel_dkv_a1[(nv, reverse_map.num_blocks, batch * kv_heads)](
        q=q, k=k, v=v, lse=lse, delta=delta, do=do, dk=dk, dv=dv,
        reverse_offsets=reverse_map.offsets, query_ids=reverse_map.query_ids,
        scale=scale, T=length, B=batch, H=kv_heads, HQ=query_heads,
        G=query_heads // kv_heads, K=qk_dim, V=value_dim, M=reverse_map.num_blocks,
        BS=block_size, BK=bk, BV=bv, num_warps=4, num_stages=3,
    )
    return dk.sum(0), dv


def parallel_nsa_bwd_a1(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: torch.Tensor,
    block_size: int = 64,
    scale: float | None = None,
    *,
    development_flag: str,
    reverse_map: ReverseQueryMap | None = None,
    validate_map: bool = False,
    trusted_validated_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ReverseQueryMap]:
    """Run the experimental path only when explicitly requested."""
    if development_flag != A1_DEVELOPMENT_FLAG:
        raise ValueError(f"A1 requires development_flag={A1_DEVELOPMENT_FLAG!r}")
    _require_input_contract(q, k, v, block_indices, block_counts, block_size)
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if reverse_map is None:
        reverse_map = build_reverse_query_map(
            block_indices, block_counts, block_size, validate=validate_map,
            trusted_validated_indices=trusted_validated_indices,
        )
    elif validate_map and not reverse_map.validated:
        validate_reverse_query_map(reverse_map, block_indices, block_counts, block_size)
        reverse_map = replace(reverse_map, validated=True)

    delta = parallel_nsa_bwd_preprocess(o, do)
    dq = _launch_dq(q, k, v, lse, delta, do, block_indices, block_counts, block_size, scale)
    dk, dv = launch_a1_dkv(q, k, v, lse, delta, do, reverse_map, block_size, scale)
    return dq, dk, dv, reverse_map

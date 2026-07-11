"""Small-GQA dK/dV prototype with a safely padded 16-lane reduction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from native_sparse_attention.ops.parallel import (
    parallel_nsa_bwd_kernel_dq,
    parallel_nsa_bwd_preprocess,
)
from phase3.a1.implementation import ReverseQueryMap, build_reverse_query_map


TRACK_B_DEVELOPMENT_FLAG = "track_b_padded_gqa"
PADDED_GQA = 16


@triton.jit(do_not_specialize=["T"])
def parallel_nsa_bwd_kernel_dkv_padded_gqa(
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
    GP: tl.constexpr,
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
    o_g = tl.arange(0, GP)
    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    valid_g = o_g < G

    owner = i_bh * (M + 1) + i_s
    edge_start = tl.load(reverse_offsets + owner)
    edge_end = tl.load(reverse_offsets + owner + 1)
    for edge in range(edge_start, edge_end):
        i = tl.load(query_ids + edge).to(tl.int32)
        q_heads = i_h * G + o_g
        p_q = q + (bos + i) * HQ * K + q_heads[:, None] * K + o_k[None, :]
        b_q = tl.load(p_q, mask=valid_g[:, None] & (o_k[None, :] < K), other=0.0)
        b_q = (b_q * scale).to(b_q.dtype)

        p_do = do + (bos + i) * HQ * V + q_heads[:, None] * V + i_v * BV + o_v[None, :]
        b_do = tl.load(p_do, mask=valid_g[:, None] & (i_v * BV + o_v[None, :] < V), other=0.0)
        p_lse = lse + (bos + i) * HQ + q_heads
        p_delta = delta + (bos + i) * HQ + q_heads
        b_lse = tl.load(p_lse, mask=valid_g, other=float("inf"))
        b_delta = tl.load(p_delta, mask=valid_g, other=0.0)

        b_s = tl.dot(b_k, tl.trans(b_q))
        b_p = tl.exp(b_s - b_lse[None, :])
        b_p = tl.where(valid_g[None, :], b_p, 0.0)
        b_p = tl.where((i >= (i_s * BS + tl.arange(0, BS)))[:, None], b_p, 0.0)
        b_dv += tl.dot(b_p.to(b_do.dtype), b_do)
        b_dp = tl.dot(b_v, tl.trans(b_do))
        b_ds = b_p * (b_dp - b_delta[None, :])
        b_dk += tl.dot(b_ds.to(b_q.dtype), b_q)

    tl.store(p_dk, b_dk.to(p_dk.dtype.element_ty), boundary_check=(0, 1))
    tl.store(p_dv, b_dv.to(p_dv.dtype.element_ty), boundary_check=(0, 1))


def _validate_contract(q, k, v, do, block_indices, block_counts, block_size):
    if any(tensor.dtype != torch.bfloat16 for tensor in (q, k, v, do)):
        raise ValueError("Track B requires BF16 q, k, v, and dO")
    batch, length, kv_heads, qk_dim = k.shape
    if q.shape[:2] != (batch, length) or q.shape[-1] != qk_dim:
        raise ValueError("incompatible q/k shapes")
    if v.shape[:3] != (batch, length, kv_heads) or do.shape != (*q.shape[:3], v.shape[-1]):
        raise ValueError("incompatible v/dO shapes")
    if q.shape[2] % kv_heads:
        raise ValueError("Hq must be divisible by Hkv")
    gqa = q.shape[2] // kv_heads
    if gqa not in (1, 2, 4, 8):
        raise ValueError("Track B is restricted to GQA ratios 1, 2, 4, and 8")
    if block_indices.shape[:3] != (batch, length, kv_heads):
        raise ValueError("block index shape mismatch")
    if block_counts.shape != (batch, length, kv_heads):
        raise ValueError("block count shape mismatch")
    if block_size not in (32, 64):
        raise ValueError("initial Track B supports block sizes 32 and 64")


def _launch_dq(q, k, v, lse, delta, do, block_indices, block_counts, block_size, scale):
    batch, length, kv_heads, qk_dim = k.shape
    query_heads, value_dim = q.shape[2], v.shape[-1]
    bk = triton.next_power_of_2(qk_dim)
    bv = min(128, triton.next_power_of_2(value_dim))
    nv = triton.cdiv(value_dim, bv)
    dq = torch.empty(nv, *q.shape, dtype=q.dtype if nv == 1 else torch.float, device=q.device)
    parallel_nsa_bwd_kernel_dq[(length, nv, batch * kv_heads)](
        q=q, k=k, v=v, lse=lse, delta=delta, do=do, dq=dq,
        block_indices=block_indices, block_counts=block_counts,
        offsets=None, token_indices=None, scale=scale, T=length, B=batch,
        H=kv_heads, HQ=query_heads, G=query_heads // kv_heads, K=qk_dim,
        V=value_dim, S=block_indices.shape[-1], BS=block_size, BK=bk, BV=bv,
    )
    return dq.sum(0)


def launch_track_b_dkv(q, k, v, lse, delta, do, reverse_map: ReverseQueryMap, block_size, scale):
    batch, length, kv_heads, qk_dim = k.shape
    query_heads, value_dim = q.shape[2], v.shape[-1]
    group_size = query_heads // kv_heads
    bk = triton.next_power_of_2(qk_dim)
    bv = min(128, triton.next_power_of_2(value_dim))
    nv = triton.cdiv(value_dim, bv)
    dk = torch.empty(nv, *k.shape, dtype=k.dtype if nv == 1 else torch.float, device=q.device)
    dv = torch.empty_like(v)
    parallel_nsa_bwd_kernel_dkv_padded_gqa[(nv, reverse_map.num_blocks, batch * kv_heads)](
        q=q, k=k, v=v, lse=lse, delta=delta, do=do, dk=dk, dv=dv,
        reverse_offsets=reverse_map.offsets, query_ids=reverse_map.query_ids,
        scale=scale, T=length, B=batch, H=kv_heads, HQ=query_heads, G=group_size,
        K=qk_dim, V=value_dim, M=reverse_map.num_blocks, BS=block_size, BK=bk,
        BV=bv, GP=PADDED_GQA, num_warps=4, num_stages=3,
    )
    return dk.sum(0), dv


def parallel_nsa_bwd_track_b(
    q,
    k,
    v,
    o,
    lse,
    do,
    block_indices,
    block_counts,
    block_size=64,
    scale=None,
    *,
    development_flag: str,
    reverse_map: ReverseQueryMap | None = None,
    validate_map: bool = False,
    trusted_validated_indices: bool = False,
):
    if development_flag != TRACK_B_DEVELOPMENT_FLAG:
        raise ValueError(f"Track B requires development_flag={TRACK_B_DEVELOPMENT_FLAG!r}")
    _validate_contract(q, k, v, do, block_indices, block_counts, block_size)
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if reverse_map is None:
        reverse_map = build_reverse_query_map(
            block_indices, block_counts, block_size,
            validate=validate_map, trusted_validated_indices=trusted_validated_indices,
        )
    delta = parallel_nsa_bwd_preprocess(o, do)
    dq = _launch_dq(q, k, v, lse, delta, do, block_indices, block_counts, block_size, scale)
    dk, dv = launch_track_b_dkv(q, k, v, lse, delta, do, reverse_map, block_size, scale)
    return dq, dk, dv, reverse_map

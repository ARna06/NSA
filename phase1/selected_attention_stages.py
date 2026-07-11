"""Direct launch helpers for timing and validating unchanged FLA backward stages."""

from __future__ import annotations

import torch
import triton

from native_sparse_attention.ops.parallel import parallel_nsa_bwd_kernel_dkv, parallel_nsa_bwd_kernel_dq


def launch_dq(q, k, v, lse, delta, upstream, indices, counts, block_size, scale):
    batch, length, kv_heads, qk_dim = k.shape
    query_heads = q.shape[2]
    value_dim = v.shape[-1]
    group_size = query_heads // kv_heads
    bk = triton.next_power_of_2(qk_dim)
    bv = min(128, triton.next_power_of_2(value_dim))
    nv = triton.cdiv(value_dim, bv)
    dq = torch.empty(nv, *q.shape, dtype=q.dtype if nv == 1 else torch.float, device=q.device)
    parallel_nsa_bwd_kernel_dq[(length, nv, batch * kv_heads)](
        q=q, k=k, v=v, lse=lse, delta=delta, do=upstream, dq=dq,
        block_indices=indices, block_counts=counts, offsets=None, token_indices=None,
        scale=scale, T=length, B=batch, H=kv_heads, HQ=query_heads, G=group_size,
        K=qk_dim, V=value_dim, S=indices.shape[-1], BS=block_size, BK=bk, BV=bv,
    )
    return dq.sum(0)


def launch_dkv(q, k, v, lse, delta, upstream, block_mask, block_size, scale):
    batch, length, kv_heads, qk_dim = k.shape
    query_heads = q.shape[2]
    value_dim = v.shape[-1]
    group_size = query_heads // kv_heads
    bk = triton.next_power_of_2(qk_dim)
    bv = min(128, triton.next_power_of_2(value_dim))
    nv = triton.cdiv(value_dim, bv)
    num_blocks = triton.cdiv(length, block_size)
    dk = torch.empty(nv, *k.shape, dtype=k.dtype if nv == 1 else torch.float, device=q.device)
    dv = torch.empty_like(v)
    parallel_nsa_bwd_kernel_dkv[(nv, num_blocks, batch * kv_heads)](
        q=q, k=k, v=v, lse=lse, delta=delta, do=upstream, dk=dk, dv=dv,
        block_mask=block_mask, offsets=None, chunk_indices=None, scale=scale,
        T=length, B=batch, H=kv_heads, HQ=query_heads, G=group_size, K=qk_dim,
        V=value_dim, M=block_mask.shape[-1], BS=block_size, BK=bk, BV=bv,
    )
    return dk.sum(0), dv

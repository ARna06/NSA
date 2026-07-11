"""Exact fixed-index selected-attention adapter for PyTorch FlexAttention."""

from __future__ import annotations

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention


torch._dynamo.config.recompile_limit = 128
COMPILED_FLEX = torch.compile(flex_attention, dynamic=False)


def build_block_mask(indices: torch.Tensor, counts: torch.Tensor, block_size: int) -> BlockMask:
    """Build 128x128 sparse tiles plus an exact per-element NSA mask."""
    batch, length, kv_heads, topk = indices.shape
    sparse_block = 128
    q_blocks = (length + sparse_block - 1) // sparse_block
    kv_blocks = q_blocks
    padded_length = q_blocks * sparse_block
    padded_indices = torch.full(
        (batch, padded_length, kv_heads, topk), -1, device=indices.device, dtype=indices.dtype
    )
    padded_counts = torch.zeros((batch, padded_length, kv_heads), device=counts.device, dtype=counts.dtype)
    padded_indices[:, :length] = indices
    padded_counts[:, :length] = counts
    slots = torch.arange(topk, device=indices.device)
    active = slots < padded_counts[..., None]
    flex_ids = torch.where(active, padded_indices // (sparse_block // block_size), kv_blocks)
    flex_ids = flex_ids.permute(0, 2, 1, 3).reshape(batch, kv_heads, q_blocks, sparse_block * topk)
    active = active.permute(0, 2, 1, 3).reshape_as(flex_ids)
    dense = torch.zeros((batch, kv_heads, q_blocks, kv_blocks + 1), device=indices.device, dtype=torch.int32)
    dense.scatter_add_(-1, flex_ids.clamp(0, kv_blocks), active.to(torch.int32))
    dense = dense[..., :kv_blocks] > 0
    kv_num_blocks = dense.sum(-1, dtype=torch.int32)
    kv_indices = torch.argsort(dense.to(torch.int32), dim=-1, descending=True, stable=True).to(torch.int32)
    def mask_mod(b, h, q_idx, kv_idx):
        row = indices[b, q_idx, h]
        count = counts[b, q_idx, h]
        selected = (row[0] == kv_idx // block_size) & (count > 0)
        for slot in range(1, topk):
            selected = selected | ((row[slot] == kv_idx // block_size) & (count > slot))
        return selected & (kv_idx <= q_idx)

    return BlockMask.from_kv_blocks(
        kv_num_blocks, kv_indices, BLOCK_SIZE=sparse_block, mask_mod=mask_mod,
        seq_lengths=(length, length), compute_q_blocks=True,
    )


def run_flex(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: BlockMask, scale: float) -> torch.Tensor:
    return COMPILED_FLEX(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        block_mask=mask, scale=scale, enable_gqa=q.shape[2] != k.shape[2],
    ).transpose(1, 2)

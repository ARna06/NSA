"""Independent fixed-index selected-attention reference.

Selected block indices are treated as non-differentiable data. The active prefix
of each row, determined by ``block_counts``, is an ordered multiset. Repeating a
block repeats all of its causally valid tokens in the softmax domain. PyTorch
gather/indexing therefore accumulates dK and dV from every repeated occurrence.
"""

from __future__ import annotations

from typing import Union

import torch


def selected_attention_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    block_counts: Union[torch.Tensor, int],
    block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute causal GQA selected attention using fixed selected blocks.

    Inputs use layouts q=[B,T,Hq,Dqk], k=[B,T,Hkv,Dqk], and
    v=[B,T,Hkv,Dv]. Floating-point operations use the input dtype, so callers
    pass FP32/FP64 tensors when those accumulation modes are required.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, and v must be rank-4 tensors")
    if block_indices.dtype != torch.long or block_indices.requires_grad:
        raise ValueError("block_indices must be a non-differentiable LongTensor")

    batch, length, query_heads, qk_dim = q.shape
    if k.shape[:2] != (batch, length) or v.shape[:2] != (batch, length):
        raise ValueError("q, k, and v batch/sequence dimensions must match")
    kv_heads = k.shape[2]
    if query_heads % kv_heads:
        raise ValueError("Hq must be divisible by Hkv")
    if k.shape[-1] != qk_dim or v.shape[2] != kv_heads:
        raise ValueError("incompatible q/k/v head dimensions")
    if block_indices.shape[:3] != (batch, length, kv_heads):
        raise ValueError("block_indices must have shape [B,T,Hkv,topk]")

    group_size = query_heads // kv_heads
    value_dim = v.shape[-1]
    scale = qk_dim**-0.5 if scale is None else scale
    outputs: list[torch.Tensor] = []
    token_offsets = torch.arange(block_size, device=q.device)

    for batch_idx in range(batch):
        rows: list[torch.Tensor] = []
        for query_idx in range(length):
            head_outputs: list[torch.Tensor] = []
            for kv_head in range(kv_heads):
                count = (
                    int(block_counts)
                    if isinstance(block_counts, int)
                    else int(block_counts[batch_idx, query_idx, kv_head].item())
                )
                count = max(0, min(count, block_indices.shape[-1]))
                blocks = block_indices[batch_idx, query_idx, kv_head, :count]
                positions = (blocks[:, None] * block_size + token_offsets[None, :]).reshape(-1)
                nonnegative_blocks = (blocks[:, None] >= 0).expand(-1, block_size).reshape(-1)
                valid = (
                    nonnegative_blocks
                    & (positions >= 0)
                    & (positions <= query_idx)
                    & (positions < length)
                )
                if not bool(valid.any()):
                    raise ValueError(
                        f"selection has no causal token at b={batch_idx}, t={query_idx}, h={kv_head}"
                    )

                safe_positions = positions.clamp(0, length - 1)
                selected_k = k[batch_idx, safe_positions, kv_head]
                selected_v = v[batch_idx, safe_positions, kv_head]
                q_group = q[
                    batch_idx,
                    query_idx,
                    kv_head * group_size : (kv_head + 1) * group_size,
                ]
                scores = torch.einsum("gd,nd->gn", q_group * scale, selected_k)
                scores = scores.masked_fill(~valid[None, :], float("-inf"))
                probabilities = torch.softmax(scores, dim=-1)
                head_outputs.append(torch.einsum("gn,nv->gv", probabilities, selected_v))
            rows.append(torch.cat(head_outputs, dim=0).reshape(query_heads, value_dim))
        outputs.append(torch.stack(rows, dim=0))
    return torch.stack(outputs, dim=0)


def relative_rmse(reference: torch.Tensor, actual: torch.Tensor) -> float:
    reference_f = reference.detach().float()
    actual_f = actual.detach().float()
    error = (reference_f - actual_f).square().mean().sqrt()
    denominator = reference_f.square().mean().sqrt().clamp_min(1e-12)
    return float((error / denominator).item())


def max_abs_error(reference: torch.Tensor, actual: torch.Tensor) -> float:
    return float((reference.detach().float() - actual.detach().float()).abs().max().item())

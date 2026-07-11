"""Deterministic case matrix and selected-block pattern generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class CorrectnessCase:
    name: str
    length: int
    kv_heads: int
    gqa_ratio: int
    qk_dim: int
    value_dim: int
    block_size: int
    topk: int
    pattern: str
    variable_counts: bool = False
    unsorted: bool = False
    duplicates: bool = False

    @property
    def query_heads(self) -> int:
        return self.kv_heads * self.gqa_ratio

    def to_dict(self) -> dict:
        return asdict(self) | {"query_heads": self.query_heads}


CORRECTNESS_CASES = [
    CorrectnessCase("gqa1_d64_b32_k4_uniform", 67, 2, 1, 64, 64, 32, 4, "uniform"),
    CorrectnessCase("gqa2_d128_b64_k8_local", 131, 2, 2, 128, 96, 64, 8, "local", unsorted=True),
    CorrectnessCase("gqa4_d192_b32_k16_sink", 99, 2, 4, 192, 128, 32, 16, "sink"),
    CorrectnessCase("gqa8_d64_b64_k4_variable", 135, 2, 8, 64, 128, 64, 4, "uniform", variable_counts=True),
    CorrectnessCase("gqa16_d128_b32_k8_unsorted", 101, 2, 16, 128, 64, 32, 8, "local", True, True),
    CorrectnessCase("gqa16_d192_b64_k16_target_shape", 193, 4, 16, 192, 128, 64, 16, "sink", True, True),
    CorrectnessCase("duplicate_multiset_b32", 73, 1, 16, 64, 64, 32, 8, "uniform", True, True, True),
    CorrectnessCase("duplicate_multiset_b64", 139, 2, 16, 128, 128, 64, 16, "sink", False, True, True),
]


def _ordered_candidates(current_block: int, total_blocks: int, pattern: str, seed: int) -> list[int]:
    valid = list(range(current_block + 1))
    if pattern == "local":
        valid = list(reversed(valid))
    elif pattern == "sink":
        valid = [0] + [x for x in reversed(valid) if x != 0]
    elif pattern == "uniform":
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(valid), generator=generator).tolist()
        valid = [valid[i] for i in order]
    else:
        raise ValueError(f"unknown selection pattern: {pattern}")
    future = list(range(current_block + 1, total_blocks))
    return valid + future


def make_block_selection(
    *,
    batch: int,
    length: int,
    kv_heads: int,
    block_size: int,
    topk: int,
    pattern: str,
    variable_counts: bool = False,
    unsorted: bool = False,
    duplicates: bool = False,
    device: torch.device | str = "cuda",
    seed: int = 17,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create deterministic fixed indices with at least one causal token per row."""
    total_blocks = (length + block_size - 1) // block_size
    indices = torch.full((batch, length, kv_heads, topk), -1, dtype=torch.long)
    counts = torch.empty((batch, length, kv_heads), dtype=torch.long)

    for batch_idx in range(batch):
        for query_idx in range(length):
            current_block = query_idx // block_size
            for kv_head in range(kv_heads):
                if variable_counts:
                    count = 1 + ((query_idx * 3 + kv_head * 5 + batch_idx) % topk)
                else:
                    count = topk
                candidates = _ordered_candidates(
                    current_block,
                    total_blocks,
                    pattern,
                    seed + batch_idx * 100003 + query_idx * 97 + kv_head,
                )
                row = (candidates + [-1] * topk)[:topk]
                if duplicates:
                    anchor = 0 if pattern == "sink" else current_block
                    row = [anchor, anchor] + [x for x in row if x != anchor]
                    row = (row + [-1] * topk)[:topk]
                    count = max(2, count)
                if unsorted and count > 2:
                    active = row[:count]
                    active = active[1::2] + active[::2]
                    if 0 not in active:
                        active[-1] = 0
                    row[:count] = active
                if not any(0 <= block <= current_block for block in row[:count]):
                    row[0] = 0
                indices[batch_idx, query_idx, kv_head] = torch.tensor(row)
                counts[batch_idx, query_idx, kv_head] = count

    return indices.to(device), counts.to(device)

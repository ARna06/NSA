"""Independent ordinary-PyTorch oracle for FLA mean pooling."""

from __future__ import annotations

import torch


def _accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def mean_pooling_reference(
    x: torch.Tensor,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pool contiguous nonoverlapping token chunks in BTHD layout.

    BF16 and FP32 inputs accumulate in FP32 and return the input dtype. FP64
    remains FP64 for high-precision derivative checks. A partial final chunk
    divides only by its valid-token count. With `cu_seqlens`, B must be one and
    chunks restart at every sequence boundary; padding/cross-sequence tokens are
    never included.
    """
    if x.ndim != 4:
        raise ValueError("x must use [B,T,H,D] layout")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    batch, length, heads, dimension = x.shape
    accumulator = x.to(_accumulation_dtype(x.dtype))
    chunks: list[torch.Tensor] = []
    if cu_seqlens is None:
        for batch_index in range(batch):
            pooled = [
                accumulator[batch_index, start:min(start + chunk_size, length)].mean(0)
                for start in range(0, length, chunk_size)
            ]
            chunks.append(torch.stack(pooled, 0))
        output = torch.stack(chunks, 0)
    else:
        if batch != 1:
            raise ValueError("cu_seqlens pooling requires batch size 1")
        boundaries = [int(value) for value in cu_seqlens.detach().cpu().tolist()]
        if not boundaries or boundaries[0] != 0 or boundaries[-1] != length:
            raise ValueError("cu_seqlens must span the flattened token dimension")
        if any(right <= left for left, right in zip(boundaries, boundaries[1:])):
            raise ValueError("cu_seqlens must be strictly increasing")
        pooled = []
        for begin, end in zip(boundaries, boundaries[1:]):
            pooled.extend(
                accumulator[0, start:min(start + chunk_size, end)].mean(0)
                for start in range(begin, end, chunk_size)
            )
        output = torch.stack(pooled, 0).unsqueeze(0)
    assert output.shape[2:] == (heads, dimension)
    return output.to(x.dtype)


def expected_input_gradient(
    upstream: torch.Tensor,
    input_shape: tuple[int, int, int, int],
    chunk_size: int,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Construct the exact mean-pooling input gradient for a supplied dO."""
    batch, length, heads, dimension = input_shape
    gradient = upstream.new_zeros(input_shape)
    if cu_seqlens is None:
        for batch_index in range(batch):
            output_index = 0
            for start in range(0, length, chunk_size):
                end = min(start + chunk_size, length)
                gradient[batch_index, start:end] = upstream[batch_index, output_index] / (end - start)
                output_index += 1
    else:
        boundaries = [int(value) for value in cu_seqlens.detach().cpu().tolist()]
        output_index = 0
        for begin, end in zip(boundaries, boundaries[1:]):
            for start in range(begin, end, chunk_size):
                chunk_end = min(start + chunk_size, end)
                gradient[0, start:chunk_end] = upstream[0, output_index] / (chunk_end - start)
                output_index += 1
    assert gradient.shape == (batch, length, heads, dimension)
    return gradient


__all__ = ["expected_input_gradient", "mean_pooling_reference"]

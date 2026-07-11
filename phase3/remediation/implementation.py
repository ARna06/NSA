"""Explicit selector for the original and lifetime-remediated A1 paths."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import torch
from native_sparse_attention.ops.parallel import parallel_nsa_bwd_preprocess

from phase3.a1.implementation import (
    A1_DEVELOPMENT_FLAG,
    ReverseQueryMap,
    _launch_dq,
    _require_input_contract,
    build_reverse_query_map,
    launch_a1_dkv,
    parallel_nsa_bwd_a1,
    validate_reverse_query_map,
)


A1Variant = Literal["original", "deferred_map"]
A1_REMEDIATION_FLAG = "a1_deferred_reverse_map"


def parallel_nsa_bwd_a1_selected(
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
    variant: A1Variant,
    development_flag: str,
    reverse_map: ReverseQueryMap | None = None,
    validate_map: bool = False,
    trusted_validated_indices: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, ReverseQueryMap]:
    """Run an explicitly selected A1 allocation-lifetime variant.

    `original` delegates to the untouched A1 implementation. `deferred_map`
    constructs the identical reverse map after dQ's extent-one reduction, so
    the map does not overlap the transient dQ reduction peak.
    """
    if variant == "original":
        return parallel_nsa_bwd_a1(
            q, k, v, o, lse, do, block_indices, block_counts, block_size, scale,
            development_flag=development_flag, reverse_map=reverse_map,
            validate_map=validate_map,
            trusted_validated_indices=trusted_validated_indices,
        )
    if variant != "deferred_map":
        raise ValueError(f"unknown A1 variant: {variant!r}")
    if development_flag != A1_REMEDIATION_FLAG:
        raise ValueError(
            f"deferred-map A1 requires development_flag={A1_REMEDIATION_FLAG!r}"
        )

    _require_input_contract(q, k, v, block_indices, block_counts, block_size)
    if scale is None:
        scale = q.shape[-1] ** -0.5

    delta = parallel_nsa_bwd_preprocess(o, do)
    dq = _launch_dq(
        q, k, v, lse, delta, do, block_indices, block_counts, block_size, scale
    )

    if reverse_map is None:
        reverse_map = build_reverse_query_map(
            block_indices, block_counts, block_size, validate=validate_map,
            trusted_validated_indices=trusted_validated_indices,
        )
    elif validate_map and not reverse_map.validated:
        validate_reverse_query_map(reverse_map, block_indices, block_counts, block_size)
        reverse_map = replace(reverse_map, validated=True)

    dk, dv = launch_a1_dkv(
        q, k, v, lse, delta, do, reverse_map, block_size, scale
    )
    return dq, dk, dv, reverse_map


__all__ = [
    "A1_DEVELOPMENT_FLAG",
    "A1_REMEDIATION_FLAG",
    "A1Variant",
    "parallel_nsa_bwd_a1_selected",
]

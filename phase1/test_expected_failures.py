"""Executable support-boundary tests for the unchanged baseline dK/dV kernel."""

import pytest
import torch
from triton.compiler.errors import CompilationError

from native_sparse_attention.ops.parallel import (
    parallel_nsa_block_mask,
    parallel_nsa_bwd_preprocess,
    parallel_nsa_fwd,
)

from phase1.selected_attention_cases import make_block_selection
from phase1.selected_attention_stages import launch_dkv


def run_dkv(group_size: int) -> None:
    length, block_size, topk = 65, 32, 4
    q = torch.randn((1, length, group_size, 64), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, length, 1, 64), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, length, 1, 64), device="cuda", dtype=torch.bfloat16)
    upstream = torch.randn((1, length, group_size, 64), device="cuda", dtype=torch.bfloat16)
    indices, counts = make_block_selection(
        batch=1, length=length, kv_heads=1, block_size=block_size,
        topk=topk, pattern="uniform", device="cuda", seed=123,
    )
    scale = 64**-0.5
    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, block_size, scale)
    delta = parallel_nsa_bwd_preprocess(output, upstream)
    block_mask = parallel_nsa_block_mask(indices, counts, None, block_size)
    launch_dkv(q, k, v, lse, delta, upstream, block_mask, block_size, scale)
    torch.cuda.synchronize()


@pytest.mark.parametrize("group_size", [1, 2, 4, 8])
@pytest.mark.xfail(
    strict=True,
    raises=CompilationError,
    reason="baseline dK/dV tl.dot reduction requires GQA group size >= 16",
)
def test_dkv_gqa_below_16_is_unsupported(group_size: int) -> None:
    run_dkv(group_size)


def test_dkv_gqa_16_compiles() -> None:
    run_dkv(16)

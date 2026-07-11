"""Gate 1 tests for the restricted A1 prototype."""

from __future__ import annotations

import pytest
import torch

from native_sparse_attention.ops.parallel import parallel_nsa_fwd

from phase1.selected_attention_cases import make_block_selection
from phase1.selected_attention_reference import relative_rmse, selected_attention_reference
from phase3.a1.implementation import (
    A1_DEVELOPMENT_FLAG,
    build_reverse_query_map,
    parallel_nsa_bwd_a1,
    validate_reverse_query_map,
)


def make_exact_inputs(length: int, seed: int, pattern: str, variable: bool, unsorted: bool):
    torch.manual_seed(100000 + seed)
    device = torch.device("cuda:0")
    q = torch.randn((1, length, 64, 192), device=device, dtype=torch.bfloat16)
    k = torch.randn((1, length, 4, 192), device=device, dtype=torch.bfloat16)
    v = torch.randn((1, length, 4, 128), device=device, dtype=torch.bfloat16)
    do = torch.randn((1, length, 64, 128), device=device, dtype=torch.bfloat16)
    indices, counts = make_block_selection(
        batch=1, length=length, kv_heads=4, block_size=64, topk=16,
        pattern=pattern, variable_counts=variable, unsorted=unsorted,
        duplicates=False, device=device, seed=seed,
    )
    return q, k, v, do, indices, counts


@pytest.mark.parametrize("pattern", ["uniform", "local", "sink"])
@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("unsorted", [False, True])
def test_reverse_map_invariants_and_determinism(pattern, variable, unsorted):
    _, _, _, _, indices, counts = make_exact_inputs(67, 17, pattern, variable, unsorted)
    first = build_reverse_query_map(indices, counts, validate=True)
    second = build_reverse_query_map(indices, counts, validate=True)
    validate_reverse_query_map(first, indices, counts)
    assert first.validated and second.validated
    assert torch.equal(first.offsets, second.offsets)
    assert torch.equal(first.query_ids, second.query_ids)
    assert first.edge_count == int(first.offsets[-1, -1, -1].item())


def test_reverse_map_rejects_duplicate_active_blocks():
    _, _, _, _, indices, counts = make_exact_inputs(67, 17, "sink", True, True)
    indices[0, -1, 0, 1] = indices[0, -1, 0, 0]
    counts[0, -1, 0] = max(2, int(counts[0, -1, 0].item()))
    with pytest.raises(ValueError, match="unique active block IDs"):
        build_reverse_query_map(indices, counts)


def test_explicit_flag_and_tiny_gradient_correctness():
    q, k, v, do, indices, counts = make_exact_inputs(67, 17, "sink", True, True)
    scale = 192**-0.5
    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)
    output_ref = selected_attention_reference(q_ref, k_ref, v_ref, indices, counts, 64, scale)
    output_ref.backward(do.float())

    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    reverse_map = build_reverse_query_map(indices, counts, validate=True)
    with pytest.raises(ValueError, match="development_flag"):
        parallel_nsa_bwd_a1(
            q, k, v, output, lse, do, indices, counts, 64, scale,
            development_flag="not-a1", reverse_map=reverse_map,
        )
    dq, dk, dv, returned_map = parallel_nsa_bwd_a1(
        q, k, v, output, lse, do, indices, counts, 64, scale,
        development_flag=A1_DEVELOPMENT_FLAG, reverse_map=reverse_map,
    )
    torch.cuda.synchronize()
    assert returned_map is reverse_map
    assert relative_rmse(output_ref, output) <= 0.015
    assert relative_rmse(q_ref.grad, dq) <= 0.02
    assert relative_rmse(k_ref.grad, dk) <= 0.02
    assert relative_rmse(v_ref.grad, dv) <= 0.02

"""Focused selector and tiny correctness gates for A1 remediation."""

from __future__ import annotations

import pytest
import torch
from native_sparse_attention.ops.parallel import parallel_nsa_fwd

from phase1.selected_attention_reference import relative_rmse, selected_attention_reference
from phase3.a1.test_a1 import make_exact_inputs
from phase3.remediation.implementation import (
    A1_DEVELOPMENT_FLAG,
    A1_REMEDIATION_FLAG,
    parallel_nsa_bwd_a1_selected,
)


def test_selector_rejects_unknown_variant_and_flag():
    q, k, v, do, indices, counts = make_exact_inputs(67, 17, "sink", True, True)
    scale = 192**-0.5
    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    with pytest.raises(ValueError, match="unknown A1 variant"):
        parallel_nsa_bwd_a1_selected(
            q, k, v, output, lse, do, indices, counts, 64, scale,
            variant="invalid", development_flag=A1_REMEDIATION_FLAG,
        )
    with pytest.raises(ValueError, match="requires development_flag"):
        parallel_nsa_bwd_a1_selected(
            q, k, v, output, lse, do, indices, counts, 64, scale,
            variant="deferred_map", development_flag=A1_DEVELOPMENT_FLAG,
        )


def test_tiny_original_and_deferred_match_independent_oracle():
    q, k, v, do, indices, counts = make_exact_inputs(67, 17, "sink", True, True)
    scale = 192**-0.5
    q_ref = q.float().detach().requires_grad_(True)
    k_ref = k.float().detach().requires_grad_(True)
    v_ref = v.float().detach().requires_grad_(True)
    output_ref = selected_attention_reference(
        q_ref, k_ref, v_ref, indices, counts, 64, scale
    )
    output_ref.backward(do.float())
    output, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)

    original = parallel_nsa_bwd_a1_selected(
        q, k, v, output, lse, do, indices, counts, 64, scale,
        variant="original", development_flag=A1_DEVELOPMENT_FLAG,
        validate_map=True,
    )
    deferred = parallel_nsa_bwd_a1_selected(
        q, k, v, output, lse, do, indices, counts, 64, scale,
        variant="deferred_map", development_flag=A1_REMEDIATION_FLAG,
        validate_map=True,
    )
    torch.cuda.synchronize()
    references = (q_ref.grad, k_ref.grad, v_ref.grad)
    for actuals in (original[:3], deferred[:3]):
        assert all(torch.isfinite(value).all() for value in actuals)
        assert all(relative_rmse(reference, actual) <= 0.02 for reference, actual in zip(references, actuals))
    assert all(torch.equal(a, b) for a, b in zip(original[:3], deferred[:3]))
    assert torch.equal(original[3].offsets, deferred[3].offsets)
    assert torch.equal(original[3].query_ids, deferred[3].query_ids)

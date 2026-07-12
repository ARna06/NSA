from __future__ import annotations

from dataclasses import replace

import pytest
import torch

import native_sparse_attention.ops.parallel as parallel_module
from native_sparse_attention.ops.parallel import ParallelNSAFunction, parallel_nsa, parallel_nsa_fwd

from phase1.selected_attention_reference import relative_rmse
from phase2.profiling_matrix import ProfileCase, make_selection
from phase4.dispatcher import (
    A1DispatchError,
    DispatchMode,
    DispatchSpec,
    clear_dispatch_validation_cache,
    dispatch_parallel_nsa_bwd,
    get_last_dispatch_decision,
    make_dispatch_decision,
    nsa_backward_dispatch,
    static_contract_reasons,
)


def base_spec(**changes) -> DispatchSpec:
    spec = DispatchSpec(
        batch=1, length=2048, query_heads=64, kv_heads=4, qk_dim=192,
        value_dim=128, topk=16, block_size=64, dtype=torch.bfloat16,
        output_dtype=torch.bfloat16, lse_dtype=torch.float32,
        indices_dtype=torch.int64, counts_kind="tensor", counts_dtype=torch.int64,
        device_type="cuda", capability=(9, 0), device_name="NVIDIA H100 NVL",
        tensors_contiguous=True, indices_contiguous=True, counts_contiguous=True,
        offsets_present=False, token_indices_present=False, scale=192**-0.5,
        floating_dtypes_supported=True,
    )
    return replace(spec, **changes)


@pytest.mark.parametrize("length", [2048, 4096, 8192, 16384, 32768, 65536])
def test_phase4a_lengths_are_statically_eligible(length):
    assert static_contract_reasons(base_spec(length=length)) == ()


@pytest.mark.parametrize("length", [2047, 2049, 65535, 65537])
def test_unmeasured_boundary_lengths_fall_back(length):
    assert "sequence length" in " ".join(static_contract_reasons(base_spec(length=length)))


@pytest.mark.parametrize(
    "change",
    [
        {"batch": 2}, {"query_heads": 32}, {"kv_heads": 8},
        {"qk_dim": 128}, {"value_dim": 96}, {"block_size": 32},
        {"topk": 8}, {"dtype": torch.float32, "floating_dtypes_supported": False},
        {"capability": (8, 0)}, {"device_name": "NVIDIA H200"},
        {"counts_kind": "scalar", "counts_dtype": None, "counts_contiguous": False},
        {"tensors_contiguous": False}, {"offsets_present": True},
    ],
)
def test_neighboring_or_unsupported_specs_fall_back(change):
    assert static_contract_reasons(base_spec(**change))


@pytest.fixture(scope="module")
def eligible_values():
    torch.manual_seed(17)
    case = ProfileCase(
        "dispatch", 2048, "uniform", "fixed", "unsorted",
        query_heads=64, kv_heads=4, qk_dim=192, value_dim=128,
        block_size=64, topk=16, seed=17,
    )
    q = torch.randn((1, 2048, 64, 192), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, 2048, 4, 192), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((1, 2048, 4, 128), device="cuda", dtype=torch.bfloat16)
    do = torch.randn((1, 2048, 64, 128), device="cuda", dtype=torch.bfloat16)
    indices, counts = make_selection(case, "cuda")
    scale = 192**-0.5
    o, lse = parallel_nsa_fwd(q, k, v, indices, counts, 64, scale)
    return q, k, v, o, lse, do, indices, counts, scale


def decision(values, indices=None, counts=None, mode=DispatchMode.AUTO, scale=None):
    q, k, v, o, lse, do, original_indices, original_counts, original_scale = values
    return make_dispatch_decision(
        q, k, v, o, lse, do,
        original_indices if indices is None else indices,
        original_counts if counts is None else counts,
        64, original_scale if scale is None else scale, None, None, mode,
    )


def test_eligible_shape_selects_a1_and_validation_is_cached(eligible_values):
    clear_dispatch_validation_cache()
    first = decision(eligible_values)
    second = decision(eligible_values)
    assert first.path == second.path == "a1"
    assert not first.validation_cached
    assert second.validation_cached


def test_tensor_variable_counts_and_sorted_indices_select_a1(eligible_values):
    case = ProfileCase(
        "variable", 2048, "sink", "variable", "sorted",
        query_heads=64, kv_heads=4, qk_dim=192, value_dim=128,
        block_size=64, topk=16, seed=97,
    )
    indices, counts = make_selection(case, "cuda")
    result = decision(eligible_values, indices=indices, counts=counts)
    assert result.path == "a1"


def test_duplicate_active_blocks_never_auto_dispatch_a1(eligible_values):
    indices = eligible_values[6].clone()
    indices[:, 64, :, 1] = indices[:, 64, :, 0]
    result = decision(eligible_values, indices=indices)
    assert result.path == "baseline"
    assert result.reasons == ("duplicate active block IDs",)
    with pytest.raises(A1DispatchError, match="unique active block IDs"):
        decision(eligible_values, indices=indices, mode=DispatchMode.A1)


def test_malformed_counts_and_ids_fail_clearly(eligible_values):
    counts = eligible_values[7].clone()
    counts[:, 0, 0] = 17
    with pytest.raises(ValueError, match="block_counts entries"):
        decision(eligible_values, counts=counts)
    indices = eligible_values[6].clone()
    indices[:, 0, 0, 0] = 1
    with pytest.raises(ValueError, match="in-range and causal"):
        decision(eligible_values, indices=indices)


def test_force_modes_and_unsupported_fallback(eligible_values):
    assert decision(eligible_values, mode=DispatchMode.BASELINE).path == "baseline"
    assert decision(eligible_values, mode=DispatchMode.A1).path == "a1"
    wrong_scale = decision(eligible_values, scale=0.5)
    assert wrong_scale.path == "baseline"
    with pytest.raises(A1DispatchError, match="scale differs"):
        decision(eligible_values, scale=0.5, mode=DispatchMode.A1)


def test_baseline_and_a1_autograd_gradients_are_equivalent(eligible_values):
    _, _, _, _, _, do, indices, counts, scale = eligible_values
    gradients = {}
    for mode in (DispatchMode.BASELINE, DispatchMode.A1):
        q = eligible_values[0].detach().clone().requires_grad_(True)
        k = eligible_values[1].detach().clone().requires_grad_(True)
        v = eligible_values[2].detach().clone().requires_grad_(True)
        with nsa_backward_dispatch(mode):
            output = ParallelNSAFunction.apply(q, k, v, indices, counts, 64, scale, None)
            gradients[mode] = torch.autograd.grad(output, (q, k, v), do)
        assert get_last_dispatch_decision().path == mode.value
    for baseline, a1 in zip(gradients[DispatchMode.BASELINE], gradients[DispatchMode.A1]):
        assert relative_rmse(baseline, a1) <= 0.02


def test_existing_parallel_nsa_api_uses_auto_dispatch(eligible_values, monkeypatch):
    q = eligible_values[0].detach().clone().requires_grad_(True)
    k = eligible_values[1].detach().clone().requires_grad_(True)
    v = eligible_values[2].detach().clone().requires_grad_(True)
    do, indices, counts, scale = eligible_values[5:9]
    gate = torch.ones(q.shape[:3], device=q.device, dtype=q.dtype)
    # g_cmp=None makes pooled K/V dead values; bypass the unrelated Triton 3.6
    # mean-pooling compilation fault while exercising the public selected path.
    monkeypatch.setattr(parallel_module, "mean_pooling", lambda tensor, *args: tensor)
    with nsa_backward_dispatch(DispatchMode.AUTO):
        output = parallel_nsa(
            q, k, v, None, gate, None, block_indices=indices,
            block_counts=counts, block_size=64, scale=scale,
        )
        gradients = torch.autograd.grad(output, (q, k, v), do)
    assert output.shape == do.shape
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert get_last_dispatch_decision().path == "a1"


def test_unmeasured_length_autograd_falls_back_to_baseline():
    length = 129
    torch.manual_seed(41)
    q = torch.randn((1, length, 64, 192), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((1, length, 4, 192), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((1, length, 4, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    case = ProfileCase("fallback", length, "local", "variable", "sorted", seed=41)
    indices, counts = make_selection(case, "cuda")
    scale = 192**-0.5
    output = ParallelNSAFunction.apply(q, k, v, indices, counts, 64, scale, None)
    gradients = torch.autograd.grad(output, (q, k, v), torch.randn_like(output))
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    decision = get_last_dispatch_decision()
    assert decision.path == "baseline"
    assert any("sequence length" in reason for reason in decision.reasons)


def _baseline_stub(q, k, v, *args):
    return torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)


def _a1_stub(q, k, v, *args):
    return torch.ones_like(q), torch.ones_like(k), torch.ones_like(v)


def test_compiled_call_does_not_reuse_stale_content_decision(eligible_values):
    q, k, v, o, lse, do, original_indices, counts, scale = eligible_values
    indices = original_indices.clone()
    clear_dispatch_validation_cache()

    def invoke(dynamic_indices):
        return dispatch_parallel_nsa_bwd(
            q, k, v, o, lse, do, dynamic_indices, counts, 64, scale, None, None,
            baseline_fn=_baseline_stub, a1_fn=_a1_stub,
        )[0]

    compiled = torch.compile(invoke, backend="eager")
    with nsa_backward_dispatch(DispatchMode.AUTO):
        assert bool((compiled(indices) == 1).all())
        indices[:, 64, :, 1] = indices[:, 64, :, 0]
        assert bool((compiled(indices) == 0).all())
        assert get_last_dispatch_decision().path == "baseline"

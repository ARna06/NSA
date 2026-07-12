from __future__ import annotations

import torch

from compatibility.mean_pooling_reference import expected_input_gradient, mean_pooling_reference


def test_fp64_gradcheck_full_and_partial_chunks():
    torch.manual_seed(17)
    x = torch.randn((2, 5, 2, 3), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda value: mean_pooling_reference(value, 3),
        (x,), eps=1e-6, atol=1e-7, rtol=1e-5, fast_mode=True,
    )


def test_fp64_gradcheck_variable_lengths_restart_chunks():
    torch.manual_seed(41)
    x = torch.randn((1, 7, 2, 3), dtype=torch.float64, requires_grad=True)
    offsets = torch.tensor([0, 2, 7], dtype=torch.int64)
    assert torch.autograd.gradcheck(
        lambda value: mean_pooling_reference(value, 3, offsets),
        (x,), eps=1e-6, atol=1e-7, rtol=1e-5, fast_mode=True,
    )


def test_explicit_backward_gradient_and_partial_denominator():
    x = torch.arange(20, dtype=torch.float64).reshape(1, 5, 2, 2).requires_grad_(True)
    output = mean_pooling_reference(x, 3)
    upstream = torch.arange(output.numel(), dtype=torch.float64).reshape_as(output)
    (actual,) = torch.autograd.grad(output, x, upstream)
    expected = expected_input_gradient(upstream, tuple(x.shape), 3)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(output[:, 1], x[:, 3:5].mean(1), atol=0, rtol=0)

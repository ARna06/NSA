from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from phase1.selected_attention_cases import make_block_selection
from phase1.selected_attention_reference import selected_attention_reference
from phase5.chunked_oracle import selected_attention_chunked_reference


def _values(length: int = 73):
    torch.manual_seed(2027)
    q = torch.randn((1, length, 4, 8), device="cuda", dtype=torch.float32)
    k = torch.randn((1, length, 1, 8), device="cuda", dtype=torch.float32)
    v = torch.randn((1, length, 1, 6), device="cuda", dtype=torch.float32)
    upstream = torch.randn((1, length, 4, 6), device="cuda", dtype=torch.float32)
    indices, counts = make_block_selection(
        batch=1,
        length=length,
        kv_heads=1,
        block_size=16,
        topk=4,
        pattern="sink",
        variable_counts=True,
        unsorted=True,
        duplicates=False,
        device=torch.device("cuda"),
        seed=17,
    )
    return q, k, v, indices, counts, upstream


def _original(values):
    q, k, v, indices, counts, upstream = values
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    output = selected_attention_reference(q_ref, k_ref, v_ref, indices, counts, 16)
    output.backward(upstream)
    return output.detach(), q_ref.grad.detach(), k_ref.grad.detach(), v_ref.grad.detach()


def test_chunked_oracle_has_no_forbidden_imports_or_calls():
    source_path = Path(__file__).with_name("chunked_oracle.py")
    tree = ast.parse(source_path.read_text())
    forbidden = ("triton", "fla", "phase3", "phase4", "fsa", "dispatcher")
    imported = []
    called = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name.lower() for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append((node.module or "").lower())
        elif isinstance(node, ast.Call):
            called.append(ast.unparse(node.func).lower())
    assert not any(token in name for token in forbidden for name in imported)
    assert not any(token in name for token in forbidden for name in called)


@pytest.mark.parametrize("chunk_size", [1, 7, 19, 128])
def test_chunked_matches_original_phase1_oracle(chunk_size: int):
    values = _values()
    expected = _original(values)
    actual = selected_attention_chunked_reference(
        *values[:5], values[5], 16, query_chunk_size=chunk_size
    )
    for reference, chunked in zip(expected, (actual.output, actual.dq, actual.dk, actual.dv)):
        torch.testing.assert_close(chunked, reference, rtol=2e-5, atol=2e-5)


def test_chunk_sizes_are_materially_equivalent():
    values = _values(41)
    results = [
        selected_attention_chunked_reference(
            *values[:5], values[5], 16, query_chunk_size=chunk_size
        )
        for chunk_size in (3, 11, 64)
    ]
    for candidate in results[1:]:
        for reference, actual in zip(
            (results[0].output, results[0].dq, results[0].dk, results[0].dv),
            (candidate.output, candidate.dq, candidate.dk, candidate.dv),
        ):
            torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-5)


def test_multiple_kv_heads_match_original_oracle():
    torch.manual_seed(2028)
    length = 37
    q = torch.randn((1, length, 8, 8), device="cuda", dtype=torch.float32)
    k = torch.randn((1, length, 2, 8), device="cuda", dtype=torch.float32)
    v = torch.randn((1, length, 2, 6), device="cuda", dtype=torch.float32)
    upstream = torch.randn((1, length, 8, 6), device="cuda", dtype=torch.float32)
    indices, counts = make_block_selection(
        batch=1,
        length=length,
        kv_heads=2,
        block_size=16,
        topk=4,
        pattern="local",
        variable_counts=True,
        unsorted=False,
        duplicates=False,
        device=torch.device("cuda"),
        seed=41,
    )
    values = q, k, v, indices, counts, upstream
    expected = _original(values)
    actual = selected_attention_chunked_reference(
        q, k, v, indices, counts, upstream, 16, query_chunk_size=9
    )
    for reference, chunked in zip(expected, (actual.output, actual.dq, actual.dk, actual.dv)):
        torch.testing.assert_close(chunked, reference, rtol=2e-5, atol=2e-5)

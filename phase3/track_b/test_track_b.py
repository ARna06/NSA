"""Passing acceptance tests replacing small-GQA xfails for the Track B path."""

from __future__ import annotations

import pytest

from phase3.track_b.run_correctness import CASES, run


@pytest.mark.parametrize("gqa", [1, 2, 4, 8])
def test_track_b_small_gqa_backward(gqa):
    result = run(CASES[gqa], seed=17, variable=True, unsorted=True)
    assert result["status"] == "pass"
    assert all(status == "pass" for status in result["component_status"].values())

#!/usr/bin/env python3
"""Verify frozen implementation, dependency bundle, and contract hashes."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_FILES = {
    "phase1/selected_attention_reference.py": "bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a",
    "results/phase1/correctness-contract.md": "31d91826b49db248e99b542f91d3e432d45aaddcbeca987f39445b9a34e6b540",
    "phase3/a1/implementation.py": "2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240",
    "phase3/remediation/implementation.py": "880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1",
    "phase3/track_b/implementation.py": "788cc3a78a07a175054f6a82d6a403e407cc4f493ede241190d7dc8dd15fb8ee",
    "phase4/dispatcher.py": "f84d12b54d8db5c3f09035aa9f683603a545eb155020c36244d5c7a2064611bd",
    "fla-native-sparse-attention/native_sparse_attention/ops/parallel.py": "9d032c5167dce989117d694fd66847b2e2e029ca54fc3a2a95590faff670b8a2",
    "fla-native-sparse-attention/3rdparty/flash-linear-attention/fla/ops/utils/pooling.py": "f19ce94dd86eaf1f8f892318277b1fa5250a7909b048918864632193ae8c0208",
}
EXPECTED_BUNDLES = {
    "artifact/bundles/native-sparse-attention-135cf9a.bundle": "8275ea33e492ef04be5e6fed58c85244d6abc43118d32fad3df57a5b310d912d",
    "artifact/bundles/flash-linear-attention-1db7dea.bundle": "a564cc2a1fec3298969c11cebae775e30b8784bcbbfe0317b51d10013d72432f",
}


def digest(path: Path) -> str:
    if not path.is_file():
        raise SystemExit(f"ARTIFACT_ERROR: missing {path.relative_to(ROOT)}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    actual = {}
    for relative, expected in {**EXPECTED_FILES, **EXPECTED_BUNDLES}.items():
        value = digest(ROOT / relative)
        if value != expected:
            raise SystemExit(f"ARTIFACT_ERROR: {relative} hash {value} != {expected}")
        actual[relative] = value
    for bundle in EXPECTED_BUNDLES:
        subprocess.run(["git", "bundle", "verify", str(ROOT / bundle)], check=True, capture_output=True)
    print(json.dumps({"status": "ARTIFACT_VERIFIED", "sha256": actual}, sort_keys=True))


if __name__ == "__main__":
    main()

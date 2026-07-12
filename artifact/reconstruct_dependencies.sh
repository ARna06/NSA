#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
NSA_BUNDLE="$ROOT/artifact/bundles/native-sparse-attention-135cf9a.bundle"
FLA_BUNDLE="$ROOT/artifact/bundles/flash-linear-attention-1db7dea.bundle"
NSA_SHA=8275ea33e492ef04be5e6fed58c85244d6abc43118d32fad3df57a5b310d912d
FLA_SHA=a564cc2a1fec3298969c11cebae775e30b8784bcbbfe0317b51d10013d72432f
NSA_COMMIT=135cf9ab3aaa61e0b047679d51a79ecf714e8293
FLA_COMMIT=1db7dea53b612c70f9389a5e0d1833e76fda1f2b
TARGET=${1:-"$ROOT/fla-native-sparse-attention"}
PYTHON_BIN=${PYTHON_BIN:-python}

fail() { echo "RECONSTRUCTION_ERROR: $*" >&2; exit 1; }
command -v git >/dev/null || fail "git is unavailable"
command -v sha256sum >/dev/null || fail "sha256sum is unavailable"
[[ -f "$NSA_BUNDLE" ]] || fail "missing $NSA_BUNDLE"
[[ -f "$FLA_BUNDLE" ]] || fail "missing $FLA_BUNDLE"
[[ $(sha256sum "$NSA_BUNDLE" | awk '{print $1}') == "$NSA_SHA" ]] || fail "NSA bundle hash mismatch"
[[ $(sha256sum "$FLA_BUNDLE" | awk '{print $1}') == "$FLA_SHA" ]] || fail "FLA bundle hash mismatch"
git bundle verify "$NSA_BUNDLE" >/dev/null
git bundle verify "$FLA_BUNDLE" >/dev/null
[[ ! -e "$TARGET" ]] || fail "target already exists: $TARGET"

git clone --no-hardlinks --branch phase6-portable "$NSA_BUNDLE" "$TARGET"
[[ $(git -C "$TARGET" rev-parse HEAD) == "$NSA_COMMIT" ]] || fail "NSA commit mismatch"
FLA_TARGET="$TARGET/3rdparty/flash-linear-attention"
git clone --no-hardlinks --branch phase6-compat "$FLA_BUNDLE" "$FLA_TARGET"
[[ $(git -C "$FLA_TARGET" rev-parse HEAD) == "$FLA_COMMIT" ]] || fail "FLA commit mismatch"
git -C "$TARGET" submodule absorbgitdirs 3rdparty/flash-linear-attention
[[ $(git -C "$TARGET" submodule status 3rdparty/flash-linear-attention | cut -c2-41) == "$FLA_COMMIT" ]] || fail "FLA gitlink mismatch"

"$PYTHON_BIN" -m pip install --no-deps --no-build-isolation -e "$TARGET"
echo "DEPENDENCIES_RECONSTRUCTED NSA=$NSA_COMMIT FLA=$FLA_COMMIT TARGET=$TARGET"

#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python}
export PYTHONPATH="$ROOT/fla-native-sparse-attention:$ROOT"
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-"$ROOT/.artifact-triton-cache"}
mkdir -p "$TRITON_CACHE_DIR"

usage() {
  echo "usage: artifact/run.sh {environment|reconstruct|verify|smoke|compatibility|a1-correctness|dispatcher|exact-unit|exact-64k|exact-full|benchmark}" >&2
  exit 2
}

case ${1:-} in
  environment)
    "$PYTHON_BIN" "$ROOT/artifact/verify_environment.py"
    ;;
  reconstruct)
    "$ROOT/artifact/reconstruct_dependencies.sh" "${2:-$ROOT/fla-native-sparse-attention}"
    ;;
  verify)
    "$PYTHON_BIN" "$ROOT/artifact/verify_artifact.py"
    ;;
  smoke)
    "$PYTHON_BIN" -m pytest -q "$ROOT/compatibility/test_mean_pooling_reference.py" "$ROOT/phase3/a1/test_a1.py"
    ;;
  compatibility)
    "$PYTHON_BIN" -m pytest -q "$ROOT/compatibility/test_mean_pooling_reference.py" -vv
    "$PYTHON_BIN" -m compatibility.run_mean_pooling_correctness --output "${2:-$ROOT/results/phase6/compatibility-clean-room.json}"
    ;;
  a1-correctness)
    PHASE1_DIR=${2:-"$ROOT/results/phase6/phase1-clean-room"}
    "$PYTHON_BIN" -m phase1.run_correctness --output-dir "$PHASE1_DIR"
    "$PYTHON_BIN" -m phase3.remediation.run_correctness --phase1-json "$PHASE1_DIR/correctness.json" --output "${3:-$ROOT/results/phase6/a1-clean-room.json}"
    "$PYTHON_BIN" -m pytest -q "$ROOT/phase3/a1/test_a1.py" "$ROOT/phase3/remediation/test_remediation.py" "$ROOT/phase1/test_expected_failures.py" -rxX
    ;;
  dispatcher)
    "$PYTHON_BIN" -m pytest -q "$ROOT/phase4/test_dispatcher.py" -ra
    ;;
  exact-unit)
    "$PYTHON_BIN" -m pytest -q "$ROOT/phase5/test_chunked_oracle.py" -vv
    ;;
  exact-64k)
    "$PYTHON_BIN" -m phase5.run_exact_length --case t65536_sink_variable_unsorted_seed17 --json "${2:-$ROOT/results/phase6/exact-64k-clean-room.json}" --csv "${3:-$ROOT/results/phase6/exact-64k-clean-room.csv}"
    ;;
  exact-full)
    "$PYTHON_BIN" -m phase5.run_exact_length --json "${2:-$ROOT/results/phase6/exact-full-clean-room.json}" --csv "${3:-$ROOT/results/phase6/exact-full-clean-room.csv}"
    ;;
  benchmark)
    OUT=${2:-"$ROOT/results/phase6/benchmark-clean-room"}
    mkdir -p "$OUT"
    "$PYTHON_BIN" -m phase4.end_to_end benchmark --output "$OUT/results.json" --csv "$OUT/results.csv" --prediction "$OUT/prediction.json" --warmups 3 --repetitions 10 --calibration-repetitions 5
    ;;
  *) usage ;;
esac

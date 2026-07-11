"""Independent exact-topk16 oracle gate for the FSA comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from phase2c.common import ComparisonCase, component_metrics, make_inputs, passes
from phase2c.run_correctness import oracle, run_fsa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(); rows = []
    for gqa in (1, 2, 4, 8):
        for seed in (17, 41, 97):
            case = ComparisonCase(
                f"fsa_exact_topk16_gqa{gqa}", 1025, gqa, 128, 128,
                "uniform", "fixed", kv_heads=1, block_size=64, topk=16, seed=seed,
            )
            q, k, v, do, indices, counts = make_inputs(case)
            reference = oracle(case, q, k, v, do, indices, counts)
            actual = run_fsa(case, q, k, v, do, indices, counts)
            names = ("output", "dq", "dk", "dv")
            metrics = {name: component_metrics(ref, value) for name, ref, value in zip(names, reference, actual)}
            row = case.payload() | {"implementation": "fsa", "metrics": metrics, "status": "pass" if passes(metrics) else "fail"}
            rows.append(row); print(json.dumps(row, sort_keys=True), flush=True)
            torch.cuda.empty_cache()
    payload = {"rows": rows, "status": "pass" if all(row["status"] == "pass" for row in rows) else "fail"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if payload["status"] != "pass": raise SystemExit(1)


if __name__ == "__main__":
    main()

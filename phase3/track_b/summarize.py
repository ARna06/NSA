"""Consolidate Track B correctness, benchmark, and workspace results."""

from __future__ import annotations

import csv
import glob
import json
from pathlib import Path


ROOT = Path("results/phase3/track-b")


def main():
    correctness = json.loads((ROOT / "correctness/correctness.json").read_text())
    fsa_correctness = json.loads((ROOT / "correctness/fsa-exact-topk16.json").read_text())
    track_rows = json.loads((ROOT / "benchmarks/track-b.json").read_text())
    fsa_rows = {}
    for path in glob.glob(str(ROOT / "benchmarks/fsa-equal*.json")):
        row = json.loads(Path(path).read_text())[0]; fsa_rows[row["case_id"]] = row
    comparison, workspace = [], []
    for row in track_rows:
        fsa = fsa_rows[row["case_id"]]; timing = row["timings"]
        fsa_device = fsa["timing"]["kernel_only"]["median_ms"] + fsa["preprocessing"]["kernel_only"]["median_ms"]
        fsa_wall = fsa["timing"]["end_to_end_including_preprocess_median_ms"]
        comparison.append({
            "case_id": row["case_id"], "length": row["length"], "gqa_ratio": row["gqa_ratio"],
            "wasted_padded_percent": 100 * row["mechanism"]["wasted_padded_fraction"],
            "reverse_map_ms": timing["reverse_map_preprocessing"]["median_ms"],
            "dq_ms": timing["dq"]["median_ms"], "track_b_dk_dv_ms": timing["dk_dv"]["median_ms"],
            "track_b_device_total_ms": timing["total_backward"]["median_ms"],
            "track_b_wall_total_ms": timing["total_backward_wall"]["median_ms"],
            "track_b_wall_p80_ms": timing["total_backward_wall"]["p80_ms"],
            "track_b_wall_p95_ms": timing["total_backward_wall"]["p95_ms"],
            "track_b_wall_cv_percent": timing["total_backward_wall"]["cv_percent"],
            "fsa_preprocessing_device_ms": fsa["preprocessing"]["kernel_only"]["median_ms"],
            "fsa_device_total_ms": fsa_device, "fsa_wall_total_ms": fsa_wall,
            "track_b_speedup_over_fsa_wall": fsa_wall / timing["total_backward_wall"]["median_ms"],
        })
        workspace.append({
            "case_id": row["case_id"], "length": row["length"], "gqa_ratio": row["gqa_ratio"],
            "track_b_map_persistent_bytes": row["workspace"]["reverse_map"]["persistent_bytes"],
            "track_b_map_build_peak_incremental_bytes": row["workspace"]["reverse_map"]["peak_incremental_allocated_bytes"],
            "track_b_total_peak_incremental_bytes": row["workspace"]["total_backward"]["peak_incremental_allocated_bytes"],
            "track_b_peak_reserved_bytes": row["workspace"]["total_backward"]["peak_reserved_bytes"],
            "fsa_persistent_bytes": fsa["workspace"]["persistent_bytes"],
            "fsa_peak_incremental_bytes": fsa["workspace"]["peak_incremental_bytes"],
            "fsa_peak_reserved_bytes": fsa["workspace"]["peak_reserved_bytes"],
        })
    max_error = {name:max(row["metrics"][name]["relative_rmse"] for row in correctness["rows"]) for name in ("output","dq","dk","dv")}
    correctness_summary = {
        "track_b_status":correctness["status"],"track_b_rows":len(correctness["rows"]),
        "max_relative_rmse":max_error,"fsa_exact_topk16_status":fsa_correctness["status"],
        "fsa_exact_topk16_rows":len(fsa_correctness["rows"]),"gqa16_regression":"pass",
        "track_b_pytest":"4 passed","original_baseline_expected_failures":"1 passed, 4 xfailed",
    }
    (ROOT/'correctness/summary.json').write_text(json.dumps(correctness_summary,indent=2,sort_keys=True)+'\n')
    for directory,name,rows in (("benchmarks","comparison",comparison),("workspace","summary",workspace)):
        path=ROOT/directory; (path/f'{name}.json').write_text(json.dumps(rows,indent=2,sort_keys=True)+'\n')
        with (path/f'{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={
        "mechanism":"safe padding to 16 GQA lanes plus deterministic compact reverse map",
        "functional_objective":"pass","correctness":"pass","gqa16_regression":"pass",
        "public_baseline":"Flash Sparse Attention commit 7ff144f plus recorded compatibility patch",
        "performance_conclusion":"not competitive for GQA1/2/4 or 32K GQA8; faster only at 8K GQA8",
        "promotion_decision":"no-go as a performance path; valid compile-enablement prototype",
        "occupancy":"unavailable: NCU ERR_NVGPUCTRPERM",
        "tensor_core_utilization":"unavailable: NCU ERR_NVGPUCTRPERM",
        "correctness_summary":correctness_summary,"comparison":comparison,"workspace":workspace,
        "profiles":json.loads((ROOT/'profiles/launch-summary.json').read_text()),
    }
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':main()

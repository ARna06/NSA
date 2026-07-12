"""Merge FSA comparator evidence and write the Phase 4A summary."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def number(value):
    return None if value in (None, "", "None") else float(value)


def classify(a1: float, baseline: float) -> tuple[str, float]:
    improvement = 100 * (baseline - a1) / baseline
    if improvement >= 5:
        return "supported and faster", improvement
    if improvement > -5:
        return "supported but neutral", improvement
    return "supported but slower", improvement


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/phase4"))
    args = parser.parse_args()
    csv_path = args.results_dir / "generalization.csv"
    with csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    fsa_raw = defaultdict(list)
    for path in sorted((args.results_dir / "raw" / "fsa").glob("*.json")):
        item = json.loads(path.read_text())
        fsa_raw[item["case_id"]].append(item)

    extra_fields = [
        "fsa_correctness_pass", "fsa_seeds_completed", "fsa_median_ms",
        "strongest_valid_baseline", "strongest_baseline_median_ms",
        "a1_vs_strongest_improvement_percent", "preprocessing_included_in_total",
    ]
    for row in rows:
        baseline = number(row["baseline_median_ms"])
        a1 = number(row["a1_median_ms"])
        fsa_items = fsa_raw.get(row["case_id"], [])
        measured_fsa = [item for item in fsa_items if item.get("status") == "measured"]
        fsa_correct = (
            len(measured_fsa) == 3
            and all(item.get("correctness", {}).get("pass") for item in measured_fsa)
        )
        fsa_medians = [
            item["benchmark"]["timing"]["kernel_only"]["median_ms"]
            + item["benchmark"]["preprocessing"]["kernel_only"]["median_ms"]
            for item in measured_fsa
        ]
        fsa_median = statistics.median(fsa_medians) if fsa_correct else None
        row["fsa_correctness_pass"] = fsa_correct if row["fsa_applicable"] == "True" else ""
        row["fsa_seeds_completed"] = len(fsa_items) if row["fsa_applicable"] == "True" else ""
        row["fsa_median_ms"] = fsa_median if fsa_median is not None else ""
        row["preprocessing_included_in_total"] = True
        if row["fsa_applicable"] == "True":
            row["fsa_status"] = "measured and correct" if fsa_correct else "invalid comparator"
        if baseline is None or a1 is None:
            row["strongest_valid_baseline"] = "none"
            row["strongest_baseline_median_ms"] = ""
            row["a1_vs_strongest_improvement_percent"] = ""
            continue
        if fsa_median is not None and fsa_median < baseline:
            strongest_name, strongest = "Flash Sparse Attention", fsa_median
        else:
            strongest_name, strongest = "original FLA", baseline
        row["strongest_valid_baseline"] = strongest_name
        row["strongest_baseline_median_ms"] = strongest
        if row["classification"] not in ("incorrect", "unsupported", "OOM"):
            row["classification"], improvement = classify(a1, strongest)
            row["a1_vs_strongest_improvement_percent"] = improvement

    fields = list(rows[0])
    for field in extra_fields:
        if field not in fields:
            fields.append(field)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    correctness_path = args.results_dir / "correctness.json"
    correctness_payload = json.loads(correctness_path.read_text())
    correctness_payload["fsa_comparator"] = {
        "commit": "7ff144fd7ff485dc4220d439f31cc1708b64fef3",
        "seeds": [17, 41, 97],
        "rows": [
            {
                "case_id": item["case_id"], "seed": item["seed"],
                "status": item["status"], "correctness": item.get("correctness"),
            }
            for items in fsa_raw.values() for item in items
        ],
    }
    correctness_path.write_text(json.dumps(correctness_payload, indent=2, sort_keys=True) + "\n")

    raw_primary = [
        json.loads(path.read_text())
        for path in sorted((args.results_dir / "raw").glob("*.json"))
    ]
    errors = defaultdict(list)
    for item in raw_primary:
        for name, value in item.get("correctness", {}).get("errors", {}).items():
            errors[name].append(value)

    contract = [row for row in rows if row["family"] == "contract"]
    by_length = defaultdict(list)
    for row in contract:
        by_length[int(row["length"])].append(row)

    lines = [
        "# Phase 4A A1 Generalization",
        "",
        "## Scope And Protocol",
        "",
        "A1 and the upstream FLA kernels were not modified. The matrix was written",
        "before measurements and contains 88 cases: 72 contract-factorial cases,",
        "six batch-2 controls, and ten predeclared exploratory shape/FSA cases.",
        "Every case uses seeds 17, 41, and 97. Each implementation timing has three",
        "compilation-excluding warmups and five synchronized CUDA-event samples per",
        "seed (15 raw samples per configuration). Preprocessing is inside total time.",
        "Early diagnostic rows also retain standalone component timings, but these are",
        "not used for classification. Peak allocated and reserved memory are separate.",
        "",
        "The unchanged Phase 1 Python oracle is evaluated on a shape-equivalent",
        "partial-causal length (193 for B64, 97 for B32) for every non-length shape",
        "and all three seeds. Requested-length runs additionally check every gradient",
        "for NaN/Inf. This is the established kernel gate, but it is not a full 64K",
        "materialization of the Python oracle and remains an explicit limitation.",
        "",
        "## Classification",
        "",
    ]
    counts = Counter(row["classification"] for row in rows)
    for name in (
        "supported and faster", "supported but neutral", "supported but slower",
        "incorrect", "unsupported", "OOM",
    ):
        lines.append(f"- {name}: {counts.get(name, 0)}")

    lines.extend([
        "",
        "## Contract Scaling",
        "",
        "| T | Cases | Faster | Neutral | Slower | Median improvement vs strongest | Range |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for length in sorted(by_length):
        group = by_length[length]
        improvements = [number(row["a1_vs_strongest_improvement_percent"]) for row in group]
        improvements = [value for value in improvements if value is not None]
        lines.append(
            f"| {length // 1024}K | {len(group)} | "
            f"{sum(row['classification'] == 'supported and faster' for row in group)} | "
            f"{sum(row['classification'] == 'supported but neutral' for row in group)} | "
            f"{sum(row['classification'] == 'supported but slower' for row in group)} | "
            f"{statistics.median(improvements):.1f}% | "
            f"{min(improvements):.1f}% to {max(improvements):.1f}% |"
        )

    lines.extend([
        "",
        "## Correctness",
        "",
        f"All primary raw seed rows present: {len(raw_primary)}/264.",
    ])
    for name in ("output", "dq", "dk", "dv"):
        if errors[name]:
            threshold = 1.5 if name == "output" else 2.0
            lines.append(f"- Maximum {name} relative RMSE: {100*max(errors[name]):.3f}% (threshold {threshold:.1f}%).")
    lines.append("- Duplicate active blocks were not generated and remain outside the contract.")

    batch_rows = [row for row in rows if row["family"] == "batch"]
    lines.extend([
        "",
        "## Batch-2 Controls",
        "",
        "| T | Classification | FLA ms | A1 ms | Improvement | Peak allocated | Peak reserved |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for row in batch_rows:
        lines.append(
            f"| {int(row['length'])//1024}K | {row['classification']} | "
            f"{number(row['baseline_median_ms']):.3f} | {number(row['a1_median_ms']):.3f} | "
            f"{number(row['a1_vs_strongest_improvement_percent']):.1f}% | "
            f"{int(float(row['a1_peak_allocated_bytes_max'])):,} | "
            f"{int(float(row['a1_peak_reserved_bytes_max'])):,} |"
        )

    lines.extend([
        "",
        "## Exploratory Shapes",
        "",
        "These rows call the unchanged underlying launches but remain rejected by the",
        "frozen production selector. They do not change the approved A1 contract.",
        "",
        "| Case | Shape change | Classification | A1 ms | Strongest baseline | Improvement |",
        "|---|---|---|---:|---|---:|",
    ])
    for row in rows:
        if row["family"] != "shape":
            continue
        change = f"Dqk{row['qk_dim']}/Dv{row['value_dim']}/B{row['block_size']}/K{row['topk']}/T{int(row['length'])//1024}K"
        improvement = number(row["a1_vs_strongest_improvement_percent"])
        lines.append(
            f"| {row['case_id']} | {change} | {row['classification']} | "
            f"{number(row['a1_median_ms']):.3f} | {row['strongest_valid_baseline']} | "
            f"{improvement:.1f}% |"
        )

    lines.extend([
        "",
        "## FSA Comparator",
        "",
        "FSA is considered only for preregistered batch-1, equal-D, sorted, fixed-count",
        "cases. Its reverse-map preprocessing is included in the comparable CUDA-event",
        "total. No dimension substitution is used.",
        "",
        "| Case | FSA three-seed correctness | FLA ms | FSA ms | A1 ms | Strongest |",
        "|---|---|---:|---:|---:|---|",
    ])
    for row in rows:
        if row["fsa_applicable"] != "True":
            continue
        lines.append(
            f"| {row['case_id']} | {row['fsa_correctness_pass']} | "
            f"{number(row['baseline_median_ms']):.3f} | {number(row['fsa_median_ms']):.3f} | "
            f"{number(row['a1_median_ms']):.3f} | {row['strongest_valid_baseline']} |"
        )

    selector_rows = [row for row in rows if row["selector_supported"] == "True" and row["batch"] == "1"]
    beneficial = [row for row in selector_rows if row["classification"] == "supported and faster" and row["correctness_pass"] == "True"]
    passing_lengths = sorted({int(row["length"]) for row in beneficial})
    lines.extend([
        "",
        "## Smallest Supported Predicate",
        "",
    ])
    if len(beneficial) == len(selector_rows):
        lines.extend([
            "The smallest broad predicate supported by every factorial measurement is:",
            "",
            "`B=1, Hq=64, Hkv=4, GQA=16, Dqk=192, Dv=128, block_size=64,`",
            "`topk=16, T in {2K,4K,8K,16K,32K,64K}, BF16 inputs, FP32`",
            "`accumulation, causal fixed unique active block IDs, fixed or variable`",
            "`counts, sorted or unsorted indices, and uniform/local/sink selection.`",
            "",
            "Batch 2 is reported separately because only uniform/fixed/sorted selection",
            "was measured there. Exploratory dimension results are insufficient to infer",
            "a Cartesian production predicate and are not included.",
        ])
    else:
        lines.append(
            "No single predicate covering the full registered contract factorial is both correct and at least 5% faster."
        )
        lines.append(f"Beneficial tested lengths among passing rows: {passing_lengths}.")

    lines.extend([
        "",
        "## Integrity And Limitations",
        "",
        "- Phase 1 oracle SHA-256: `bebc9b2e6ae73be271218f58e8e45e1ccdf624f15e1ab8e60d06784cada0e16a`.",
        "- Original A1 SHA-256: `2bbc925df2c777c3bdf315782efcfa617289bd58a732ab5f1b2275636320d240`.",
        "- Deferred selector SHA-256: `880797918c69a75970a2ec6b3e9144e290e6becbd750417774ed141067057be1`.",
        "- GQA ratios other than 16 were not run because the A1 implementation contract does not permit them.",
        "- Dimension, block-size, and top-k expansion is a preregistered one-variable design, not a full Cartesian product; unmeasured combinations remain untested.",
        "- No automatic dispatch, tuning, or implementation change was made.",
    ])
    (args.results_dir / "generalization-summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"classifications": counts, "summary": str(args.results_dir / 'generalization-summary.md')}, default=dict))


if __name__ == "__main__":
    main()

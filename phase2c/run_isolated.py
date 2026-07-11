"""Run benchmark cases in isolated processes and combine their JSON results."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from phase2c.run_benchmarks import requested_cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case-prefix")
    args = parser.parse_args()
    case_dir = args.output.parent / f"{args.output.stem}-cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    cases = requested_cases()
    if args.case_prefix:
        cases = [case for case in cases if case.case_id.startswith(args.case_prefix)]
    combined = []
    for case in cases:
        output = case_dir / f"{case.case_id}.json"
        command = [
            sys.executable, "-m", "phase2c.run_benchmarks", "--implementation", args.implementation,
            "--case-id", case.case_id, "--output", str(output),
        ]
        completed = subprocess.run(command, text=True, capture_output=True, env=os.environ.copy())
        (case_dir / f"{case.case_id}.log").write_text(completed.stdout + completed.stderr)
        if output.exists():
            result = json.loads(output.read_text())[0]
        else:
            result = case.payload() | {
                "implementation": args.implementation, "status": "process_error",
                "reason": f"exit_status={completed.returncode}",
            }
        combined.append(result)
        args.output.write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"case_id": case.case_id, "status": result["status"]}), flush=True)


if __name__ == "__main__":
    main()

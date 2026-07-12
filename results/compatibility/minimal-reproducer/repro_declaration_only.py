"""Dependency-free reproduction of the Triton argument annotation conflict."""

from __future__ import annotations

import json
import traceback

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["T"])
def declaration_conflict_kernel(
    x,
    output,
    T: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x + offsets, mask=offsets < T, other=0.0)
    tl.store(output + offsets, values, mask=offsets < T)


def main() -> None:
    x = torch.arange(1, device="cuda", dtype=torch.float32)
    output = torch.empty_like(x)
    record = {
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "status": "not_run",
    }
    try:
        declaration_conflict_kernel[(1,)](x, output, T=1, BLOCK=1)
        torch.cuda.synchronize()
        record.update(status="pass", output=output.cpu().tolist())
    except Exception as error:
        record.update(
            status="error", error_type=type(error).__name__,
            error_message=str(error), traceback=traceback.format_exc(),
        )
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

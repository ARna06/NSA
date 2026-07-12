"""Smallest direct reproduction of the Triton 3.6 mean-pooling failure."""

from __future__ import annotations

import json
import traceback

import torch

from fla.ops.utils import mean_pooling


def main() -> None:
    torch.manual_seed(17)
    x = torch.arange(1, device="cuda", dtype=torch.float32).reshape(1, 1, 1, 1)
    x = x.to(torch.bfloat16).requires_grad_(True)
    record = {
        "dtype": str(x.dtype),
        "shape": list(x.shape),
        "stride": list(x.stride()),
        "contiguous": x.is_contiguous(),
        "chunk_size": 1,
        "forward_returned": False,
        "backward_requested": False,
    }
    try:
        output = mean_pooling(x, chunk_size=1)
        record["forward_returned"] = True
        record["backward_requested"] = True
        output.sum().backward()
        record["status"] = "pass"
    except Exception as error:
        record.update(
            status="error",
            error_type=type(error).__name__,
            error_message=str(error),
            traceback=traceback.format_exc(),
        )
    print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

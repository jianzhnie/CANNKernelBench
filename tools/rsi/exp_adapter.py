"""Standalone RSI evaluator for the level-1 Exp package.

The adapter is deliberately self-contained so the RSI runner evaluates the
candidate snapshot instead of importing the main repository.  It measures the
public ``cann_bench.exp`` entry point on an Ascend device and checks it against
an independent PyTorch reference.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

THRESHOLDS = {
    "float16": 2.0**-10,
    "bfloat16": 2.0**-7,
    "float32": 2.0**-13,
}


def _load_campaign(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _dtype(name: str) -> torch.dtype:
    return getattr(torch, name)


def _make_input(case: dict, index: int) -> torch.Tensor:
    shape = tuple(case["input_shape"][0])
    dtype = _dtype(case["dtype"][0])
    low, high = case.get("value_range", [-1.0, 1.0])
    generator = torch.Generator(device="cpu").manual_seed(2026000 + index)
    if isinstance(low, str):
        low = float(low)
    if isinstance(high, str):
        high = float(high)
    if math.isnan(float(low)) or math.isnan(float(high)):
        values = torch.full(shape, float("nan"), dtype=torch.float32)
    elif math.isinf(float(low)) or math.isinf(float(high)):
        values = torch.full(shape, float("inf"), dtype=torch.float32)
    elif float(low) == float(high):
        values = torch.full(shape, float(low), dtype=torch.float32)
    else:
        values = torch.empty(shape, dtype=torch.float32).uniform_(
            float(low), float(high), generator=generator
        )
    return values.to(dtype=dtype, device="npu")


def _reference(values: torch.Tensor, attrs: dict) -> torch.Tensor:
    # Keep the reference independent of the candidate implementation.  FP16
    # and BF16 are promoted to FP32 for stable comparison, then cast back to
    # the public output dtype.
    compute_dtype = (
        torch.float32
        if values.dtype in (torch.float16, torch.bfloat16)
        else values.dtype
    )
    exponent = values.to(compute_dtype) * float(attrs.get("scale", 1.0))
    exponent = exponent + float(attrs.get("shift", 0.0))
    base = float(attrs.get("base", -1.0))
    if base > 0:
        exponent = exponent * math.log(base)
    output = torch.exp(exponent)
    return output.to(values.dtype) if output.dtype != values.dtype else output


def _error(actual: torch.Tensor, expected: torch.Tensor, dtype_name: str) -> dict:
    actual_f = actual.float()
    expected_f = expected.float()
    nan_ok = torch.isnan(actual_f) == torch.isnan(expected_f)
    inf_ok = torch.isinf(actual_f) == torch.isinf(expected_f)
    sign_ok = (~torch.isinf(expected_f)) | (torch.signbit(actual_f) == torch.signbit(expected_f))
    special_ok = bool((nan_ok & inf_ok & sign_ok).all().item())
    finite = torch.isfinite(actual_f) & torch.isfinite(expected_f)
    if finite.any():
        abs_error = (actual_f[finite] - expected_f[finite]).abs()
        relative = abs_error / (expected_f[finite].abs() + 1.0e-7)
        mere = float(relative.mean().item())
        mare = float(relative.max().item())
        max_abs = float(abs_error.max().item())
    else:
        mere = mare = max_abs = 0.0
    threshold = THRESHOLDS[dtype_name]
    return {
        "max_abs": max_abs,
        "mere": mere,
        "mare": mare,
        "threshold": threshold,
        "special_values_match": special_ok,
        "passed": special_ok and mere < threshold and mare < 10.0 * threshold,
    }


def _sync() -> None:
    torch.npu.synchronize()


def _measure(operation, values, attrs: dict) -> float:
    for _ in range(2):
        operation(values, **attrs)
    _sync()
    iterations = 5 if values.numel() < 16 * 1024 * 1024 else 2
    start = time.perf_counter()
    for _ in range(iterations):
        operation(values, **attrs)
    _sync()
    return (time.perf_counter() - start) * 1.0e6 / iterations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("build", "install", "evaluate"))
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.stage in ("build", "install"):
        return 0
    if args.report is None:
        raise SystemExit("evaluate requires --report")
    # StandaloneSteps executes the adapter with the candidate snapshot as its
    # working directory.  Resolve imports from that snapshot, never from the
    # repository checkout that owns this adapter.
    work = Path.cwd().resolve()
    # The image ships Triton-Ascend with C++20 torch headers while its
    # default compiler flag is C++17.  Keep this compatibility shim in the
    # evaluator, outside every candidate snapshot.
    wrapper = Path("/tmp/rsi-cxx20")
    if not wrapper.exists():
        wrapper.write_text(
            "#!/usr/bin/env bash\n"
            "args=()\n"
            "for arg in \"$@\"; do\n"
            "  if [ \"$arg\" = \"-std=c++17\" ]; then "
            "args+=(\"-std=c++20\"); else args+=(\"$arg\"); fi\n"
            "done\n"
            "exec /usr/bin/g++ \"${args[@]}\"\n",
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
    os.environ.setdefault("CC", str(wrapper))
    sys.path.insert(0, str(work))
    module = importlib.import_module("cann_bench")
    operation = module.exp
    campaign = _load_campaign(args.campaign)
    rows = []
    for index, case in enumerate(campaign["cases"]):
        values = _make_input(case, index)
        attrs = case.get("attrs", {})
        expected = _reference(values, attrs)
        actual = operation(values, **attrs)
        _sync()
        errors = _error(actual, expected, case["dtype"][0])
        elapsed_us = _measure(operation, values, attrs)
        rows.append(
            {
                "case_id": case["case_id"],
                "passed": bool(errors["passed"]),
                "elapsed_us": elapsed_us,
                **errors,
            }
        )
        del values, expected, actual
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {"operator": campaign["operator"], "cases": rows},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if all(row["passed"] for row in rows) else 2


if __name__ == "__main__":
    raise SystemExit(main())

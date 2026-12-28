"""Run one bounded official case through every declared native backend entrypoint."""

from __future__ import annotations

import argparse
import importlib
import math
from pathlib import Path
from typing import Any

import torch
import yaml

from tools.benchmarks.benchmark_all import call_operator, tensor_from_case
from tools.benchmarks.benchmark_backends import configure_triton_compiler
from tools.benchmarks.validate_npu import (
    clone_value,
    compare,
    load_golden,
    move_to_cpu,
    move_value,
)

ROOT = Path(__file__).parents[2]


def estimate_elements(shape: Any) -> int:
    if not shape:
        return 0
    if isinstance(shape[0], list):
        return sum(estimate_elements(item) for item in shape)
    return math.prod(shape)


def first_case(operator: str) -> tuple[Path, dict[str, Any]]:
    task_dirs = sorted(ROOT.glob(f"official-tasks/level*/{operator}"))
    if not task_dirs:
        raise FileNotFoundError(f"no task contract for {operator}")
    payload = yaml.safe_load((task_dirs[0] / "cases.yaml").read_text(encoding="utf-8"))
    return task_dirs[0], payload["cases"][0]


def compare_contract(actual: Any, expected: Any, task_dir: Path) -> None:
    """Compare outputs while honoring proto fields with compare=false."""

    outputs = yaml.safe_load((task_dir / "proto.yaml").read_text(encoding="utf-8"))["outputs"]
    if not isinstance(actual, (tuple, list)) or not isinstance(expected, (tuple, list)):
        compare(actual, expected)
        return
    if len(outputs) == 1 and outputs[0].get("variadic"):
        if len(actual) != len(expected):
            raise AssertionError("variadic output length differs from the task contract")
        for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
            compare(got, want, f"output[{index}]")
        return
    if len(actual) != len(expected) or len(actual) != len(outputs):
        raise AssertionError("output structure differs from the task contract")
    for index, (got, want, spec) in enumerate(zip(actual, expected, outputs, strict=True)):
        if spec.get("compare", True) is False:
            if not isinstance(got, torch.Tensor) or not isinstance(want, torch.Tensor):
                raise AssertionError(f"output[{index}] must remain tensor-shaped")
            if got.shape != want.shape or got.dtype != want.dtype:
                raise AssertionError(f"output[{index}] shape or dtype differs")
        else:
            compare(got, want, f"output[{index}]")


def run_backend(backend: str, max_elements: int) -> tuple[int, int, int]:
    module = importlib.import_module(f"cann_bench.{backend}")
    native = tuple(getattr(module, "NATIVE_OPERATORS", ()))
    composite = tuple(getattr(module, "COMPOSITE_OPERATORS", ()))
    operators = native + tuple(item for item in composite if item not in native)
    generator = torch.Generator(device="cpu").manual_seed(20261227)
    totals = {"pass": 0, "fail": 0, "skip": 0}
    for operator in operators:
        try:
            task_dir, case = first_case(operator)
            if estimate_elements(case.get("input_shape", [])) > max_elements:
                print(f"{backend}\t{operator}\tSKIP\tlarge-first-case")
                totals["skip"] += 1
                continue
            shapes = case.get("input_shape", [])
            dtypes = case.get("dtype", [])
            ranges = case.get("value_range", [])
            if shapes and isinstance(shapes[0], int):
                shapes = [shapes]
            if ranges and isinstance(ranges[0], (int, float, str)):
                ranges = [ranges] * len(shapes)
            values = [
                tensor_from_case(shape, dtype, value_range, torch.device("cpu"), generator)
                for shape, dtype, value_range in zip(shapes, dtypes, ranges, strict=False)
            ]
            golden = load_golden(task_dir)
            preprocess = getattr(golden, "get_input", None)
            if preprocess is not None:
                try:
                    processed = preprocess(
                        *values,
                        **case.get("attrs", {}),
                        case_name=str(case.get("note", "")),
                        case_idx=int(case.get("case_id", 1)),
                    )
                    if isinstance(processed, (tuple, list)):
                        values = list(processed)
                except (TypeError, ValueError, RuntimeError):
                    pass
            expected = call_operator(
                getattr(golden, operator), clone_value(values), clone_value(case.get("attrs", {}))
            )
            actual = call_operator(
                getattr(module, operator),
                clone_value(move_value(values, torch.device("npu:0"))),
                clone_value(case.get("attrs", {})),
            )
            torch.npu.synchronize()
            compare_contract(move_to_cpu(actual), expected, task_dir)
        except Exception as error:  # noqa: BLE001
            print(f"{backend}\t{operator}\tFAIL\t{type(error).__name__}: {error}")
            totals["fail"] += 1
        else:
            print(f"{backend}\t{operator}\tPASS")
            totals["pass"] += 1
    print(f"{backend}\ttotals\t{totals}")
    return totals["pass"], totals["fail"], totals["skip"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", nargs="+", choices=["ascendc", "tilelang", "triton"])
    parser.add_argument("--max-elements", type=int, default=200_000)
    args = parser.parse_args(argv)
    configure_triton_compiler()
    failures = 0
    for backend in args.backends or ["ascendc", "tilelang", "triton"]:
        _, failed, _ = run_backend(backend, args.max_elements)
        failures += failed
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

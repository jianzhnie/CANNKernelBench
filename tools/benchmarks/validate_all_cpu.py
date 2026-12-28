"""Validate every bounded official case against its independent CPU golden."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
from pathlib import Path
from typing import Any

import torch
import yaml

from tools.benchmarks.benchmark_all import call_operator, tensor_from_case

TASK_ROOT = Path("official-tasks")
PACKAGE = importlib.import_module("cann_bench")


def estimate_shape(shape: Any) -> int:
    """Estimate the number of elements represented by a YAML shape."""
    if shape is None or not shape:
        return 0
    if isinstance(shape, list) and isinstance(shape[0], list):
        return sum(estimate_shape(item) for item in shape)
    return math.prod(int(item) for item in shape)


def load_golden(task_dir: Path) -> Any:
    """Import one task's independent reference module."""
    spec = importlib.util.spec_from_file_location(
        f"cpu_all_golden_{task_dir.parent.name}_{task_dir.name}",
        task_dir / "golden.py",
    )
    if spec is None or spec.loader is None:
        raise ImportError(task_dir / "golden.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_case(
    task_dir: Path, case: dict[str, Any], generator: torch.Generator
) -> tuple[list[Any], dict[str, Any], Any]:
    """Materialize and preprocess one official case on CPU."""
    shapes = case.get("input_shape", [])
    dtypes = case.get("dtype", [])
    ranges = case.get("value_range", [])
    if shapes and isinstance(shapes[0], int):
        shapes = [shapes]
    if ranges and isinstance(ranges[0], int | float | str):
        ranges = [ranges] * len(shapes)
    inputs = [
        tensor_from_case(shape, dtype, value_range, torch.device("cpu"), generator)
        for shape, dtype, value_range in zip(shapes, dtypes, ranges, strict=False)
    ]
    golden = load_golden(task_dir)
    preprocess = getattr(golden, "get_input", None)
    if preprocess is not None:
        kwargs = {
            "case_name": str(case.get("note", "")),
            "case_idx": int(case.get("case_id", 1)),
        }
        try:
            processed = preprocess(*inputs, **case.get("attrs", {}), **kwargs)
            if isinstance(processed, tuple | list):
                inputs = list(processed)
        except (TypeError, ValueError, RuntimeError):
            pass
    return inputs, case.get("attrs", {}), golden


def clone_value(value: Any) -> Any:
    """Clone tensors before each call so in-place contracts do not cross-contaminate."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, list):
        return [clone_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_value(item) for item in value)
    if isinstance(value, dict):
        return {key: clone_value(item) for key, item in value.items()}
    return value


def compare(actual: Any, expected: Any, path: str = "output") -> None:
    """Compare tensors and nested result structures with platform-like tolerances."""
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor):
            raise AssertionError(
                f"{path}: expected tensor, got {type(actual).__name__}"
            )
        if actual.shape != expected.shape:
            raise AssertionError(f"{path}: shape {actual.shape} != {expected.shape}")
        if actual.dtype != expected.dtype:
            raise AssertionError(f"{path}: dtype {actual.dtype} != {expected.dtype}")
        if str(actual.dtype).startswith("torch.float8") or str(
            expected.dtype
        ).startswith("torch.float8"):
            torch.testing.assert_close(
                actual, expected, rtol=0.0, atol=0.0, equal_nan=True
            )
        else:
            torch.testing.assert_close(
                actual, expected, rtol=2e-3, atol=2e-3, equal_nan=True
            )
        return
    if isinstance(expected, tuple | list) or hasattr(expected, "_fields"):
        if not isinstance(actual, tuple | list) and not hasattr(actual, "_fields"):
            raise AssertionError(f"{path}: structure differs")
        if len(actual) != len(expected):
            raise AssertionError(f"{path}: structure differs")
        for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
            compare(got, want, f"{path}[{index}]")
        return
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"{path}: mapping differs")
        for key in expected:
            compare(actual[key], expected[key], f"{path}[{key!r}]")
        return
    if actual != expected:
        raise AssertionError(f"{path}: {actual!r} != {expected!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-elements", type=int, default=5_000_000)
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument(
        "--levels",
        nargs="+",
        default=["level1", "level2", "level3", "level4", "level5"],
    )
    arguments = parser.parse_args()
    generator = torch.Generator(device="cpu").manual_seed(arguments.seed)
    totals = {"pass": 0, "fail": 0, "skip": 0, "error": 0}
    failures: list[tuple[str, str, str]] = []
    for level_name in arguments.levels:
        level_dir = TASK_ROOT / level_name
        for task_dir in sorted(path for path in level_dir.iterdir() if path.is_dir()):
            payload = yaml.safe_load((task_dir / "cases.yaml").read_text())
            operator_name = task_dir.name
            candidate = getattr(PACKAGE, operator_name)
            for case in payload["cases"]:
                case_id = int(case.get("case_id", 0))
                elements = estimate_shape(case.get("input_shape", []))
                key = f"{level_name}/{operator_name} case={case_id}"
                if elements > arguments.max_elements:
                    totals["skip"] += 1
                    continue
                try:
                    inputs, attrs, golden = load_case(task_dir, case, generator)
                    reference = getattr(golden, operator_name)
                    expected = call_operator(
                        reference, clone_value(inputs), clone_value(attrs)
                    )
                    actual = call_operator(
                        candidate, clone_value(inputs), clone_value(attrs)
                    )
                    compare(actual, expected)
                    totals["pass"] += 1
                except Exception as exc:  # noqa: BLE001
                    totals["fail"] += 1
                    failures.append(
                        (key, type(exc).__name__, str(exc).replace("\n", " ")[:300])
                    )
    print("totals", totals)
    print("tested", totals["pass"] + totals["fail"], "skipped", totals["skip"])
    for row in failures:
        print("FAIL\t" + "\t".join(row))
    return 0 if totals["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

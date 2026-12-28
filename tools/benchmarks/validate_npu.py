from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
from pathlib import Path
from typing import Any

import torch

from tools.benchmarks.benchmark_all import call_operator, tensor_from_case
from tools.benchmarks.benchmark_backends import configure_triton_compiler


def estimate_shape(shape: Any) -> int:
    if shape is None or not shape:
        return 0
    if isinstance(shape, list) and shape and isinstance(shape[0], list):
        return sum(estimate_shape(item) for item in shape)
    return math.prod(int(item) for item in shape)


def load_golden(task_dir: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        f"npu_golden_{task_dir.parent.name}_{task_dir.name}", task_dir / "golden.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(task_dir / "golden.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clone_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, list):
        return [clone_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_value(item) for item in value)
    if isinstance(value, dict):
        return {key: clone_value(item) for key, item in value.items()}
    return value


def move_value(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [move_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_value(item, device) for item in value)
    if isinstance(value, dict):
        return {key: move_value(item, device) for key, item in value.items()}
    return value


def move_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.cpu()
    if isinstance(value, list):
        return [move_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_cpu(item) for item in value)
    if isinstance(value, dict):
        return {key: move_to_cpu(item) for key, item in value.items()}
    return value


def compare(actual: Any, expected: Any, path: str = "output") -> None:
    if isinstance(expected, torch.Tensor):
        if (
            not isinstance(actual, torch.Tensor)
            or actual.shape != expected.shape
            or actual.dtype != expected.dtype
        ):
            raise AssertionError(
                f"{path}: type/shape/dtype differs "
                f"actual={type(actual).__name__} {getattr(actual, 'shape', None)} "
                f"{getattr(actual, 'dtype', None)} expected={expected.shape} {expected.dtype}"
            )
        if actual.dtype == torch.int8 or expected.dtype == torch.int8:
            # Quantized outputs are allowed a one-count rounding difference by
            # the task precision contract.
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=1, equal_nan=True)
        elif str(actual.dtype).startswith("torch.float8") or str(
            expected.dtype
        ).startswith("torch.float8"):
            torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0, equal_nan=True)
        else:
            torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3, equal_nan=True)
        return
    if isinstance(expected, (tuple, list)) or hasattr(expected, "_fields"):
        if not isinstance(actual, (tuple, list)) and not hasattr(actual, "_fields"):
            raise AssertionError(f"{path}: structure differs")
        if len(actual) != len(expected):
            raise AssertionError(f"{path}: structure differs")
        for i, (got, want) in enumerate(zip(actual, expected, strict=True)):
            compare(got, want, f"{path}[{i}]")
        return
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"{path}: mapping differs")
        for key in expected:
            compare(actual[key], expected[key], f"{path}[{key!r}]")
        return
    if actual != expected:
        raise AssertionError(f"{path}: {actual!r} != {expected!r}")


def compare_contract(actual: Any, expected: Any, task_dir: Path) -> None:
    """Compare outputs while honoring proto.yaml output policies."""
    import yaml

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
            continue
        compare(got, want, f"output[{index}]")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-elements", type=int, default=5_000_000)
    parser.add_argument("--levels", nargs="+", default=["level1", "level2"])
    parser.add_argument(
        "--backend",
        choices=["reference", "ascendc", "tilelang", "triton"],
        default="reference",
        help="backend module to validate against the official golden",
    )
    args = parser.parse_args()
    configure_triton_compiler()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    root = Path("official-tasks")
    package_name = "cann_bench" if args.backend == "reference" else f"cann_bench.{args.backend}"
    package = importlib.import_module(package_name)
    generator = torch.Generator(device="cpu").manual_seed(20261227)
    totals = {"pass": 0, "fail": 0, "skip": 0}
    failures = []
    for level in args.levels:
        for task_dir in sorted((root / level).iterdir()):
            if not task_dir.is_dir():
                continue
            payload = __import__("yaml").safe_load((task_dir / "cases.yaml").read_text())
            name = task_dir.name
            candidate = getattr(package, name)
            golden = load_golden(task_dir)
            reference = getattr(golden, name)
            for case in payload["cases"]:
                cid = int(case.get("case_id", 0))
                elements = estimate_shape(case.get("input_shape", []))
                key = f"{level}/{name} case={cid}"
                if elements > args.max_elements:
                    totals["skip"] += 1
                    continue
                try:
                    shapes = case.get("input_shape", [])
                    dtypes = case.get("dtype", [])
                    ranges = case.get("value_range", [])
                    if shapes and isinstance(shapes[0], int):
                        shapes = [shapes]
                    if ranges and isinstance(ranges[0], (int, float, str)):
                        ranges = [ranges] * len(shapes)
                    inputs_cpu = [
                        tensor_from_case(
                            shape, dtype, value_range, torch.device("cpu"), generator
                        )
                        for shape, dtype, value_range in zip(
                            shapes, dtypes, ranges, strict=False
                        )
                    ]
                    preprocess = getattr(golden, "get_input", None)
                    if preprocess is not None:
                        kwargs = {"case_name": str(case.get("note", "")), "case_idx": cid}
                        try:
                            processed = preprocess(*inputs_cpu, **case.get("attrs", {}), **kwargs)
                            if isinstance(processed, (tuple, list)):
                                inputs_cpu = list(processed)
                        except (TypeError, ValueError, RuntimeError):
                            pass
                    expected = call_operator(
                        reference,
                        clone_value(inputs_cpu),
                        clone_value(case.get("attrs", {})),
                    )
                    actual = call_operator(
                        candidate,
                        clone_value(move_value(inputs_cpu, device)),
                        clone_value(case.get("attrs", {})),
                    )
                    torch.npu.synchronize(device)
                    compare_contract(move_to_cpu(actual), expected, task_dir)
                    totals["pass"] += 1
                except Exception as exc:
                    totals["fail"] += 1
                    if len(failures) < 80:
                        failures.append(
                            (key, type(exc).__name__, str(exc).replace("\n", " ")[:350])
                        )
            print(f"completed {level}/{name}", flush=True)
    print("totals", totals)
    for row in failures:
        print("FAIL\t" + "\t".join(row))
    return 0 if totals["fail"] == 0 else 1

if __name__ == "__main__":
    raise SystemExit(main())

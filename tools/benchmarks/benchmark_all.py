"""Run a synchronized representative benchmark for all official CANNBench levels."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import math
import time
from pathlib import Path
from typing import Any

import torch
import yaml

TASK_ROOT = Path(__file__).parents[2] / "tasks"
PACKAGE_NAME = "kernel"
DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "bool": torch.bool,
}


def estimate_elements(shape: Any) -> int:
    """Estimate the number of tensor elements represented by a shape tree."""

    if shape is None or not shape:
        return 0
    if isinstance(shape, list) and isinstance(shape[0], list):
        return sum(estimate_elements(item) for item in shape)
    return math.prod(int(item) for item in shape)


def load_golden(task_dir: Path, prefix: str = "benchmark") -> Any:
    """Load one task's independent reference module."""

    spec = importlib.util.spec_from_file_location(
        f"{prefix}_golden_{task_dir.parent.name}_{task_dir.name}",
        task_dir / "golden.py",
    )
    if spec is None or spec.loader is None:
        raise ImportError(task_dir / "golden.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clone_value(value: Any) -> Any:
    """Clone nested tensors so in-place operators do not contaminate a case."""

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
    """Move nested tensor inputs to a target device."""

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
    """Move nested tensor outputs back to CPU for comparison."""

    if isinstance(value, torch.Tensor):
        return value.cpu()
    if isinstance(value, list):
        return [move_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_cpu(item) for item in value)
    if isinstance(value, dict):
        return {key: move_to_cpu(item) for key, item in value.items()}
    return value


def synchronize(device: torch.device) -> None:
    """Synchronize an NPU before reading or stopping a timer."""
    if device.type == "npu":
        torch.npu.synchronize(device)


def tensor_from_case(
    shape: list[int] | list[list[int]] | None,
    dtype_name: str | list[str] | None,
    value_range: list[float | int | str] | list[list[float | int | str]] | None,
    device: torch.device,
    generator: torch.Generator,
) -> torch.Tensor | list[torch.Tensor] | None:
    if shape is None:
        return None
    if shape and not all(isinstance(dim, int) for dim in shape):
        nested_shapes = shape
        nested_dtypes = dtype_name if isinstance(dtype_name, list) else []
        nested_ranges = value_range if isinstance(value_range, list) else []
        return [
            tensor_from_case(
                nested_shape,
                nested_dtypes[index] if index < len(nested_dtypes) else dtype_name,
                nested_ranges[index] if index < len(nested_ranges) else value_range,
                device,
                generator,
            )
            for index, nested_shape in enumerate(nested_shapes)
        ]
    if isinstance(dtype_name, list):
        if len(dtype_name) != 1:
            raise ValueError(f"dtype list does not match tensor shape: {dtype_name}")
        dtype_name = dtype_name[0]
    if not isinstance(dtype_name, str):
        raise ValueError(f"missing dtype for shape {shape}")
    dtype = DTYPES[dtype_name]
    if not all(isinstance(dim, int) and dim >= 0 for dim in shape):
        return None
    if dtype == torch.bool:
        return (torch.rand(shape, generator=generator) > 0.5).to(device)
    if value_range and value_range[0] == "unique":
        if len(value_range) != 3:
            raise ValueError(f"unique range must be [unique, low, high]: {value_range}")
        low, high = int(value_range[1]), int(value_range[2])
        available = high - low + 1
        requested = torch.Size(shape).numel()
        if requested > available:
            raise ValueError(
                f"unique range is smaller than the shape: {shape}, {value_range}"
            )
        indices = torch.randperm(available, generator=generator)[:requested] + low
        return indices.to(dtype=dtype, device=device).reshape(shape)
    low, high = value_range or (-1.0, 1.0)
    if isinstance(low, str) or isinstance(high, str):
        if {str(low).lower(), str(high).lower()} == {"false", "true"}:
            return (torch.rand(shape, generator=generator) > 0.5).to(device)
        special_values = {
            "nan": float("nan"),
            "inf": float("inf"),
            "+inf": float("inf"),
            "-inf": -float("inf"),
        }
        try:
            low = special_values.get(str(low).lower(), float(low))
            high = special_values.get(str(high).lower(), float(high))
        except ValueError as error:
            raise ValueError(f"unsupported value range: {value_range}") from error
        if math.isnan(low) and math.isnan(high):
            return torch.full(shape, float("nan"), dtype=dtype, device=device)
        if math.isinf(low) and math.isinf(high):
            finite = torch.rand(shape, dtype=torch.float32, generator=generator)
            values = torch.where(finite < 0.5, torch.tensor(low), torch.tensor(high))
            return values.to(dtype=dtype, device=device)
    if dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        return torch.randint(
            int(low),
            max(int(low) + 1, int(high) + 1),
            shape,
            dtype=dtype,
            generator=generator,
        ).to(device)
    return (
        torch.rand(shape, dtype=dtype, generator=generator) * (high - low) + low
    ).to(device)


def load_case(
    task_dir: Path, device: torch.device, generator: torch.Generator
) -> tuple[Any, int]:
    case_file = task_dir / "cases.yaml"
    payload = yaml.safe_load(case_file.read_text())
    cases = payload["cases"]
    case = cases[0]
    shape = case.get("input_shape", [])
    dtypes = case.get("dtype", [])
    ranges = case.get("value_range", [])
    if shape and isinstance(shape[0], int):
        shape = [shape]
    if ranges and isinstance(ranges[0], int | float):
        ranges = [ranges] * len(shape)
    inputs = [
        tensor_from_case(item_shape, dtype, item_range, device, generator)
        for item_shape, dtype, item_range in zip(shape, dtypes, ranges, strict=False)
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
    elements = sum(item.numel() for item in inputs if isinstance(item, torch.Tensor))
    return (inputs, case.get("attrs", {})), elements


def call_operator(operator: Any, inputs: list[Any], attrs: dict[str, Any]) -> Any:
    if operator.__name__ == "scatter" and len(inputs) >= 3:
        return operator(
            inputs[0],
            **attrs,
            indices=inputs[1],
            updates=inputs[2],
        )
    if operator.__name__ == "lstm" and len(inputs) >= 5:
        optional_inputs = {
            "bias_ih": inputs[3],
            "bias_hh": inputs[4],
        }
        if len(inputs) > 5 and inputs[5] is not None:
            optional_inputs["weight_hr"] = inputs[5]
        if len(inputs) > 6 and inputs[6] is not None:
            optional_inputs["h0"] = inputs[6]
        if len(inputs) > 7 and inputs[7] is not None:
            optional_inputs["c0"] = inputs[7]
        return operator(inputs[0], inputs[1], inputs[2], **attrs, **optional_inputs)
    if operator.__name__ == "flash_attention_score_grad_enhance" and len(inputs) >= 4:
        optional_names = (
            "pse",
            "padding_mask",
            "atten_mask",
            "softmax_max",
            "softmax_sum",
            "softmax_in",
            "attention_in",
            "sink_tensor",
            "query_rope",
            "key_rope",
        )
        optional_inputs = {
            name: inputs[index + 4]
            for index, name in enumerate(optional_names)
            if index + 4 < len(inputs) and inputs[index + 4] is not None
        }
        return operator(
            inputs[0], inputs[1], inputs[2], inputs[3], **attrs, **optional_inputs
        )
    signature = inspect.signature(operator)
    accepted = {
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return operator(*inputs, **attrs)
    filtered_attrs = {name: value for name, value in attrs.items() if name in accepted}
    return operator(*inputs, **filtered_attrs)


def measure(
    operation: Any, device: torch.device, warmup: int, iterations: int
) -> float:
    for _ in range(warmup):
        operation()
    synchronize(device)
    start = time.perf_counter()
    for _ in range(iterations):
        operation()
    synchronize(device)
    return (time.perf_counter() - start) * 1e6 / iterations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--backend",
        choices=["reference", "ascendc", "tilelang", "triton"],
        default="reference",
        help="backend package to benchmark",
    )
    parser.add_argument("--operator", help="benchmark one operator instead of all operators")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-elements", type=int, default=50_000_000)
    parser.add_argument(
        "--levels",
        nargs="+",
        default=["level1", "level2", "level3", "level4", "level5"],
    )
    arguments = parser.parse_args()
    levels = arguments.levels
    if arguments.operator:
        from tools.workflow_config import operator_level

        levels = [operator_level(arguments.operator)]
    device = torch.device(arguments.device)
    generator = torch.Generator(device="cpu").manual_seed(20261227)
    package_name = (
        PACKAGE_NAME
        if arguments.backend == "reference"
        else f"{PACKAGE_NAME}.{arguments.backend}"
    )
    package = importlib.import_module(package_name)
    for level_name in levels:
        level_dir = TASK_ROOT / level_name
        for task_dir in sorted(path for path in level_dir.iterdir() if path.is_dir()):
            if arguments.operator and task_dir.name != arguments.operator:
                continue
            try:
                (inputs, attrs), elements = load_case(task_dir, device, generator)
                if elements > arguments.max_elements:
                    print(f"{level_name}/{task_dir.name}\tSKIP\t{elements} elements")
                    continue
                operator = getattr(package, task_dir.name)
                latency = measure(
                    lambda op=operator, values=inputs, attributes=attrs: call_operator(
                        op, values, attributes
                    ),
                    device,
                    arguments.warmup,
                    arguments.iterations,
                )
                print(f"{level_name}/{task_dir.name}\t{latency:.3f} us")
            except Exception as error:  # noqa: BLE001
                print(
                    f"{level_name}/{task_dir.name}\tERROR\t"
                    f"{type(error).__name__}: {error}"
                )


if __name__ == "__main__":
    main()

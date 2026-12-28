"""Compare raw PyTorch, torch_npu, Ascend C, TileLang and Triton routes."""

from __future__ import annotations

import argparse
import importlib
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch

from kernelbench.cann_bench.torch.elementwise import exp as exp_raw
from kernelbench.cann_bench.torch.elementwise import swi_glu_raw
from kernelbench.cann_bench.torch.reductions import (
    dynamic_quant as dynamic_quant_raw,
    rms_norm as rms_norm_raw,
)
from kernelbench.cann_bench.torch.reductions import softmax as softmax_raw

TensorOperation = Callable[[torch.Tensor], torch.Tensor]
OperatorName = Literal["dynamic_quant", "exp", "swi_glu", "rms_norm", "softmax"]


@dataclass(frozen=True)
class Route:
    """One backend route and its availability probe."""

    name: str
    module_name: str | None


ROUTES = (
    Route("raw_pytorch", None),
    Route(
        "torch_npu",
        "kernelbench.cann_bench.torch_npu",
    ),
    Route(
        "ascendc", "kernelbench.cann_bench.ascendc"
    ),
    Route(
        "tilelang",
        "kernelbench.cann_bench.tilelang",
    ),
    Route(
        "triton_ascend",
        "kernelbench.cann_bench.triton",
    ),
)


def synchronize(device: torch.device) -> None:
    """Synchronize an NPU before reading a timer or a result."""
    if device.type == "npu":
        torch.npu.synchronize(device)


def configure_triton_compiler() -> None:
    """Use the C++20 compiler mode required by the bundled Torch headers."""
    wrapper = Path(tempfile.gettempdir()) / "kernelbench-cxx20"
    if not wrapper.exists():
        wrapper.write_text(
            "#!/usr/bin/env bash\n"
            "arguments=()\n"
            "for argument in \"$@\"; do\n"
            "  if [ \"$argument\" = \"-std=c++17\" ]; then\n"
            "    arguments+=(\"-std=c++20\")\n"
            "  else\n"
            "    arguments+=(\"$argument\")\n"
            "  fi\n"
            "done\n"
            "exec /usr/bin/g++ \"${arguments[@]}\"\n",
            encoding="utf-8",
        )
        wrapper.chmod(0o755)
    os.environ.setdefault("CC", str(wrapper))


def _load_operation(
    route: Route,
    operator_name: OperatorName,
    device: torch.device,
    weight: torch.Tensor | None,
) -> tuple[TensorOperation | None, str]:
    if route.module_name is None:
        if operator_name == "exp":
            return (
                lambda input: exp_raw(input, base=2.0, scale=0.75, shift=0.25),
                "available",
            )
        if operator_name == "dynamic_quant":
            return dynamic_quant_raw, "available"
        if operator_name == "swi_glu":
            return swi_glu_raw, "available"
        if operator_name == "softmax":
            return softmax_raw, "available"
        if weight is None:
            raise ValueError("RMSNorm benchmark requires a weight tensor")
        return lambda input: rms_norm_raw(input, weight), "available"

    try:
        module = importlib.import_module(route.module_name)
        if not module.is_available(device):
            return None, "backend or NPU unavailable"
        if operator_name == "exp":
            return (
                lambda input: module.exp(input, base=2.0, scale=0.75, shift=0.25),
                "available",
            )
        if operator_name == "dynamic_quant":
            return module.dynamic_quant, "available"
        if operator_name == "swi_glu":
            return module.swi_glu, "available"
        if operator_name == "softmax":
            return module.softmax, "available"
        if weight is None:
            raise ValueError("RMSNorm benchmark requires a weight tensor")
        return lambda input: module.rms_norm(input, weight), "available"
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as error:
        return None, f"unavailable: {error}"


def _relative_error(
    actual: torch.Tensor | tuple[torch.Tensor, ...],
    expected: torch.Tensor | tuple[torch.Tensor, ...],
) -> tuple[float, float]:
    if isinstance(expected, (tuple, list)):
        if not isinstance(actual, (tuple, list)) or len(actual) != len(expected):
            raise ValueError("backend output structure differs from the reference")
        errors = [_relative_error(got, want) for got, want in zip(actual, expected)]
        return max(error[0] for error in errors), max(error[1] for error in errors)
    actual_values = actual.float()
    expected_values = expected.float()
    absolute_error = (actual_values - expected_values).abs()
    denominator = expected_values.abs().clamp_min(1e-12)
    return float(absolute_error.max()), float((absolute_error / denominator).max())


def _measure(
    operation: TensorOperation,
    input_values: torch.Tensor,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> float:
    for _ in range(warmup):
        operation(input_values)
    synchronize(device)
    start_time = time.perf_counter()
    for _ in range(iterations):
        operation(input_values)
    synchronize(device)
    return (time.perf_counter() - start_time) * 1000 / iterations


def benchmark_route(
    route: Route,
    operator_name: OperatorName,
    input_values: torch.Tensor,
    device: torch.device,
    warmup: int,
    iterations: int,
    reference_latency: float | None,
    weight: torch.Tensor | None,
) -> float | None:
    operation, status = _load_operation(route, operator_name, device, weight)
    if operation is None:
        print(f"{route.name}\t{status}")
        return None
    try:
        if operator_name == "dynamic_quant":
            expected = dynamic_quant_raw(input_values)
        elif operator_name == "exp":
            expected = exp_raw(input_values, base=2.0, scale=0.75, shift=0.25)
        elif operator_name == "swi_glu":
            expected = swi_glu_raw(input_values)
        else:
            if operator_name == "rms_norm":
                if weight is None:
                    raise ValueError("RMSNorm benchmark requires a weight tensor")
                expected = rms_norm_raw(input_values, weight)
            else:
                expected = softmax_raw(input_values)
        actual = operation(input_values)
        synchronize(device)
        max_abs, max_rel = _relative_error(actual, expected)
        latency = _measure(operation, input_values, device, warmup, iterations)
    except (AttributeError, ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"{route.name}\tunavailable during execution: {error}")
        return None
    speedup = ""
    if reference_latency is not None:
        speedup = f"\tspeedup_vs_raw={reference_latency / latency:.3f}x"
    print(
        f"{route.name}\t{latency:.3f} ms\tmax_abs={max_abs:.3e}"
        f"\tmax_rel={max_rel:.3e}{speedup}"
    )
    return latency


def main() -> None:
    """Run a synchronized five-route level 1 benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--operator",
        choices=("dynamic_quant", "exp", "swi_glu", "rms_norm", "softmax"),
        default="exp",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="float16"
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--routes",
        nargs="+",
        choices=tuple(route.name for route in ROUTES),
        default=None,
        help="optional route subset, preserving the declared order",
    )
    arguments = parser.parse_args()
    if arguments.rows <= 0 or arguments.width <= 0:
        raise SystemExit("--rows and --width must be positive")
    if arguments.operator == "swi_glu" and arguments.width % 2:
        raise SystemExit("--width must be even for swi_glu")
    device = torch.device(arguments.device)
    dtype = getattr(torch, arguments.dtype)
    generator = torch.Generator(device="cpu").manual_seed(2026)
    cpu_input_values = torch.randn(
        (arguments.rows, arguments.width),
        dtype=dtype,
        generator=generator,
    )
    input_values = cpu_input_values.to(device)
    weight = (
        torch.ones(arguments.width, dtype=dtype, device=device)
        if arguments.operator == "rms_norm"
        else None
    )
    print(
        f"operator={arguments.operator} device={device} "
        f"shape={tuple(input_values.shape)} "
        f"dtype={arguments.dtype}"
    )
    raw_latency: float | None = None
    routes = (
        ROUTES
        if arguments.routes is None
        else tuple(route for route in ROUTES if route.name in arguments.routes)
    )
    if any(route.name == "triton_ascend" for route in routes):
        configure_triton_compiler()
    for route in routes:
        latency = benchmark_route(
            route,
            arguments.operator,
            input_values,
            device,
            arguments.warmup,
            arguments.iterations,
            raw_latency if route.name != "raw_pytorch" else None,
            weight,
        )
        if route.name == "raw_pytorch":
            raw_latency = latency


if __name__ == "__main__":
    main()

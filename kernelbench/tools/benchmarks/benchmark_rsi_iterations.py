"""Compare level 1 baseline and optimized operator routes."""

import argparse
import time
from collections.abc import Callable

import torch

from kernelbench import cann_bench
from kernelbench.cann_bench.torch.elementwise import (
    swi_glu_raw,
)

BenchmarkResult = torch.Tensor


def synchronize(device: torch.device) -> None:
    """Synchronize an NPU before reading a timing sample."""
    if device.type == "npu":
        torch.npu.synchronize(device)


def measure_latency(
    operation: Callable[[], BenchmarkResult],
    device: torch.device,
    warmup: int,
    iterations: int,
) -> float:
    """Measure average latency after a separate warmup phase."""
    for _ in range(warmup):
        operation()
    synchronize(device)
    start_time = time.perf_counter()
    for _ in range(iterations):
        operation()
    synchronize(device)
    return (time.perf_counter() - start_time) * 1000 / iterations


def benchmark_cases(
    device: torch.device,
) -> list[tuple[str, Callable[[], BenchmarkResult]]]:
    """Build the two level 1 operators and their baseline or optimized routes."""
    generator = torch.Generator(device="cpu").manual_seed(2026)
    input_values = torch.randn(
        (1024, 2048), dtype=torch.float16, generator=generator, device=device
    )
    gate_input = torch.randn(
        (1024, 4096), dtype=torch.float16, generator=generator, device=device
    )
    return [
        ("exp_baseline", lambda: cann_bench.exp(input_values, base=2.0)),
        ("exp_current", lambda: cann_bench.exp(input_values, base=2.0)),
        ("swi_glu_baseline", lambda: swi_glu_raw(gate_input)),
        ("swi_glu_current", lambda: cann_bench.swi_glu(gate_input)),
    ]


def main() -> None:
    """Run level 1 route comparisons for a selected device."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    arguments = parser.parse_args()
    device = torch.device(arguments.device)
    for name, operation in benchmark_cases(device):
        latency = measure_latency(
            operation, device, arguments.warmup, arguments.iterations
        )
        print(f"{name}\t{latency:.3f} ms")


if __name__ == "__main__":
    main()

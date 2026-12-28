"""Small-shape latency smoke benchmark for the level 1 and level 2 baseline."""

import argparse
import time
from collections.abc import Callable

import torch

from kernelbench import cann_bench

BenchmarkResult = torch.Tensor | tuple[torch.Tensor, ...]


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
    """Return the average execution time in milliseconds."""
    for _ in range(warmup):
        operation()
    synchronize(device)
    start_time = time.perf_counter()
    for _ in range(iterations):
        operation()
    synchronize(device)
    return (time.perf_counter() - start_time) * 1000 / iterations


def build_cases(
    device: torch.device,
) -> list[tuple[str, Callable[[], BenchmarkResult]]]:
    """Build representative calls for every exported operator."""
    generator = torch.Generator(device="cpu").manual_seed(2026)

    def random_values(
        shape: tuple[int, ...], dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        return torch.randn(shape, dtype=dtype, generator=generator, device=device)

    input_values = random_values((32, 64))
    image = random_values((1, 3, 16, 16))
    grid = torch.zeros((1, 2, 2, 2, 3), device=device)
    index = torch.randint(0, 64, (32, 64), generator=generator, device=device)
    segment_ids = torch.arange(32, device=device, dtype=torch.int32) % 8
    query = random_values((1, 4, 8, 16))
    cosine = random_values((4, 8))
    sine = random_values((4, 8))
    scatter_indices = torch.arange(64, device=device).reshape(32, 2) % 4
    scatter_updates = random_values((32, 2))
    return [
        ("exp", lambda: cann_bench.exp(input_values, base=2.0)),
        (
            "swi_glu",
            lambda: cann_bench.swi_glu(torch.cat((input_values, input_values), -1)),
        ),
        (
            "apply_rotary_pos_emb",
            lambda: cann_bench.apply_rotary_pos_emb(query, query, cosine, sine),
        ),
        ("arg_max", lambda: cann_bench.arg_max(input_values, -1)),
        (
            "cross_entropy_loss",
            lambda: cann_bench.cross_entropy_loss(input_values, index[:, 0] % 64),
        ),
        ("cummin", lambda: cann_bench.cummin(input_values, -1)),
        (
            "dynamic_quant",
            lambda: cann_bench.dynamic_quant(input_values.to(torch.float16)),
        ),
        ("gather", lambda: cann_bench.gather(input_values, index, -1)),
        (
            "gcd",
            lambda: cann_bench.gcd(index.to(torch.int32), index.to(torch.int32) + 1),
        ),
        (
            "grid_sampler_3d",
            lambda: cann_bench.grid_sampler_3d(image.unsqueeze(2), grid),
        ),
        (
            "image_resize_normalize",
            lambda: cann_bench.image_resize_normalize(
                image, torch.zeros(3, device=device), torch.ones(3, device=device), 8, 8
            ),
        ),
        (
            "rms_norm",
            lambda: cann_bench.rms_norm(input_values, torch.ones(64, device=device)),
        ),
        (
            "scatter",
            lambda: cann_bench.scatter(
                input_values[:, :4], 1, scatter_indices, scatter_updates
            ),
        ),
        ("softmax", lambda: cann_bench.softmax(input_values, -1)),
        (
            "unsorted_segment_sum",
            lambda: cann_bench.unsorted_segment_sum(input_values, segment_ids, 8),
        ),
    ]


def main() -> None:
    """Run the representative latency benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    arguments = parser.parse_args()
    device = torch.device(arguments.device)
    for name, operation in build_cases(device):
        latency = measure_latency(
            operation, device, arguments.warmup, arguments.iterations
        )
        print(f"{name}\t{latency:.3f} ms")


if __name__ == "__main__":
    main()

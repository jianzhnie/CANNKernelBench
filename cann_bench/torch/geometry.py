"""Geometry and integer level 2 CANNBench operators."""

import torch
import torch.nn.functional as functional

try:
    from ..triton import gcd as triton_gcd
except ImportError:  # pragma: no cover - optional Triton dependency
    triton_gcd = None


def gcd(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Compute the broadcasted greatest common divisor."""
    if x1.device.type == "npu" and triton_gcd is not None:
        try:
            return triton_gcd(x1, x2)
        except (NameError, RuntimeError, ValueError):
            pass
    first_values, second_values = torch.broadcast_tensors(x1, x2)
    dtype = first_values.dtype
    if dtype in (torch.int16, torch.int32):
        compute_dtype = torch.int32 if dtype == torch.int16 else torch.int64
        return torch.gcd(
            first_values.to(compute_dtype), second_values.to(compute_dtype)
        ).to(dtype)

    minimum_value = torch.iinfo(dtype).min
    minimum_mask = (first_values == minimum_value) | (second_values == minimum_value)
    if not torch.any(minimum_mask):
        return torch.gcd(first_values, second_values)
    safe_first_values = torch.where(minimum_mask, 0, first_values)
    safe_second_values = torch.where(minimum_mask, 0, second_values)
    ordinary_values = torch.gcd(safe_first_values, safe_second_values)
    other_values = torch.where(
        first_values == minimum_value, second_values, first_values
    )
    safe_other_values = torch.where(other_values == minimum_value, 0, other_values)
    lowest_bit = torch.bitwise_and(safe_other_values, -safe_other_values)
    boundary_values = torch.where(lowest_bit == 0, minimum_value, lowest_bit)
    return torch.where(minimum_mask, boundary_values, ordinary_values)


def grid_sampler_3d(
    x: torch.Tensor,
    grid: torch.Tensor,
    interpolation_mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> torch.Tensor:
    """Sample a five-dimensional tensor at normalized grid coordinates."""
    return functional.grid_sample(
        x,
        grid,
        mode=interpolation_mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )

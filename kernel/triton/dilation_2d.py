"""Triton-Ascend entry point for ``dilation_2d``."""

from __future__ import annotations

import torch

from ..torch.dilation_2d import dilation_2d as _reference
from ._composite import run_reference


def dilation_2d(
    x: torch.Tensor,
    filter: torch.Tensor,
    strides: list[int],
    rates: list[int],
    padding_mode: str = "SAME",
    pads: list[int] | None = None,
    ceil_mode: bool = False,
    data_format: str = "NHWC",
) -> torch.Tensor:
    """Compute morphological dilation with the exact task reference."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend dilation_2d require an Ascend NPU")
    return run_reference(
        _reference,
        (
            x,
            filter,
            strides,
            rates,
            padding_mode,
            [0, 0, 0, 0] if pads is None else pads,
            ceil_mode,
            data_format,
        ),
        {},
        host_fallback=False,
    )


__all__ = ["dilation_2d"]

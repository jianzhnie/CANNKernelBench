"""Standalone Ascend C implementation of argmax."""

import torch

from ._runtime import compiler_available


def arg_max(input: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """Reduce one dimension with an Ascend C first-max scan."""
    if input.device.type != "npu":
        raise RuntimeError("Ascend C arg_max require an Ascend NPU")
    if input.numel() == 0:
        raise ValueError("arg_max does not accept an empty input")
    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Ascend C arg_max supports float16, bfloat16, and float32")
    if not compiler_available():
        raise RuntimeError("Ascend C arg_max requires bisheng and ASCEND_HOME_PATH")
    moved = input.movedim(normalized_dim, -1).contiguous()
    width = moved.shape[-1]
    rows = moved.numel() // width
    from .runtime import launch_argmax

    result = launch_argmax(moved.float().reshape(rows, width))
    output_shape = moved.shape[:-1]
    if keepdim:
        output_shape = output_shape + (1,)
    return result.reshape(output_shape)


__all__ = ["arg_max"]

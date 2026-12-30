"""Triton-Ascend implementation for ``strided_slice``."""

from ..torch.strided_slice import strided_slice as _reference
from ._composite import run_reference
from ._runtime import (
    TRITON_BLOCK_SIZE,
    strided_slice_last_kernel,
    torch,
    triton,
)


def strided_slice(
    x: torch.Tensor,
    begin: list,
    end: list,
    strides: list,
    begin_mask: int = 0,
    end_mask: int = 0,
    ellipsis_mask: int = 0,
    shrink_axis_mask: int = 0,
    new_axis_mask: int = 0,
) -> torch.Tensor:
    """Run the common positive last-axis slice through Triton."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend strided_slice require an Ascend NPU")
    return run_reference(
        _reference,
        (
            x,
            begin,
            end,
            strides,
            begin_mask,
            end_mask,
            ellipsis_mask,
            shrink_axis_mask,
            new_axis_mask,
        ),
        {},
        host_fallback=True,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim < 1 or len(begin) != x.ndim or len(end) != x.ndim:
        raise ValueError("slice parameters must cover every x dimension")
    if len(strides) != x.ndim:
        raise ValueError("strides must cover every x dimension")
    if ellipsis_mask or shrink_axis_mask or new_axis_mask:
        raise ValueError("only ordinary positive slices are supported")
    for axis in range(x.ndim - 1):
        full_begin = bool(begin_mask & (1 << axis)) or begin[axis] == 0
        full_end = bool(end_mask & (1 << axis)) or end[axis] == x.shape[axis]
        if not (full_begin and full_end and strides[axis] == 1):
            raise ValueError("only the last dimension may be sliced")
    axis = x.ndim - 1
    step = int(strides[axis])
    if step <= 0:
        raise ValueError("the Triton route requires a positive last-axis stride")
    start_arg = None if begin_mask & (1 << axis) else int(begin[axis])
    end_arg = None if end_mask & (1 << axis) else int(end[axis])
    start, stop, step = slice(start_arg, end_arg, step).indices(x.shape[-1])
    output_width = len(range(start, stop, step))
    output_shape = (*x.shape[:-1], output_width)
    output = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    if output.numel() == 0:
        return output
    contiguous = x.contiguous()
    row_count = contiguous.numel() // x.shape[-1]
    strided_slice_last_kernel[(triton.cdiv(output.numel(), TRITON_BLOCK_SIZE),)](
        contiguous,
        output,
        row_count,
        x.shape[-1],
        output_width,
        start,
        step,
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
    )
    return output


__all__ = ["strided_slice"]

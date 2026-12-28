"""Triton-Ascend implementation for ``strided_slice``."""

from ._runtime import (
    MAX_CORE_DIM,
    MAX_GATHER_OUTER_RANK,
    TRITON_BLOCK_SIZE,
    canonical_input,
    is_available,
    triton,
    tl,
    torch,
    math,
    launch_configuration,
    strided_slice_last_kernel,
)


def strided_slice(
    input: torch.Tensor,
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
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend strided_slice require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.ndim < 1 or len(begin) != input.ndim or len(end) != input.ndim:
        raise ValueError("slice parameters must cover every input dimension")
    if len(strides) != input.ndim:
        raise ValueError("strides must cover every input dimension")
    if ellipsis_mask or shrink_axis_mask or new_axis_mask:
        raise ValueError("only ordinary positive slices are supported")
    for axis in range(input.ndim - 1):
        full_begin = bool(begin_mask & (1 << axis)) or begin[axis] == 0
        full_end = bool(end_mask & (1 << axis)) or end[axis] == input.shape[axis]
        if not (full_begin and full_end and strides[axis] == 1):
            raise ValueError("only the last dimension may be sliced")
    axis = input.ndim - 1
    step = int(strides[axis])
    if step <= 0:
        raise ValueError("the Triton route requires a positive last-axis stride")
    start_arg = None if begin_mask & (1 << axis) else int(begin[axis])
    end_arg = None if end_mask & (1 << axis) else int(end[axis])
    start, stop, step = slice(start_arg, end_arg, step).indices(input.shape[-1])
    output_width = len(range(start, stop, step))
    output_shape = (*input.shape[:-1], output_width)
    output = torch.empty(output_shape, dtype=input.dtype, device=input.device)
    if output.numel() == 0:
        return output
    contiguous = input.contiguous()
    row_count = contiguous.numel() // input.shape[-1]
    strided_slice_last_kernel[(triton.cdiv(output.numel(), TRITON_BLOCK_SIZE),)](
        contiguous,
        output,
        row_count,
        input.shape[-1],
        output_width,
        start,
        step,
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
    )
    return output


__all__ = ["strided_slice"]

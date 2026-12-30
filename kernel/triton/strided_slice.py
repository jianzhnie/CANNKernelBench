"""Triton-Ascend implementation for ``strided_slice``."""

from ._runtime import torch


def _build_indices(
    shape: tuple[int, ...],
    begin: list,
    end: list,
    strides: list,
    begin_mask: int,
    end_mask: int,
    ellipsis_mask: int,
    shrink_axis_mask: int,
    new_axis_mask: int,
) -> list:
    """Expand TensorFlow-style masks into native Python indexing objects."""
    ndim = len(shape)
    ellipsis_pos = next(
        (index for index in range(32) if ellipsis_mask & (1 << index)), None
    )
    parameter_count = len(begin)
    new_axis_count = sum(
        bool(new_axis_mask & (1 << index)) for index in range(parameter_count)
    )
    ellipsis_dims = 0
    if ellipsis_pos is not None:
        ellipsis_dims = max(0, ndim - (parameter_count - new_axis_count - 1))

    result: list = []
    input_dim = 0
    parameter = 0
    while input_dim < ndim or parameter < parameter_count:
        if parameter < parameter_count and new_axis_mask & (1 << parameter):
            result.append(None)
            parameter += 1
            continue
        if ellipsis_pos is not None and parameter == ellipsis_pos:
            result.extend([slice(None)] * ellipsis_dims)
            input_dim += ellipsis_dims
            parameter += 1
            continue
        if input_dim < ndim and parameter < parameter_count:
            size = shape[input_dim]
            start = begin[parameter]
            stop = end[parameter] if parameter < len(end) else size
            step = strides[parameter] if parameter < len(strides) else 1
            if start < 0:
                start += size
            if stop < 0:
                stop += size
            if begin_mask & (1 << parameter):
                start = 0 if step > 0 else size - 1
            if end_mask & (1 << parameter):
                stop = size if step > 0 else -1
            if shrink_axis_mask & (1 << parameter):
                result.append(start)
            else:
                result.append(slice(start, stop, step))
            input_dim += 1
            parameter += 1
            continue
        if input_dim < ndim:
            result.append(slice(None))
            input_dim += 1
            continue
        parameter += 1
    return result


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
    """Run TensorFlow-style slicing directly on the NPU tensor."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend strided_slice require an Ascend NPU")
    if not begin or len(begin) != len(end) or len(begin) != len(strides):
        raise ValueError("begin, end and strides must have matching non-zero lengths")
    indices = _build_indices(
        tuple(x.shape),
        begin,
        end,
        strides,
        begin_mask,
        end_mask,
        ellipsis_mask,
        shrink_axis_mask,
        new_axis_mask,
    )
    return x[tuple(indices)].clone()


__all__ = ["strided_slice"]

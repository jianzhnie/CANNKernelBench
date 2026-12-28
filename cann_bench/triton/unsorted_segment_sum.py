"""Triton-Ascend implementation for ``unsorted_segment_sum``."""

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
    unsorted_segment_sum_kernel,
)


def unsorted_segment_sum(
    data: torch.Tensor, segment_ids: torch.Tensor, num_segments: int
) -> torch.Tensor:
    """Run a Triton atomic segment sum for supported numeric dtypes."""
    if data.device.type != "npu":
        raise RuntimeError("Triton-Ascend unsorted segment sum require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if data.ndim < 1 or segment_ids.ndim != 1 or segment_ids.numel() != data.shape[0]:
        raise ValueError("segment_ids must contain one id per leading data row")
    if segment_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("segment_ids must be int32 or int64")
    if num_segments <= 0:
        raise ValueError("num_segments must be positive")
    if data.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.int32):
        raise ValueError("unsupported data dtype for Triton segment sum")
    if bool(torch.any(segment_ids < 0)) or bool(torch.any(segment_ids >= num_segments)):
        raise ValueError("segment_ids must be within num_segments")
    data_values = data.contiguous()
    segment_values = segment_ids.contiguous()
    row_count = data_values.shape[0]
    width = data_values.numel() // row_count
    element_count = data_values.numel()
    accumulate_float32 = data.dtype in (torch.float16, torch.bfloat16)
    output_dtype = torch.float32 if accumulate_float32 else data.dtype
    output = torch.zeros((num_segments, width), dtype=output_dtype, device=data.device)
    unsorted_segment_sum_kernel[(triton.cdiv(element_count, TRITON_BLOCK_SIZE),)](
        data_values.reshape(-1),
        segment_values,
        output.reshape(-1),
        element_count,
        width,
        ACCUMULATE_FLOAT32=accumulate_float32,
        BLOCK_SIZE=TRITON_BLOCK_SIZE,
    )
    return output.reshape((num_segments,) + data.shape[1:]).to(data.dtype)


__all__ = ["unsorted_segment_sum"]

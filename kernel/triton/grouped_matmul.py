"""Native Triton implementation for ``grouped_matmul``."""

import torch

from ._matmul import grouped_matmul_kernel, triton


def grouped_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_list=None,
    split_item: int = 0,
    transpose_weight: bool = False,
) -> list[torch.Tensor]:
    """Run grouped expert matrix multiplication and split outputs as requested."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend grouped_matmul requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 2 or weight.ndim != 3 or group_list is None:
        raise ValueError("x, weight and group_list have incompatible ranks")
    rows, inner = x.shape
    experts = weight.shape[0]
    if transpose_weight:
        columns = weight.shape[1]
        valid_weight = weight.shape[2] == inner
    else:
        columns = weight.shape[2]
        valid_weight = weight.shape[1] == inner
    if not valid_weight or bias is not None and bias.shape != (experts, columns):
        raise ValueError("weight or bias shape is inconsistent with x")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("grouped_matmul supports float16, bfloat16 and float32")
    if weight.dtype != x.dtype or bias is not None and bias.dtype != x.dtype:
        raise ValueError("x, weight and bias must use the same dtype")
    ends = torch.as_tensor(group_list, dtype=torch.int32, device=x.device).reshape(-1)
    if ends.numel() != experts or int(ends[-1].item()) != rows:
        raise ValueError("group_list must have one cumulative end per expert and end at rows")
    if ends.numel() > 1 and bool((ends[1:] < ends[:-1]).any()):
        raise ValueError("group_list must be non-decreasing")
    starts = torch.cat((torch.zeros(1, dtype=torch.int32, device=x.device), ends[:-1]))
    output = torch.empty((rows, columns), dtype=x.dtype, device=x.device)
    block = 128
    grouped_matmul_kernel[(triton.cdiv(output.numel(), block),)](
        x.contiguous(),
        weight.contiguous(),
        bias.contiguous()
        if bias is not None
        else torch.zeros(columns, dtype=x.dtype, device=x.device),
        starts,
        ends,
        output,
        output.numel(),
        rows,
        inner,
        columns,
        HAS_BIAS=bias is not None,
        TRANSPOSE_WEIGHT=transpose_weight,
        EXPERTS=experts,
        BLOCK_SIZE=block,
    )
    if split_item in (0, 1):
        boundaries = [0, *ends.cpu().tolist()]
        return [output[boundaries[index] : boundaries[index + 1]] for index in range(experts)]
    if split_item in (2, 3):
        return [output]
    raise ValueError("split_item must be one of 0, 1, 2 or 3")


__all__ = ["grouped_matmul"]

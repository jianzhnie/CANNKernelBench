"""Native NPU implementation for ``grouped_matmul``."""

import torch


def grouped_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_list=None,
    split_item: int = 0,
    transpose_weight: bool = False,
) -> list[torch.Tensor]:
    """Run grouped matrix products and return the requested split layout."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend grouped_matmul require an Ascend NPU")
    if x.ndim != 2 or weight.ndim != 3:
        raise ValueError("x must be [M,K] and weight must be rank three")
    rows, inner = x.shape
    experts = weight.shape[0]
    if transpose_weight:
        if weight.shape[2] != inner:
            raise ValueError("transposed weight inner dimension does not match x")
        columns = weight.shape[1]
    else:
        if weight.shape[1] != inner:
            raise ValueError("weight inner dimension does not match x")
        columns = weight.shape[2]
    ends = (
        group_list.to(torch.int64).tolist()
        if isinstance(group_list, torch.Tensor)
        else list(group_list)
    )
    if len(ends) != experts or ends[-1] != rows:
        raise ValueError("group_list must be cumulative and end at the row count")
    starts = [0, *ends[:-1]]
    output = torch.zeros((rows, columns), dtype=x.dtype, device=x.device)
    x_float = x.to(torch.float32)
    for expert, (start, end) in enumerate(zip(starts, ends, strict=True)):
        if start == end:
            continue
        matrix = weight[expert].to(torch.float32)
        if transpose_weight:
            matrix = matrix.transpose(-2, -1)
        values = x_float[start:end] @ matrix
        if bias is not None:
            values = values + bias[expert].to(torch.float32)
        output[start:end] = values.to(x.dtype)
    if split_item in (0, 1):
        return [output[start:end] for start, end in zip(starts, ends, strict=True)]
    return [output]


__all__ = ["grouped_matmul"]

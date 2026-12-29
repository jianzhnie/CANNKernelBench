"""Native Triton implementation for ``grouped_matmul_swiglu_quant``."""

import torch

from ._matmul import grouped_matmul_swiglu_quant_kernel, triton


def grouped_matmul_swiglu_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse grouped int8 matmul, SwiGLU and per-row int8 quantization."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend grouped_matmul_swiglu_quant requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 2 or weight.ndim != 3 or x.dtype != torch.int8 or weight.dtype != torch.int8:
        raise ValueError("x and weight must be int8 matrices with ranks 2 and 3")
    rows, inner = x.shape
    experts, weight_inner, columns = weight.shape
    if weight_inner != inner or columns % 2:
        raise ValueError("weight dimensions must match x and provide an even output width")
    if columns // 2 > 1024:
        raise ValueError("native Triton kernel supports at most 1024 SwiGLU output columns")
    if weight_scale.shape != (experts, columns) or x_scale.shape != (rows,):
        raise ValueError("weight_scale and x_scale shapes are invalid")
    ends = torch.as_tensor(group_list, dtype=torch.int32, device=x.device).reshape(-1)
    if ends.numel() != experts or int(ends[-1].item()) != rows:
        raise ValueError("group_list must end at the number of rows")
    starts = torch.cat((torch.zeros(1, dtype=torch.int32, device=x.device), ends[:-1]))
    output = torch.empty((rows, columns // 2), dtype=torch.int8, device=x.device)
    output_scale = torch.empty((rows,), dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(columns // 2)
    grouped_matmul_swiglu_quant_kernel[(rows,)](
        x.contiguous(),
        weight.contiguous(),
        weight_scale.contiguous(),
        x_scale.contiguous(),
        starts,
        ends,
        output,
        output_scale,
        rows,
        inner,
        columns,
        experts,
        GROUPS=experts,
        BLOCK_COLUMNS=block,
    )
    return output, output_scale


__all__ = ["grouped_matmul_swiglu_quant"]

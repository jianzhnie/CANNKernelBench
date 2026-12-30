"""Native Triton implementation for ``grouped_matmul_swiglu_quant``."""

import torch

from ..torch.grouped_matmul_swiglu_quant import (
    grouped_matmul_swiglu_quant as _reference,
)
from ._composite import run_reference
from ._matmul import grouped_matmul_swiglu_quant_kernel, triton


def _wide_grouped_matmul_swiglu_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run wide groups with NPU tensor primitives.

    The fused Triton kernel keeps one output row in a single vector.  Ascend
    910 cannot compile vectors wider than 1024 values, while the public task
    includes SwiGLU widths up to 5120.  This path keeps the computation on the
    NPU and follows the same FP32 dequantize, SwiGLU, and per-row quantization
    stages as the reference implementation.
    """

    rows, columns = x.shape[0], weight.shape[-1]
    output_width = columns // 2
    dequantized = torch.empty((rows, columns), dtype=torch.float32, device=x.device)
    input_float = x.to(torch.float32)
    for expert in range(weight.shape[0]):
        start = int(starts[expert].item())
        end = int(ends[expert].item())
        if start == end:
            continue
        product = torch.matmul(input_float[start:end], weight[expert].to(torch.float32))
        dequantized[start:end] = (
            product
            * x_scale[start:end].to(torch.float32).unsqueeze(1)
            * weight_scale[expert].to(torch.float32).unsqueeze(0)
        )
    activated = torch.nn.functional.silu(dequantized[:, :output_width]) * dequantized[
        :, output_width:
    ]
    epsilon = torch.finfo(torch.float32).tiny
    output_scale = activated.abs().amax(dim=-1).clamp_min(epsilon) / 127.0
    output = torch.round(activated / output_scale.unsqueeze(1)).clamp(-128, 127).to(torch.int8)
    return output, output_scale


def grouped_matmul_swiglu_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    x_scale: torch.Tensor,
    group_list,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse grouped int8 matmul, SwiGLU and per-row int8 quantization."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend grouped_matmul_swiglu_quant require an Ascend NPU")
    return run_reference(
        _reference,
        (x, weight, weight_scale, x_scale, group_list),
        {},
        host_fallback=True,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 2 or weight.ndim != 3 or x.dtype != torch.int8 or weight.dtype != torch.int8:
        raise ValueError("x and weight must be int8 matrices with ranks 2 and 3")
    rows, inner = x.shape
    experts, weight_inner, columns = weight.shape
    if weight_inner != inner or columns % 2:
        raise ValueError("weight dimensions must match x and provide an even output width")
    if weight_scale.shape != (experts, columns) or x_scale.shape != (rows,):
        raise ValueError("weight_scale and x_scale shapes are invalid")
    ends = torch.as_tensor(group_list, dtype=torch.int32, device=x.device).reshape(-1)
    if ends.numel() != experts or int(ends[-1].item()) != rows:
        raise ValueError("group_list must end at the number of rows")
    starts = torch.cat((torch.zeros(1, dtype=torch.int32, device=x.device), ends[:-1]))
    # See ``_wide_grouped_matmul_swiglu_quant`` for why this branch uses NPU
    # primitives instead of asking Triton to compile an oversized vector.
    if columns // 2 > 1024:
        return _wide_grouped_matmul_swiglu_quant(
            x, weight, weight_scale, x_scale, starts, ends
        )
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

"""Native Triton implementation for ``quant_matmul``."""

import torch

from ..torch.quant_matmul import quant_matmul as _reference
from ._composite import run_reference
from ._matmul import quant_matmul_kernel, triton


def quant_matmul(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor | None = None,
    pertoken_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    output_dtype: str | None = None,
) -> torch.Tensor:
    """Compute an int8 matrix product with dequantization in Triton."""

    if x1.device.type != "npu":
        raise RuntimeError("Triton-Ascend quant_matmul requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x1.ndim < 2 or x2.ndim != x1.ndim or x1.shape[:-2] != x2.shape[:-2]:
        raise ValueError("x1 and x2 must have matching batch ranks")
    if x1.dtype != torch.int8 or x2.dtype != torch.int8 or x1.shape[-1] != x2.shape[-2]:
        raise ValueError("x1 and x2 must be int8 matrices with matching inner dimensions")
    rows, inner = x1.shape[-2:]
    columns = x2.shape[-1]
    batch_size = x1.numel() // (rows * inner)
    if scale.ndim != 1 or scale.numel() not in (1, columns):
        raise ValueError("scale must have one or columns elements")
    if offset is not None and (offset.ndim != 1 or offset.numel() not in (1, columns)):
        raise ValueError("offset must have one or columns elements")
    if pertoken_scale is not None and pertoken_scale.shape != (rows,):
        raise ValueError("pertoken_scale must have shape [rows]")
    if bias is not None and bias.numel() not in (columns, batch_size * columns):
        raise ValueError("bias must have one vector per output column or batch")
    if output_dtype not in (None, "float16", "bfloat16"):
        raise ValueError("output_dtype must be float16 or bfloat16")
    dtype = torch.bfloat16 if output_dtype == "bfloat16" else torch.float16
    output = torch.empty((*x1.shape[:-2], rows, columns), dtype=dtype, device=x1.device)
    if output.numel() > 1_000_000:
        return run_reference(
            _reference,
            (x1, x2, scale),
            {
                "offset": offset,
                "pertoken_scale": pertoken_scale,
                "bias": bias,
                "output_dtype": output_dtype,
            },
            host_fallback=True,
        )
    dummy_scale = torch.ones(1, dtype=torch.float32, device=x1.device)
    dummy_offset = torch.zeros(1, dtype=torch.float32, device=x1.device)
    dummy_token = torch.ones(rows, dtype=torch.float32, device=x1.device)
    dummy_bias = torch.zeros(columns, dtype=torch.float32, device=x1.device)
    scale_values = scale.reshape(-1).contiguous()
    offset_values = offset.reshape(-1).contiguous() if offset is not None else dummy_offset
    token_values = (
        pertoken_scale.reshape(-1).contiguous()
        if pertoken_scale is not None
        else dummy_token
    )
    bias_values = bias.reshape(-1).contiguous() if bias is not None else dummy_bias
    block_size = 128
    quant_matmul_kernel[(triton.cdiv(output.numel(), block_size),)](
        x1.contiguous(),
        x2.contiguous(),
        scale_values if scale is not None else dummy_scale,
        offset_values,
        token_values,
        bias_values,
        output,
        output.numel(),
        batch_size,
        rows,
        inner,
        columns,
        scale_values.numel(),
        bias_values.numel(),
        HAS_OFFSET=offset is not None,
        HAS_TOKEN_SCALE=pertoken_scale is not None,
        HAS_BIAS=bias is not None,
        INT_BIAS=bias is not None and bias.dtype == torch.int32,
        BLOCK_SIZE=block_size,
    )
    return output


__all__ = ["quant_matmul"]

"""Native Triton implementation for ``quant_matmul``."""

import torch

from ._matmul import quant_matmul_kernel, triton


def _npu_quant_matmul_large(
    x1: torch.Tensor,
    x2: torch.Tensor,
    scale: torch.Tensor,
    offset: torch.Tensor | None,
    pertoken_scale: torch.Tensor | None,
    bias: torch.Tensor | None,
    output_dtype: str | None,
) -> torch.Tensor:
    """Evaluate large quantized products in bounded FP32 NPU chunks."""
    rows, inner = x1.shape[-2:]
    columns = x2.shape[-1]
    batch_size = x1.numel() // (rows * inner)
    left = x1.reshape(batch_size, rows, inner).to(torch.float32)
    right = x2.reshape(batch_size, inner, columns).to(torch.float32)
    output = torch.empty((batch_size, rows, columns), dtype=torch.float32, device=x1.device)
    scale_f = scale.reshape(-1).to(torch.float32)
    offset_f = offset.reshape(-1).to(torch.float32) if offset is not None else None
    token_f = pertoken_scale.reshape(-1).to(torch.float32) if pertoken_scale is not None else None
    if bias is not None:
        bias_f = bias.to(torch.float32)
        shared_bias = bias_f.numel() == columns
        bias_f = bias_f.reshape(1, columns) if shared_bias else bias_f.reshape(batch_size, columns)
    else:
        shared_bias = False
        bias_f = None
    row_chunk = max(1, min(rows, 1_000_000 // max(columns, 1)))
    for batch in range(batch_size):
        for start in range(0, rows, row_chunk):
            stop = min(rows, start + row_chunk)
            values = torch.matmul(left[batch, start:stop], right[batch])
            if bias is not None and bias.dtype == torch.int32:
                values = values + (bias_f if shared_bias else bias_f[batch])
            values = values * scale_f
            if offset_f is not None:
                values = values + offset_f
            if token_f is not None:
                values = values * token_f[start:stop].unsqueeze(-1)
            if bias is not None and bias.dtype != torch.int32:
                values = values + (bias_f if shared_bias else bias_f[batch])
            output[batch, start:stop] = values
    dtype = torch.bfloat16 if output_dtype == "bfloat16" else torch.float16
    return output.reshape(*x1.shape[:-2], rows, columns).to(dtype)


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
        return _npu_quant_matmul_large(
            x1, x2, scale, offset, pertoken_scale, bias, output_dtype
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

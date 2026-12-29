"""Native Triton implementation for ``q4_0_dequant_matmul``."""

import torch

from ._matmul import q4_0_dequant_matmul_kernel, triton


def q4_0_dequant_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    out_features: int,
    in_features: int,
    block_size: int = 32,
    quant_type: str = "q4_0",
) -> torch.Tensor:
    """Decode GGUF Q4_0 blocks and multiply them without materializing weights."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend q4_0_dequant_matmul requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if quant_type != "q4_0" or block_size != 32:
        raise ValueError("only q4_0 with block_size=32 is supported")
    if x.ndim < 1 or x.shape[-1] != in_features or in_features % 32:
        raise ValueError("x last dimension must equal a multiple of 32 in_features")
    if qweight.dtype != torch.uint8 or qweight.numel() != out_features * in_features // 2:
        raise ValueError("qweight must contain packed uint8 values for every output row")
    if scales.dtype != torch.float16 or tuple(scales.shape) != (out_features, in_features // 32):
        raise ValueError("scales must be float16 with shape [out_features, in_features / 32]")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("x must be float16, bfloat16 or float32")
    rows = x.numel() // in_features
    output = torch.empty((*x.shape[:-1], out_features), dtype=x.dtype, device=x.device)
    block = 128
    q4_0_dequant_matmul_kernel[(triton.cdiv(output.numel(), block),)](
        x.contiguous(),
        qweight.reshape(-1).contiguous(),
        scales.contiguous(),
        output,
        output.numel(),
        rows,
        in_features,
        out_features,
        BLOCK_SIZE=block,
    )
    return output


__all__ = ["q4_0_dequant_matmul"]

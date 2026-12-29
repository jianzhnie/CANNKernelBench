"""Native Triton implementation for ``categorical_embedding_bag``."""

import torch

from ._native_fused import categorical_embedding_bag_kernel, triton


def categorical_embedding_bag(
    indices: torch.Tensor,
    embedding_table: torch.Tensor,
    bias: torch.Tensor | None = None,
    mean_pool: bool = False,
    padding_idx: int = -1,
) -> torch.Tensor:
    """Pool categorical embedding bags with one Triton program per output tile."""

    if indices.device.type != "npu":
        raise RuntimeError("Triton-Ascend categorical_embedding_bag requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if indices.ndim != 3 or embedding_table.ndim != 2:
        raise ValueError("indices must be [B,F,K] and embedding_table must be [V,D]")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must be int32 or int64")
    batch, features, bag = indices.shape
    vocabulary, dimension = embedding_table.shape
    if bias is not None and bias.shape != (features, dimension):
        raise ValueError("bias must have shape [F,D]")
    if bias is not None and bias.dtype != embedding_table.dtype:
        raise ValueError("bias must match embedding_table dtype")
    if embedding_table.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("embedding_table must be floating point")
    output = torch.empty(
        (batch, features, dimension), dtype=embedding_table.dtype, device=indices.device
    )
    total = output.numel()
    block_size = min(1024, triton.next_power_of_2(max(1, dimension)))
    categorical_embedding_bag_kernel[(triton.cdiv(total, block_size),)](
        indices.contiguous(),
        embedding_table.contiguous(),
        bias.contiguous() if bias is not None else embedding_table,
        output,
        batch,
        features,
        bag,
        dimension,
        vocabulary,
        padding_idx,
        MEAN_POOL=mean_pool,
        HAS_BIAS=bias is not None,
        BAG_SIZE=bag,
        BLOCK_SIZE=block_size,
    )
    return output


__all__ = ["categorical_embedding_bag"]

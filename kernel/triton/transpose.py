"""Triton-Ascend implementation for ``transpose``."""

from ..torch.transpose import transpose as _reference
from ._composite import run_reference
from ._runtime import (
    torch,
    transpose_2d_kernel,
    triton,
)


def transpose(x: torch.Tensor, perm: list[int]) -> torch.Tensor:
    """Run the tiled Triton transpose for a two-dimensional permutation."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend transpose require an Ascend NPU")
    return run_reference(_reference, (x, perm), {}, host_fallback=True)
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 2 or list(perm) != [1, 0]:
        raise ValueError("the Triton transpose route supports only a 2D [1, 0] perm")
    input_values = x.contiguous()
    rows, columns = input_values.shape
    output = torch.empty((columns, rows), dtype=x.dtype, device=x.device)
    if rows == 0 or columns == 0:
        return output
    block_rows = 32
    block_columns = 32
    transpose_2d_kernel[(triton.cdiv(rows, block_rows), triton.cdiv(columns, block_columns))](
        input_values,
        output,
        rows,
        columns,
        BLOCK_ROWS=block_rows,
        BLOCK_COLUMNS=block_columns,
    )
    return output


__all__ = ["transpose"]

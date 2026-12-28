"""Triton-Ascend implementation for ``transpose``."""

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
    transpose_2d_kernel,
)


def transpose(input: torch.Tensor, perm: list[int]) -> torch.Tensor:
    """Run the tiled Triton transpose for a two-dimensional permutation."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend transpose require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.ndim != 2 or list(perm) != [1, 0]:
        raise ValueError("the Triton transpose route supports only a 2D [1, 0] perm")
    input_values = input.contiguous()
    rows, columns = input_values.shape
    output = torch.empty((columns, rows), dtype=input.dtype, device=input.device)
    block_rows = 32
    block_columns = 32
    transpose_2d_kernel[
        (triton.cdiv(rows, block_rows), triton.cdiv(columns, block_columns))
    ](
        input_values,
        output,
        rows,
        columns,
        BLOCK_ROWS=block_rows,
        BLOCK_COLUMNS=block_columns,
    )
    return output


__all__ = ["transpose"]

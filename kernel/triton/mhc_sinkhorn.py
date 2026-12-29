"""Native Triton implementation for ``mhc_sinkhorn``."""

from __future__ import annotations

import torch

from ._mhc import mhc_sinkhorn_kernel, triton


def mhc_sinkhorn(comb: torch.Tensor, iter_step: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Project small square matrices to the doubly-stochastic manifold."""

    if comb.device.type != "npu":
        raise RuntimeError("Triton-Ascend mhc_sinkhorn requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if comb.ndim != 3 or comb.shape[1] != comb.shape[2]:
        raise ValueError("comb must have shape [batch, n, n]")
    batch_size, matrix_size, _ = comb.shape
    if batch_size <= 0 or matrix_size <= 0 or matrix_size > 32:
        raise ValueError("batch and matrix dimensions are outside supported range")
    if not isinstance(iter_step, int) or iter_step < 1 or iter_step > 1000:
        raise ValueError("iter_step must be an integer in [1, 1000]")
    if not 0.0 <= float(eps) < 1.0:
        raise ValueError("eps must be in [0, 1)")
    if comb.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("mhc_sinkhorn supports float16, bfloat16 and float32")
    output = torch.empty_like(comb)
    mhc_sinkhorn_kernel[(batch_size,)](
        comb.contiguous(),
        output,
        batch_size,
        matrix_size,
        iter_step,
        float(eps),
        BLOCK_N=triton.next_power_of_2(matrix_size),
    )
    return output


__all__ = ["mhc_sinkhorn"]

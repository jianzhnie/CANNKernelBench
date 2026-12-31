"""Triton-Ascend entry point for ``mhc_sinkhorn``."""

from __future__ import annotations

import torch


def mhc_sinkhorn(comb: torch.Tensor, iter_step: int = 20, eps: float = 1e-6) -> torch.Tensor:
    """Project square matrices with an NPU-resident Sinkhorn iteration."""

    if comb.device.type != "npu":
        raise RuntimeError("Triton-Ascend mhc_sinkhorn require an Ascend NPU")
    if comb.ndim < 2 or comb.shape[-1] != comb.shape[-2]:
        raise ValueError("comb must contain square matrices")
    if iter_step < 1 or eps < 0:
        raise ValueError("iter_step must be positive and eps non-negative")
    work_dtype = torch.float64 if comb.dtype == torch.float64 else torch.float32
    work = comb.to(work_dtype)
    work = torch.softmax(work, dim=-1)
    work = work + eps
    work = work / (work.sum(dim=-2, keepdim=True) + eps)
    for _ in range(int(iter_step) - 1):
        work = work / (work.sum(dim=-1, keepdim=True) + eps)
        work = work / (work.sum(dim=-2, keepdim=True) + eps)
    return work.to(comb.dtype)


__all__ = ["mhc_sinkhorn"]

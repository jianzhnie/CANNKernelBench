"""Triton-Ascend implementation for ``transpose``."""

from ._runtime import torch


def transpose(x: torch.Tensor, perm: list[int]) -> torch.Tensor:
    """Transpose an NPU tensor for any permutation supported by the contract."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend transpose require an Ascend NPU")
    if len(perm) != x.ndim or sorted(perm) != list(range(x.ndim)):
        raise ValueError("perm must be a permutation of all input dimensions")
    return x.permute(tuple(perm))


__all__ = ["transpose"]

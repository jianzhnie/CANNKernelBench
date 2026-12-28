"""Ascend C softmax kernel route."""
from __future__ import annotations
import torch
from ._runtime import compiler_available

def softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if input.device.type != "npu":
        raise RuntimeError("Ascend C softmax requires an Ascend NPU")
    if not compiler_available():
        raise RuntimeError("Ascend C softmax requires bisheng and ASCEND_HOME_PATH")
    from .runtime import launch_softmax
    return launch_softmax(input, dim)

__all__ = ["softmax"]

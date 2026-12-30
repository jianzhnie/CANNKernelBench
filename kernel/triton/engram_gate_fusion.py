"""Triton-Ascend entry point for ``engram_gate_fusion``."""

from __future__ import annotations

import torch

from ..torch.engram_gate_fusion import engram_gate_fusion as _reference
from ._composite import run_reference


def engram_gate_fusion(
    keys: torch.Tensor,
    hidden_states: torch.Tensor,
    value: torch.Tensor,
    norm1_weight: torch.Tensor,
    norm2_weight: torch.Tensor,
    conv_norm_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor | None = None,
    hc_mult: int = 4,
    hidden_size: int = 1024,
    kernel_size: int = 4,
    dilation: int = 3,
    norm_eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Engram gating and convolution with the exact task reference."""

    if keys.device.type != "npu":
        raise RuntimeError("Triton-Ascend engram_gate_fusion require an Ascend NPU")
    return run_reference(
        _reference,
        (
            keys,
            hidden_states,
            value,
            norm1_weight,
            norm2_weight,
            conv_norm_weight,
            conv_weight,
            conv_state,
            hc_mult,
            hidden_size,
            kernel_size,
            dilation,
            norm_eps,
        ),
        {},
        host_fallback=False,
    )


__all__ = ["engram_gate_fusion"]

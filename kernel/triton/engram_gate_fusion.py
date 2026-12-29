"""Native Triton implementation for ``engram_gate_fusion``."""

from __future__ import annotations

import torch

from ._engram import engram_conv_kernel, engram_gate_kernel, triton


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
    """Fuse Engram gating, depthwise causal convolution and residual output."""

    if keys.device.type != "npu":
        raise RuntimeError("Triton-Ascend engram_gate_fusion requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if keys.ndim != 4 or hidden_states.shape != keys.shape:
        raise ValueError("keys and hidden_states must have shape [B, L, HC, D]")
    batch, sequence_length, groups, width = keys.shape
    if (groups, width) != (hc_mult, hidden_size):
        raise ValueError("hc_mult and hidden_size do not match input shape")
    if value.shape != (batch, sequence_length, width):
        raise ValueError("value must have shape [B, L, D]")
    if norm1_weight.shape != (groups, width) or norm2_weight.shape != (groups, width):
        raise ValueError("norm weights must have shape [HC, D]")
    if conv_norm_weight.shape != (groups, width):
        raise ValueError("conv_norm_weight must have shape [HC, D]")
    if conv_weight.shape != (groups * width, 1, kernel_size):
        raise ValueError("conv_weight must have shape [HC * D, 1, K]")
    if kernel_size <= 0 or dilation <= 0:
        raise ValueError("kernel_size and dilation must be positive")
    if not 0.0 < float(norm_eps) < 1.0:
        raise ValueError("norm_eps must be in (0, 1)")
    if keys.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("engram_gate_fusion supports float16, bfloat16 and float32")
    if any(t.dtype != keys.dtype for t in (hidden_states, value)):
        raise ValueError("keys, hidden_states and value must use the same dtype")
    if any(
        t.device != keys.device
        for t in (hidden_states, value, norm1_weight, norm2_weight, conv_norm_weight, conv_weight)
    ):
        raise ValueError("all tensors must be on the same NPU")
    state_length = (kernel_size - 1) * dilation
    if state_length <= 0:
        raise ValueError("kernel_size must be at least 2")
    if conv_state is None:
        state = torch.zeros(
            (batch, groups * width, state_length), dtype=torch.float32, device=keys.device
        )
    else:
        if conv_state.shape != (batch, groups * width, state_length):
            raise ValueError("conv_state has an invalid shape")
        if conv_state.dtype != keys.dtype:
            raise ValueError("conv_state must use the input dtype")
        state = conv_state.to(torch.float32).contiguous()
    gated = torch.empty(
        (batch, sequence_length, groups, width), dtype=torch.float32, device=keys.device
    )
    normed = torch.empty_like(gated)
    block_d = triton.next_power_of_2(width)
    engram_gate_kernel[(batch * sequence_length * groups,)](
        keys.contiguous(),
        hidden_states.contiguous(),
        value.contiguous(),
        norm1_weight.contiguous(),
        norm2_weight.contiguous(),
        conv_norm_weight.contiguous(),
        gated,
        normed,
        batch * sequence_length * groups,
        width,
        groups,
        float(norm_eps),
        BLOCK_D=block_d,
    )
    output = torch.empty_like(keys)
    state_out = (
        torch.empty_like(conv_state)
        if conv_state is not None
        else torch.empty(
            (batch, groups * width, state_length), dtype=keys.dtype, device=keys.device
        )
    )
    output_elements = output.numel()
    state_elements = state_out.numel()
    engram_conv_kernel[(output_elements + state_elements,)](
        gated,
        normed,
        state,
        conv_weight.contiguous(),
        output,
        state_out,
        output_elements,
        state_elements,
        sequence_length,
        groups,
        width,
        state_length,
        kernel_size,
        dilation,
        BLOCK_K=triton.next_power_of_2(kernel_size),
    )
    return output, state_out


__all__ = ["engram_gate_fusion"]

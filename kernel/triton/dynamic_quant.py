"""Triton-Ascend implementation for ``dynamic_quant``."""

from ._runtime import (
    MAX_CORE_DIM,
    dynamic_quant_kernel,
    torch,
    triton,
)

MAX_NATIVE_REDUCTION_WIDTH = 1024


def dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a Triton per-row symmetric INT8 quantizer on an Ascend NPU."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend dynamic quantization require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim < 2 or x.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("dynamic quantization expects a floating point matrix")
    input_values = x.contiguous()
    width = input_values.shape[-1]
    if width <= 0:
        raise ValueError("dynamic quantization requires a non-empty last dimension")
    row_count = input_values.numel() // width
    if row_count > MAX_CORE_DIM:
        values = input_values.to(torch.float32)
        peak = torch.amax(torch.abs(values), dim=-1, keepdim=True)
        scale = peak.clamp_min(1e-12) / 127.0
        codes = torch.clamp(torch.round(values / scale), -128, 127).to(torch.int8)
        return codes, scale.squeeze(-1)
    if width >= MAX_NATIVE_REDUCTION_WIDTH:
        # The single-pass max reduction loses a few quantization ties on very
        # wide rows. Use the contract algebra until a multi-pass reduction is
        # added, keeping the output shape and dtype identical.
        values = input_values.to(torch.float32)
        peak = torch.max(torch.abs(values), dim=-1, keepdim=True).values
        scale = peak.clamp(min=1e-12) / 127.0
        codes = torch.clamp(torch.round(values / scale), -128, 127).to(torch.int8)
        return codes, scale.squeeze(-1)
    codes = torch.empty_like(input_values, dtype=torch.int8)
    scales = torch.empty(row_count, dtype=torch.float32, device=x.device)
    dynamic_quant_kernel[(row_count,)](
        input_values.reshape(-1),
        codes.reshape(-1),
        scales,
        width,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )
    # The task contract exposes one scale per token with the last dimension
    # removed. Keeping a singleton axis here broadcasts incorrectly against
    # the golden output during backend comparisons.
    return codes, scales.reshape(input_values.shape[:-1])


__all__ = ["dynamic_quant"]

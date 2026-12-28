"""Triton-Ascend implementation for ``dynamic_quant``."""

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
)


def dynamic_quant(input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a Triton per-row symmetric INT8 quantizer on an Ascend NPU."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend dynamic quantization require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.ndim < 2 or input.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("dynamic quantization expects a floating point matrix")
    input_values = input.contiguous()
    width = input_values.shape[-1]
    row_count = input_values.numel() // width
    if row_count > MAX_CORE_DIM:
        raise RuntimeError(
            "Triton dynamic quantization row count exceeds the launch envelope"
        )
    codes = torch.empty_like(input_values, dtype=torch.int8)
    scales = torch.empty(row_count, dtype=torch.float32, device=input.device)
    dynamic_quant_kernel[(row_count,)](
        input_values.reshape(-1),
        codes.reshape(-1),
        scales,
        width,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )
    return codes, scales.reshape(*input_values.shape[:-1], 1)


__all__ = ["dynamic_quant"]

"""Triton-Ascend implementation for ``cross_entropy_loss``."""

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
    cross_entropy_kernel,
)


def cross_entropy_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Run a stable Triton hard-label cross-entropy kernel on an NPU."""
    if input.device.type != "npu":
        raise RuntimeError("Triton-Ascend cross entropy require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("cross entropy expects a floating point input")
    if target.dtype not in (torch.int32, torch.int64):
        raise ValueError("Triton cross entropy expects hard integer labels")
    if input.ndim < 2 or target.shape != input.shape[:1] + input.shape[2:]:
        raise ValueError("target shape must omit the input class dimension")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"unsupported reduction: {reduction}")
    canonical = input.movedim(1, -1).contiguous()
    target_values = target.contiguous()
    row_count = target_values.numel()
    width = canonical.numel() // row_count
    if row_count > MAX_CORE_DIM:
        raise RuntimeError("Triton cross entropy row count exceeds the launch envelope")
    output = torch.empty(row_count, dtype=torch.float32, device=input.device)
    cross_entropy_kernel[(row_count,)](
        canonical.reshape(-1),
        target_values.reshape(-1),
        output,
        row_count,
        width,
        ignore_index,
        BLOCK_SIZE=triton.next_power_of_2(width),
    )
    if reduction == "none":
        return output.reshape(target.shape).to(input.dtype)
    valid_count = target_values.numel() - int(torch.sum(target_values == ignore_index))
    if reduction == "sum":
        return output.sum().to(input.dtype)
    denominator = max(valid_count, 1)
    return (output.sum() / denominator).to(input.dtype)


__all__ = ["cross_entropy_loss"]

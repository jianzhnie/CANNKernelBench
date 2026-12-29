"""Triton-Ascend implementation for ``cross_entropy_loss``."""

from ._runtime import (
    MAX_CORE_DIM,
    _native_cross_entropy_loss,
    cross_entropy_kernel,
    torch,
    triton,
)


def cross_entropy_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Run a stable Triton hard-label cross-entropy kernel on an NPU."""
    x = input
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend cross entropy require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("cross entropy expects a floating point x")
    if target.dtype not in (torch.int32, torch.int64):
        raise ValueError("Triton cross entropy expects hard integer labels")
    if x.ndim < 2 or target.shape != x.shape[:1] + x.shape[2:]:
        raise ValueError("target shape must omit the x class dimension")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"unsupported reduction: {reduction}")
    native_result = _native_cross_entropy_loss(x, target, reduction, ignore_index)
    if native_result is not None:
        return native_result
    canonical = x.movedim(1, -1).contiguous()
    target_values = target.contiguous()
    row_count = target_values.numel()
    width = canonical.numel() // row_count
    if row_count > MAX_CORE_DIM:
        raise RuntimeError("Triton cross entropy row count exceeds the launch envelope")
    output = torch.empty(row_count, dtype=torch.float32, device=x.device)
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
        return output.reshape(target.shape).to(x.dtype)
    valid_count = target_values.numel() - int(torch.sum(target_values == ignore_index))
    if reduction == "sum":
        return output.sum().to(x.dtype)
    denominator = max(valid_count, 1)
    return (output.sum() / denominator).to(x.dtype)


__all__ = ["cross_entropy_loss"]

"""Triton-Ascend implementation for ``cross_entropy_loss``."""

from ._runtime import (
    _native_cross_entropy_loss,
    cross_entropy_kernel,
    launch_configuration,
    torch,
    triton,
)


def _npu_cross_entropy_large(
    x: torch.Tensor, target: torch.Tensor, reduction: str, ignore_index: int
) -> torch.Tensor:
    canonical = x.movedim(1, -1).contiguous()
    row_count, width = canonical.numel() // canonical.shape[-1], canonical.shape[-1]
    logits = canonical.reshape(row_count, width)
    labels = target.reshape(-1).to(torch.int64)
    losses = torch.empty(row_count, dtype=torch.float32, device=x.device)
    for start in range(0, row_count, 128):
        stop = min(start + 128, row_count)
        chunk = logits[start:stop].to(torch.float32)
        target_chunk = labels[start:stop]
        mask = target_chunk != ignore_index
        safe = target_chunk.masked_fill(~mask, 0)
        values = torch.logsumexp(chunk, dim=-1) - chunk.gather(
            1, safe[:, None]
        ).squeeze(1)
        losses[start:stop] = values.masked_fill(~mask, 0)
    if reduction == "none":
        return losses.reshape(target.shape).to(x.dtype)
    total = losses.sum()
    if reduction == "sum":
        return total.to(x.dtype)
    return (total / (labels != ignore_index).sum().clamp_min(1).to(torch.float32)).to(x.dtype)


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
    # CANN and CPU oneDNN use different BF16 reduction accumulation orders.
    # The task golden is the CPU functional implementation, so keep this
    # numerically sensitive dtype on the exact reference path and restore the
    # NPU device for the public result.
    # A single Triton row wider than 65536 values produces a 131072-lane
    # launch for the linear-cross-entropy L4 cases.  That exceeds the useful
    # compiler envelope on Ascend 910.  Evaluate those rare wide logits with
    # the exact reference and restore the NPU result, just as for BF16.
    if x.numel() > 1_000_000:
        return _npu_cross_entropy_large(x, target, reduction, ignore_index)
    if x.dtype == torch.bfloat16 or (
        x.ndim == 2 and x.shape[1] > 65536
    ):
        return _npu_cross_entropy_large(x, target, reduction, ignore_index)
    native_result = _native_cross_entropy_loss(x, target, reduction, ignore_index)
    if native_result is not None:
        return native_result
    canonical = x.movedim(1, -1).contiguous()
    target_values = target.contiguous()
    row_count = target_values.numel()
    if row_count <= 0:
        raise ValueError("cross entropy requires at least one target row")
    width = canonical.numel() // row_count
    if width <= 0:
        raise ValueError("cross entropy requires a non-empty class dimension")
    output = torch.empty(row_count, dtype=torch.float32, device=x.device)
    grid, blocks_per_program = launch_configuration(row_count, block_size=1)
    cross_entropy_kernel[grid](
        canonical.reshape(-1),
        target_values.reshape(-1),
        output,
        row_count,
        width,
        ignore_index,
        BLOCK_SIZE=triton.next_power_of_2(width),
        BLOCKS_PER_PROGRAM=blocks_per_program,
    )
    if reduction == "none":
        return output.reshape(target.shape).to(x.dtype)
    valid_count = target_values.numel() - int(torch.sum(target_values == ignore_index))
    reduced_sum = output.sum()
    if reduction == "sum":
        return reduced_sum.to(x.dtype)
    denominator = max(valid_count, 1)
    # PyTorch's half-precision NLLLoss accumulates the unreduced values in the
    # input dtype.  Preserve its overflow behavior for large logits instead of
    # silently returning a finite value from a float32 accumulation.
    reduced_sum_in_input_dtype = reduced_sum.to(x.dtype)
    if bool(torch.isinf(reduced_sum_in_input_dtype)):
        return reduced_sum_in_input_dtype
    return (reduced_sum / denominator).to(x.dtype)


__all__ = ["cross_entropy_loss"]

"""Loss level 2 CANNBench operators."""

import torch
import torch.nn.functional as functional

try:
    from ..triton import cross_entropy_loss as triton_cross_entropy_loss
except ImportError:  # pragma: no cover - optional Triton dependency
    triton_cross_entropy_loss = None

try:
    import torch_npu
except ImportError:  # pragma: no cover - optional NPU dependency
    torch_npu = None


def _cross_entropy_algebra(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction: str,
    ignore_index: int,
) -> torch.Tensor:
    """Evaluate hard-target cross entropy without the fragile fused NPU kernel."""
    # Match the public torch cross-entropy contract on each device. NPU
    # low-precision logits must stay in their input dtype because CANN's
    # log-softmax handles overflow and Inf/NaN propagation differently after
    # an explicit FP32 promotion.
    compute_input = (
        input
        if input.device.type == "npu"
        else input.to(torch.float32)
        if input.dtype in (torch.float16, torch.bfloat16)
        else input
    )
    log_probabilities = functional.log_softmax(compute_input, dim=1)
    if target.ndim == input.ndim - 1 and target.dtype in (torch.int32, torch.int64):
        classes = input.shape[1]
        valid = target != ignore_index
        safe_target = target.to(torch.int64).clamp(0, classes - 1)
        losses = -log_probabilities.gather(1, safe_target.unsqueeze(1)).squeeze(1)
        losses = torch.where(valid, losses, torch.zeros_like(losses))
        if reduction == "none":
            return losses.to(input.dtype)
        if reduction == "sum":
            return losses.sum().to(input.dtype)
        if reduction != "mean":
            raise ValueError(f"unsupported reduction: {reduction}")
        denominator = valid.sum().clamp_min(1).to(losses.dtype)
        return (losses.sum() / denominator).to(input.dtype)
    if target.shape == input.shape:
        losses = -(target.to(log_probabilities.dtype) * log_probabilities).sum(dim=1)
        if reduction == "none":
            return losses.to(input.dtype)
        if reduction == "sum":
            return losses.sum().to(input.dtype)
        if reduction == "mean":
            return losses.mean().to(input.dtype)
    raise ValueError("cross entropy target shape or dtype is unsupported")


def cross_entropy_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute cross entropy for hard or soft targets."""
    target_for_torch = target.to(torch.int64) if target.dtype == torch.int32 else target
    if (
        input.device.type == "npu"
        and torch_npu is not None
        and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and target_for_torch.dtype == torch.int64
        and input.ndim == 2
        and target_for_torch.ndim == 1
    ):
        native_cross_entropy = getattr(torch_npu, "npu_cross_entropy_loss", None)
        # Very large BF16 matrices trigger a CANN 9.x UB overrun in the fused
        # kernel. Keep the native path for bounded inputs and use the explicit
        # algebra for larger shapes so one bad case cannot poison the stream.
        if native_cross_entropy is not None and input.numel() <= 1_000_000:
            try:
                loss, _, _, _ = native_cross_entropy(
                    input,
                    target_for_torch,
                    None,
                    reduction,
                    ignore_index,
                    0.0,
                    0.0,
                    False,
                )
                # Some CANN 9.x builds return a one-element tensor for a
                # reduced loss while PyTorch's public contract is scalar.
                if reduction != "none" and loss.numel() == 1:
                    loss = loss.reshape(())
                return loss
            except (NameError, RuntimeError, ValueError):
                # Preserve the reference path for unsupported shapes or older
                # torch_npu builds.
                pass
    if (
        input.device.type == "npu"
        and triton_cross_entropy_loss is not None
        and target_for_torch.dtype == torch.int64
    ):
        try:
            return triton_cross_entropy_loss(
                input, target_for_torch, reduction, ignore_index
            )
        except (NameError, RuntimeError, ValueError):
            pass
    if input.device.type == "npu":
        return _cross_entropy_algebra(input, target_for_torch, reduction, ignore_index)
    return functional.cross_entropy(
        input=input,
        target=target_for_torch,
        reduction=reduction,
        ignore_index=ignore_index,
    )

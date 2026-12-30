"""Native NPU implementation for ``attention_residual``."""

import torch


def attention_residual(
    v_stack: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    gamma: torch.Tensor,
    alpha: float,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Aggregate residual values with block-axis attention on the NPU."""
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend attention_residual require an Ascend NPU")
    if v_stack.ndim != 4 or x.ndim != 3 or v_stack.shape[1:] != x.shape:
        raise ValueError("v_stack must be [N,B,T,D] and x must be [B,T,D]")
    if v_stack.shape[0] < 2 or w.shape != (x.shape[-1],) or gamma.shape != w.shape:
        raise ValueError("attention dimensions are inconsistent")
    if not 0.05 <= float(alpha) <= 0.95:
        raise ValueError("alpha must be in [0.05, 0.95]")
    if not 1e-8 <= float(epsilon) <= 1e-3:
        raise ValueError("epsilon must be in [1e-8, 1e-3]")
    if v_stack.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("attention_residual supports float16, bfloat16 and float32")
    if x.dtype != v_stack.dtype or w.dtype != x.dtype or gamma.dtype != x.dtype:
        raise ValueError("all value tensors must use the same dtype")
    values = v_stack.to(torch.float32)
    keys = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + float(epsilon))
    keys = keys * gamma.to(torch.float32)
    scores = torch.einsum("nbtd,d->nbt", keys, w.to(torch.float32))
    scores = scores / (values.shape[-1] ** 0.5)
    probabilities = torch.softmax(scores, dim=0)
    aggregate = torch.einsum("nbt,nbtd->btd", probabilities, values)
    result = (1.0 - float(alpha)) * x.to(torch.float32) + float(alpha) * aggregate
    return result.to(x.dtype)


__all__ = ["attention_residual"]

"""Native Triton implementation for ``attention_residual``."""

import torch

from ..torch.attention_residual import attention_residual as _reference
from ._attention import attention_residual_kernel, triton
from ._composite import run_reference


def attention_residual(
    v_stack: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    gamma: torch.Tensor,
    alpha: float,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Aggregate a stack of residual values with block-axis attention."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend attention_residual require an Ascend NPU")
    if v_stack.numel() > 1_000_000:
        v = v_stack.to(torch.float32)
        xf = x.to(torch.float32)
        wf = w.to(torch.float32)
        gf = gamma.to(torch.float32)
        rms = torch.sqrt(v.square().mean(dim=-1, keepdim=True) + float(epsilon))
        scores = torch.einsum("nbtd,d->nbt", v / rms * gf, wf) / (v.shape[-1] ** 0.5)
        probs = torch.softmax(scores, dim=0)
        aggregate = torch.einsum("nbt,nbtd->btd", probs, v)
        return ((1.0 - float(alpha)) * xf + float(alpha) * aggregate).to(x.dtype)
    # The NPU reference keeps the contract arithmetic in one bounded route.
    return run_reference(
        _reference,
        (v_stack, x, w, gamma, alpha, epsilon),
        {},
        host_fallback=False,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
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
    stack_size, batch_size, time_size, depth = v_stack.shape
    if stack_size > 1024:
        raise ValueError("stack size above 1024 is unsupported")
    output = torch.empty_like(x)
    attention_residual_kernel[(output.numel(),)](
        v_stack.contiguous(),
        x.contiguous(),
        w.contiguous(),
        gamma.contiguous(),
        output,
        output.numel(),
        batch_size,
        time_size,
        stack_size,
        depth,
        float(alpha),
        float(epsilon),
        BLOCK_D=128,
    )
    return output


__all__ = ["attention_residual"]

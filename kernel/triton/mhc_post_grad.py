"""Native Triton implementation for ``mhc_post_grad``."""

from __future__ import annotations

import torch

from ._mhc_post import (
    mhc_grad_h_out_kernel,
    mhc_grad_h_post_kernel,
    mhc_grad_h_res_kernel,
    mhc_grad_x_kernel,
    triton,
)


def mhc_post_grad(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    h_res: torch.Tensor,
    h_out: torch.Tensor,
    h_post: torch.Tensor,
):
    """Compute mHC post gradients with four direct Triton reductions."""

    if grad_output.device.type != "npu":
        raise RuntimeError("Triton-Ascend mhc_post_grad requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if grad_output.ndim < 3 or x.shape != grad_output.shape:
        raise ValueError("grad_output and x must share [..., S, n, D] shape")
    outer_shape = grad_output.shape[:-3]
    sequence_length, streams, width = grad_output.shape[-3:]
    if h_res.shape != outer_shape + (sequence_length, streams, streams):
        raise ValueError("h_res must have shape [..., S, n, n]")
    if h_out.shape != outer_shape + (sequence_length, width):
        raise ValueError("h_out must have shape [..., S, D]")
    if h_post.shape != outer_shape + (sequence_length, streams):
        raise ValueError("h_post must have shape [..., S, n]")
    if grad_output.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("grad_output and x must use a supported floating dtype")
    if x.dtype != grad_output.dtype or h_out.dtype != grad_output.dtype:
        raise ValueError("grad_output, x and h_out must use the same dtype")
    if h_res.dtype != torch.float32 or h_post.dtype != torch.float32:
        raise ValueError("h_res and h_post must use float32")
    if any(t.device != grad_output.device for t in (x, h_res, h_out, h_post)):
        raise ValueError("all tensors must be on the same NPU")
    dy = grad_output.contiguous()
    x = x.contiguous()
    h_res = h_res.contiguous()
    h_out = h_out.contiguous()
    h_post = h_post.contiguous()
    grad_x = torch.empty_like(grad_output)
    grad_h_res = torch.empty_like(h_res)
    grad_h_out = torch.empty_like(h_out)
    grad_h_post = torch.empty_like(h_post)
    mhc_grad_x_kernel[(grad_x.numel(),)](
        dy, h_res, grad_x, grad_x.numel(), sequence_length, streams, width
    )
    mhc_grad_h_res_kernel[(grad_h_res.numel(),)](
        dy, x, grad_h_res, grad_h_res.numel(), sequence_length, streams, width
    )
    mhc_grad_h_out_kernel[(grad_h_out.numel(),)](
        dy, h_post, grad_h_out, grad_h_out.numel(), sequence_length, streams, width
    )
    mhc_grad_h_post_kernel[(grad_h_post.numel(),)](
        dy, h_out, grad_h_post, grad_h_post.numel(), sequence_length, streams, width
    )
    return grad_x, grad_h_res, grad_h_out, grad_h_post


__all__ = ["mhc_post_grad"]

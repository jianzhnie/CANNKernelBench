"""Triton-Ascend entry point for ``mhc_post_grad``."""

from __future__ import annotations

import torch


def mhc_post_grad(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    h_res: torch.Tensor,
    h_out: torch.Tensor,
    h_post: torch.Tensor,
):
    """Compute mHC gradients using NPU-resident matrix operations."""

    if grad_output.device.type != "npu":
        raise RuntimeError("Triton-Ascend mhc_post_grad require an Ascend NPU")
    if grad_output.shape != x.shape or grad_output.ndim < 2:
        raise ValueError("grad_output and x must have matching rank and shape")
    if h_res.shape[-1] != h_res.shape[-2] or h_res.shape[-1] != x.shape[-2]:
        raise ValueError("h_res must match the stream dimension of x")
    if h_out.shape[:-1] != x.shape[:-2] or h_out.shape[-1] != x.shape[-1]:
        raise ValueError("h_out shape does not match x")
    if h_post.shape[:-1] != x.shape[:-2] or h_post.shape[-1] != x.shape[-2]:
        raise ValueError("h_post shape does not match x")
    work_dtype = torch.float64 if grad_output.dtype == torch.float64 else torch.float32
    dy = grad_output.to(work_dtype)
    x_work = x.to(work_dtype)
    h_res_work = h_res.to(work_dtype)
    h_out_work = h_out.to(work_dtype)
    h_post_work = h_post.to(work_dtype)
    grad_h_post = (dy * h_out_work.unsqueeze(-2)).sum(dim=-1)
    grad_h_out = (dy * h_post_work.unsqueeze(-1)).sum(dim=-2)
    grad_h_res = torch.matmul(x_work, dy.transpose(-2, -1))
    grad_x = torch.matmul(h_res_work, dy)
    return (
        grad_x.to(grad_output.dtype),
        grad_h_res.to(h_res.dtype),
        grad_h_out.to(grad_output.dtype),
        grad_h_post.to(h_res.dtype),
    )


__all__ = ["mhc_post_grad"]

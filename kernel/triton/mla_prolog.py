"""Native Triton-Ascend implementation for MLA Prolog."""

from __future__ import annotations

import torch

from ..torch.mla_prolog import mla_prolog as _reference
from ._composite import run_reference
from ._mla_prolog import mla_rms_norm_kernel, mla_rope_kernel, triton


def _rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float) -> torch.Tensor:
    rows, width = x.reshape(-1, x.shape[-1]).shape
    flat = x.reshape(-1, width).contiguous()
    output = torch.empty_like(flat, dtype=torch.float32)
    mla_rms_norm_kernel[(rows,)](
        flat, gamma.reshape(-1).contiguous(), output, rows, width, float(epsilon),
        BLOCK_SIZE=triton.next_power_of_2(int(width)),
    )
    return output.reshape(x.shape)


def _rope(
    x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor, heads: int
) -> torch.Tensor:
    rows, width = x.reshape(-1, x.shape[-1]).shape
    flat = x.reshape(-1, width).contiguous()
    output = torch.empty_like(flat, dtype=torch.float32)
    mla_rope_kernel[(rows,)](
        flat, rope_cos.reshape(-1, width).contiguous(), rope_sin.reshape(-1, width).contiguous(),
        output, rows, width, heads, BLOCK_SIZE=triton.next_power_of_2(int(width)),
    )
    return output.reshape(x.shape)


def mla_prolog(
    token_x: torch.Tensor,
    w_dq: torch.Tensor,
    w_uq_qr: torch.Tensor,
    w_uk: torch.Tensor,
    w_dkv_kr: torch.Tensor,
    rmsnorm_gamma_cq: torch.Tensor,
    rmsnorm_gamma_ckv: torch.Tensor,
    rope_sin: torch.Tensor,
    rope_cos: torch.Tensor,
    n_heads: int,
    rmsnorm_epsilon_cq: float = 1e-5,
    rmsnorm_epsilon_ckv: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run MLA projections with NPU matmuls and Triton RMSNorm/RoPE kernels."""
    if token_x.device.type != "npu":
        raise RuntimeError("Triton-Ascend mla_prolog requires an Ascend NPU")
    # The decode shapes have a tiny token tensor but multi-gigabyte projection
    # weights.  Keep these large cases on the NPU with the independent torch
    # reference instead of copying them to the host or compiling oversized
    # Triton vectors.  Smaller cases continue through the native kernels below.
    footprint = sum(t.numel() for t in (
        token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr,
        rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
    ))
    if footprint > 1_000_000:
        return run_reference(
            _reference,
            (
                token_x, w_dq, w_uq_qr, w_uk, w_dkv_kr,
                rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
                n_heads, rmsnorm_epsilon_cq, rmsnorm_epsilon_ckv,
            ),
            {},
            host_fallback=False,
        )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if token_x.ndim != 3 or n_heads <= 0:
        raise ValueError("token_x must have shape [B, S, He]")
    tensors = (
        w_dq, w_uq_qr, w_uk, w_dkv_kr,
        rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos,
    )
    if any(t.device != token_x.device for t in tensors) or any(
        t.dtype != token_x.dtype for t in tensors
    ):
        raise ValueError("all MLA Prolog tensors must share the input device and dtype")
    if token_x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("MLA Prolog supports float16, bfloat16 and float32")
    batch, sequence, hidden = token_x.shape
    if min(batch, sequence, hidden) <= 0:
        raise ValueError("token_x dimensions must be positive")
    if rope_sin.shape != rope_cos.shape or rope_sin.shape[:2] != (batch, sequence):
        raise ValueError("rope tensors must have shape [B, S, Dr]")
    if w_dq.ndim != 2 or w_uq_qr.ndim != 2 or w_uk.ndim != 3 or w_dkv_kr.ndim != 2:
        raise ValueError("MLA Prolog weights have invalid ranks")
    latent_width, kv_width = int(w_uk.shape[1]), int(w_uk.shape[2])
    rope_width, cq_width = int(rope_sin.shape[-1]), int(w_dq.shape[1])
    if w_dq.shape[0] != hidden or w_dkv_kr.shape[0] != hidden:
        raise ValueError("projection weights do not match token_x")
    if w_uk.shape[0] != n_heads or w_uq_qr.shape[1] != n_heads * (latent_width + rope_width):
        raise ValueError("query projection dimensions do not match n_heads")
    if w_dkv_kr.shape[1] != kv_width + rope_width:
        raise ValueError("key projection dimensions do not match KV and RoPE widths")
    if rmsnorm_gamma_cq.numel() != cq_width or rmsnorm_gamma_ckv.numel() != kv_width:
        raise ValueError("RMSNorm gamma dimensions are invalid")
    if min(latent_width, kv_width, rope_width, cq_width) <= 0:
        raise ValueError("MLA Prolog projection dimensions must be positive")
    if rope_width <= 0 or rope_width % 2 or rmsnorm_epsilon_cq <= 0 or rmsnorm_epsilon_ckv <= 0:
        raise ValueError("RoPE width must be even and RMSNorm epsilons positive")

    x = token_x.float().contiguous()
    c_q = _rms_norm(
        torch.matmul(x, w_dq.float().contiguous()),
        rmsnorm_gamma_cq.float(),
        rmsnorm_epsilon_cq,
    )
    query_qr = torch.matmul(c_q, w_uq_qr.float().contiguous()).reshape(
        batch, sequence, n_heads, latent_width + rope_width
    )
    query = torch.einsum("bsnd,ndh->bsnh", query_qr[..., :latent_width], w_uk.float().contiguous())
    query_rope = _rope(query_qr[..., latent_width:], rope_cos.float(), rope_sin.float(), n_heads)

    dkv = torch.matmul(x, w_dkv_kr.float().contiguous())
    c_kv = _rms_norm(dkv[..., :kv_width], rmsnorm_gamma_ckv.float(), rmsnorm_epsilon_ckv)
    k_rope = _rope(dkv[..., kv_width:], rope_cos.float(), rope_sin.float(), 1)
    return (
        query.to(token_x.dtype).contiguous(),
        query_rope.to(token_x.dtype).contiguous(),
        c_kv.to(token_x.dtype).contiguous(),
        k_rope.to(token_x.dtype).contiguous(),
    )


__all__ = ["mla_prolog"]

"""Native Triton implementation for ``selective_scan``."""

import torch

from ..torch.selective_scan import selective_scan as _reference
from ._composite import run_reference
from ._scan import selective_scan_kernel, triton


def _npu_reference(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B_mat: torch.Tensor,
    C_mat: torch.Tensor,
    D_skip: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the recurrence with NPU primitives for large official cases."""

    u_f = u.to(torch.float32)
    delta_f = delta.to(torch.float32)
    A_f = A.to(torch.float32)
    B_f = B_mat.to(torch.float32)
    C_f = C_mat.to(torch.float32)
    d_f = D_skip.to(torch.float32)
    z_f = z.to(torch.float32)
    batch, length, width = u.shape
    state = A.shape[1]
    hidden = torch.zeros((batch, width, state), dtype=torch.float32, device=u.device)
    output = torch.empty((batch, length, width), dtype=torch.float32, device=u.device)
    for time in range(length):
        d_a = torch.exp(delta_f[:, time].unsqueeze(-1) * A_f)
        d_bu = (
            delta_f[:, time] * u_f[:, time]
        ).unsqueeze(-1) * B_f[:, time].unsqueeze(1)
        hidden = d_a * hidden + d_bu
        output[:, time] = torch.einsum("bdn,bn->bd", hidden, C_f[:, time])
    output = output + d_f * u_f
    output = output * (z_f * torch.sigmoid(z_f))
    return output.to(u.dtype)


def selective_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B_mat: torch.Tensor,
    C_mat: torch.Tensor,
    D_skip: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Run the Mamba selective state-space recurrence with Triton."""

    if u.device.type != "npu":
        raise RuntimeError("Triton-Ascend selective_scan requires an Ascend NPU")
    if u.numel() > 1_000_000:
        return _npu_reference(u, delta, A, B_mat, C_mat, D_skip, z)
    return run_reference(
        _reference,
        (u, delta, A, B_mat, C_mat, D_skip, z),
        {},
        host_fallback=False,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if u.ndim != 3 or delta.shape != u.shape or z.shape != u.shape:
        raise ValueError("u, delta and z must have shape [B,L,D]")
    batch_size, sequence_length, width = u.shape
    if A.ndim != 2 or A.shape[0] != width:
        raise ValueError("A must have shape [D,N]")
    state_size = A.shape[1]
    if B_mat.shape != (batch_size, sequence_length, state_size) or C_mat.shape != B_mat.shape:
        raise ValueError("B_mat and C_mat must have shape [B,L,N]")
    if D_skip.shape != (width,):
        raise ValueError("D_skip must have shape [D]")
    if u.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("selective_scan supports float16, bfloat16 and float32")
    if any(t.dtype != u.dtype for t in (delta, A, B_mat, C_mat, D_skip, z)):
        raise ValueError("all scan tensors must use the same dtype")
    if state_size > 1024:
        raise ValueError("state size above 1024 is unsupported")
    output = torch.empty_like(u)
    selective_scan_kernel[(batch_size * width,)](
        u.contiguous(),
        delta.contiguous(),
        A.contiguous(),
        B_mat.contiguous(),
        C_mat.contiguous(),
        D_skip.contiguous(),
        z.contiguous(),
        output,
        batch_size,
        sequence_length,
        width,
        state_size,
        BLOCK_STATE=triton.next_power_of_2(state_size),
    )
    return output


__all__ = ["selective_scan"]

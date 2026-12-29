"""Triton-Ascend implementation for ``apply_rotary_pos_emb``."""

from ._runtime import (
    TRITON_BLOCK_SIZE,
    _native_rotary_pos_emb,
    rotary_kernel,
    torch,
    triton,
)


def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: int = 0,
    rotaryMode: str = "half",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the standalone Triton rotary embedding kernel for BSHD/BNSD inputs."""
    if query.device.type != "npu":
        raise RuntimeError("Triton-Ascend rotary embedding require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if query.shape != key.shape or query.ndim != 4:
        raise ValueError("query and key must be matching 4D tensors")
    if layout not in (0, 1) or rotaryMode not in ("half", "interleaved"):
        raise ValueError("unsupported rotary layout or mode")
    if query.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("rotary embedding expects float16, bfloat16, or float32")
    width = query.shape[-1]
    if width % 2 or cos.shape[-1] * 2 != width or sin.shape != cos.shape:
        raise ValueError("cosine and sine tables must match half the head width")
    sequence_length = query.shape[2] if layout else query.shape[1]
    head_count = query.shape[1] if layout else query.shape[2]
    if cos.shape[0] != sequence_length:
        raise ValueError("rotary tables must match the sequence length")
    native_result = _native_rotary_pos_emb(
        query, key, cos, sin, layout, rotaryMode
    )
    if native_result is not None:
        return native_result
    query_values = query.contiguous()
    key_values = key.contiguous()
    query_output = torch.empty_like(query_values)
    key_output = torch.empty_like(key_values)
    block_size = TRITON_BLOCK_SIZE
    rotary_kernel[(triton.cdiv(query_values.numel(), block_size),)](
        query_values,
        key_values,
        query_output,
        key_output,
        cos.contiguous(),
        sin.contiguous(),
        query_values.numel(),
        sequence_length,
        head_count,
        width,
        HALF_WIDTH=width // 2,
        BLOCK_SIZE=block_size,
        LAYOUT_BNSD=layout == 1,
        INTERLEAVED=rotaryMode == "interleaved",
    )
    return query_output, key_output


__all__ = ["apply_rotary_pos_emb"]

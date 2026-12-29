"""Triton kernels for recurrent selective scans."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def selective_scan_kernel(
        u_ptr,
        delta_ptr,
        a_ptr,
        b_ptr,
        c_ptr,
        d_ptr,
        z_ptr,
        output_ptr,
        batch_size,
        sequence_length,
        width,
        state_size,
        BLOCK_STATE: tl.constexpr,
    ):
        linear = tl.program_id(0)
        batch = linear // width
        channel = linear % width
        state_offsets = tl.arange(0, BLOCK_STATE)
        state_mask = state_offsets < state_size
        a_values = tl.load(
            a_ptr + channel * state_size + state_offsets,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)
        state = tl.zeros((BLOCK_STATE,), dtype=tl.float32)
        skip = tl.load(d_ptr + channel).to(tl.float32)
        for time in tl.range(0, sequence_length):
            input_offset = (batch * sequence_length + time) * width + channel
            u_value = tl.load(u_ptr + input_offset).to(tl.float32)
            delta_value = tl.load(delta_ptr + input_offset).to(tl.float32)
            z_value = tl.load(z_ptr + input_offset).to(tl.float32)
            state_offset = (batch * sequence_length + time) * state_size + state_offsets
            b_values = tl.load(b_ptr + state_offset, mask=state_mask, other=0.0).to(tl.float32)
            c_values = tl.load(c_ptr + state_offset, mask=state_mask, other=0.0).to(tl.float32)
            state = tl.exp(delta_value * a_values) * state + delta_value * u_value * b_values
            projected = tl.sum(state * c_values, axis=0)
            gated = z_value * tl.sigmoid(z_value)
            tl.store(output_ptr + input_offset, (projected + skip * u_value) * gated)


__all__ = ["selective_scan_kernel"]

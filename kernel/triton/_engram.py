"""Triton kernels for Engram gate fusion."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def engram_gate_kernel(
        keys_ptr,
        hidden_ptr,
        value_ptr,
        norm1_ptr,
        norm2_ptr,
        conv_norm_ptr,
        gated_ptr,
        normed_ptr,
        row_count,
        width,
        groups,
        epsilon,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        active = row < row_count
        columns = tl.arange(0, BLOCK_D)
        mask = columns < width
        batch_time = row // groups
        group = row % groups
        key_base = row * width
        value_base = batch_time * width
        keys = tl.load(keys_ptr + key_base + columns, mask=mask, other=0.0).to(tl.float32)
        hidden = tl.load(hidden_ptr + key_base + columns, mask=mask, other=0.0).to(tl.float32)
        norm1 = tl.load(norm1_ptr + group * width + columns, mask=mask, other=0.0).to(tl.float32)
        norm2 = tl.load(norm2_ptr + group * width + columns, mask=mask, other=0.0).to(tl.float32)
        key_rms = tl.rsqrt(tl.sum(keys * keys, axis=0) / width + epsilon)
        hidden_rms = tl.rsqrt(tl.sum(hidden * hidden, axis=0) / width + epsilon)
        raw_gate = tl.sum(keys * key_rms * norm1 * hidden * hidden_rms * norm2, axis=0) / tl.sqrt(
            width.to(tl.float32)
        )
        gate_magnitude = tl.sqrt(tl.maximum(tl.abs(raw_gate), 1.0e-6))
        gate_argument = tl.where(raw_gate >= 0.0, gate_magnitude, -gate_magnitude)
        gate = tl.sigmoid(gate_argument)
        value = tl.load(value_ptr + value_base + columns, mask=mask, other=0.0).to(tl.float32)
        gated = gate * value
        conv_norm = tl.load(conv_norm_ptr + group * width + columns, mask=mask, other=0.0).to(
            tl.float32
        )
        gated_rms = tl.rsqrt(tl.sum(gated * gated, axis=0) / width + epsilon)
        normed = gated * gated_rms * conv_norm
        tl.store(gated_ptr + key_base + columns, gated, mask=mask & active)
        tl.store(normed_ptr + key_base + columns, normed, mask=mask & active)

    @triton.jit
    def engram_conv_kernel(
        gated_ptr,
        normed_ptr,
        state_ptr,
        weight_ptr,
        output_ptr,
        state_out_ptr,
        output_elements,
        state_elements,
        sequence_length,
        groups,
        width,
        state_length,
        kernel_size,
        dilation,
        BLOCK_K: tl.constexpr,
    ):
        linear = tl.program_id(0)
        total = output_elements + state_elements
        active = linear < total
        if linear < output_elements:
            channel = linear % width
            group = (linear // width) % groups
            time = (linear // (groups * width)) % sequence_length
            batch = linear // (sequence_length * groups * width)
            channel_index = group * width + channel
            convolution = 0.0
            for kernel_index in tl.range(0, BLOCK_K):
                valid_kernel = kernel_index < kernel_size
                source = time + kernel_index * dilation
                from_state = (source >= 0) & (source < state_length)
                state_offset = (batch * groups * width + channel_index) * state_length + source
                normed_time = source - state_length
                normed_offset = (
                    (batch * sequence_length + normed_time) * groups + group
                ) * width + channel
                state_value = tl.load(
                    state_ptr + state_offset, mask=valid_kernel & from_state, other=0.0
                )
                normed_value = tl.load(
                    normed_ptr + normed_offset, mask=valid_kernel & (~from_state), other=0.0
                )
                coefficient = tl.load(
                    weight_ptr + channel_index * kernel_size + kernel_index,
                    mask=valid_kernel,
                    other=0.0,
                )
                convolution += tl.where(from_state, state_value, normed_value) * coefficient
            result = convolution * tl.sigmoid(convolution) + tl.load(gated_ptr + linear)
            tl.store(output_ptr + linear, result, mask=active)
        else:
            state_linear = linear - output_elements
            state_slot = state_linear % state_length
            channel_index = (state_linear // state_length) % (groups * width)
            batch = state_linear // (state_length * groups * width)
            source = sequence_length + state_slot
            from_state = source < state_length
            state_offset = (batch * groups * width + channel_index) * state_length + source
            group = channel_index // width
            channel = channel_index % width
            normed_offset = (
                (batch * sequence_length + source - state_length) * groups + group
            ) * width + channel
            state_value = tl.load(state_ptr + state_offset, mask=from_state, other=0.0)
            normed_value = tl.load(normed_ptr + normed_offset, mask=~from_state, other=0.0)
            tl.store(
                state_out_ptr + state_linear,
                tl.where(from_state, state_value, normed_value),
                mask=active,
            )


__all__ = ["engram_gate_kernel", "engram_conv_kernel"]

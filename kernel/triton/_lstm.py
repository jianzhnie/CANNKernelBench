"""Triton recurrent kernels for the LSTM contract."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def lstm_layer_kernel(
        input_ptr,
        weight_ih_ptr,
        weight_hh_ptr,
        bias_ih_ptr,
        bias_hh_ptr,
        h0_ptr,
        c0_ptr,
        output_ptr,
        hn_ptr,
        cn_ptr,
        sequence_length,
        batch_size,
        input_size,
        hidden_size,
        REVERSE: tl.constexpr,
        BIAS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        batch = tl.program_id(0)
        hidden = tl.arange(0, BLOCK_H)
        hidden_mask = hidden < hidden_size
        h = tl.load(h0_ptr + batch * hidden_size + hidden, mask=hidden_mask, other=0.0).to(
            tl.float32
        )
        c = tl.load(c0_ptr + batch * hidden_size + hidden, mask=hidden_mask, other=0.0).to(
            tl.float32
        )
        for step in tl.range(0, sequence_length):
            time = sequence_length - 1 - step if REVERSE else step
            input_base = (time * batch_size + batch) * input_size
            gate_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
            gate_f = tl.zeros((BLOCK_H,), dtype=tl.float32)
            gate_g = tl.zeros((BLOCK_H,), dtype=tl.float32)
            gate_o = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for gate_offset in tl.static_range(0, 4):
                gate = hidden + gate_offset * hidden_size
                accumulator = tl.zeros((BLOCK_H,), dtype=tl.float32)
                if BIAS:
                    accumulator += tl.load(bias_ih_ptr + gate, mask=hidden_mask, other=0.0).to(
                        tl.float32
                    )
                    accumulator += tl.load(bias_hh_ptr + gate, mask=hidden_mask, other=0.0).to(
                        tl.float32
                    )
                for column in tl.range(0, input_size):
                    input_value = tl.load(input_ptr + input_base + column).to(tl.float32)
                    accumulator += (
                        tl.load(
                            weight_ih_ptr + gate * input_size + column, mask=hidden_mask, other=0.0
                        ).to(tl.float32)
                        * input_value
                    )
                for column in tl.range(0, hidden_size):
                    accumulator += tl.load(
                        weight_hh_ptr + gate * hidden_size + column, mask=hidden_mask, other=0.0
                    ).to(tl.float32) * tl.sum(tl.where(hidden == column, h, 0.0), axis=0)
                if gate_offset == 0:
                    gate_i = accumulator
                elif gate_offset == 1:
                    gate_f = accumulator
                elif gate_offset == 2:
                    gate_g = accumulator
                else:
                    gate_o = accumulator
            input_gate = tl.sigmoid(gate_i)
            forget_gate = tl.sigmoid(gate_f)
            candidate_exp = tl.exp(2.0 * tl.minimum(tl.maximum(gate_g, -10.0), 10.0))
            candidate = (candidate_exp - 1.0) / (candidate_exp + 1.0)
            output_gate = tl.sigmoid(gate_o)
            c = forget_gate * c + input_gate * candidate
            hidden_exp = tl.exp(2.0 * tl.minimum(tl.maximum(c, -10.0), 10.0))
            h = output_gate * ((hidden_exp - 1.0) / (hidden_exp + 1.0))
            output_base = (time * batch_size + batch) * hidden_size
            tl.store(output_ptr + output_base + hidden, h, mask=hidden_mask)
        tl.store(hn_ptr + batch * hidden_size + hidden, h, mask=hidden_mask)
        tl.store(cn_ptr + batch * hidden_size + hidden, c, mask=hidden_mask)

    @triton.jit
    def lstm_projected_layer_kernel(
        input_ptr,
        weight_ih_ptr,
        weight_hh_ptr,
        weight_hr_ptr,
        bias_ih_ptr,
        bias_hh_ptr,
        h0_ptr,
        c0_ptr,
        output_ptr,
        hn_ptr,
        cn_ptr,
        sequence_length,
        batch_size,
        input_size,
        hidden_size,
        projection_size,
        REVERSE: tl.constexpr,
        BIAS: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Run one projected LSTM layer for a batch row.

        The cell state stays in ``hidden_size`` while the recurrent/output state
        is projected to ``projection_size`` after each time step.  Keeping both
        vectors in the program preserves the recurrent dependency without a
        host-side synchronization between steps.
        """
        batch = tl.program_id(0)
        hidden = tl.arange(0, BLOCK_H)
        projection = tl.arange(0, BLOCK_P)
        hidden_mask = hidden < hidden_size
        projection_mask = projection < projection_size
        h = tl.load(
            h0_ptr + batch * projection_size + projection,
            mask=projection_mask,
            other=0.0,
        ).to(tl.float32)
        c = tl.load(
            c0_ptr + batch * hidden_size + hidden,
            mask=hidden_mask,
            other=0.0,
        ).to(tl.float32)
        for step in tl.range(0, sequence_length):
            time = sequence_length - 1 - step if REVERSE else step
            input_base = (time * batch_size + batch) * input_size
            gate_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
            gate_f = tl.zeros((BLOCK_H,), dtype=tl.float32)
            gate_g = tl.zeros((BLOCK_H,), dtype=tl.float32)
            gate_o = tl.zeros((BLOCK_H,), dtype=tl.float32)
            for gate_offset in tl.static_range(0, 4):
                gate = hidden + gate_offset * hidden_size
                accumulator = tl.zeros((BLOCK_H,), dtype=tl.float32)
                if BIAS:
                    accumulator += tl.load(
                        bias_ih_ptr + gate, mask=hidden_mask, other=0.0
                    ).to(tl.float32)
                    accumulator += tl.load(
                        bias_hh_ptr + gate, mask=hidden_mask, other=0.0
                    ).to(tl.float32)
                for column in tl.range(0, input_size):
                    input_value = tl.load(input_ptr + input_base + column).to(tl.float32)
                    accumulator += tl.load(
                        weight_ih_ptr + gate * input_size + column,
                        mask=hidden_mask,
                        other=0.0,
                    ).to(tl.float32) * input_value
                for column in tl.range(0, projection_size):
                    recurrent_value = tl.sum(
                        tl.where(projection == column, h, 0.0), axis=0
                    )
                    accumulator += tl.load(
                        weight_hh_ptr + gate * projection_size + column,
                        mask=hidden_mask,
                        other=0.0,
                    ).to(tl.float32) * recurrent_value
                if gate_offset == 0:
                    gate_i = accumulator
                elif gate_offset == 1:
                    gate_f = accumulator
                elif gate_offset == 2:
                    gate_g = accumulator
                else:
                    gate_o = accumulator
            input_gate = tl.sigmoid(gate_i)
            forget_gate = tl.sigmoid(gate_f)
            candidate_exp = tl.exp(2.0 * tl.minimum(tl.maximum(gate_g, -10.0), 10.0))
            candidate = (candidate_exp - 1.0) / (candidate_exp + 1.0)
            output_gate = tl.sigmoid(gate_o)
            c = forget_gate * c + input_gate * candidate
            hidden_exp = tl.exp(2.0 * tl.minimum(tl.maximum(c, -10.0), 10.0))
            cell_hidden = output_gate * ((hidden_exp - 1.0) / (hidden_exp + 1.0))
            projected_hidden = tl.zeros((BLOCK_P,), dtype=tl.float32)
            for column in tl.range(0, hidden_size):
                cell_value = tl.sum(tl.where(hidden == column, cell_hidden, 0.0), axis=0)
                projected_hidden += tl.load(
                    weight_hr_ptr + projection * hidden_size + column,
                    mask=projection_mask,
                    other=0.0,
                ).to(tl.float32) * cell_value
            h = projected_hidden
            output_base = (time * batch_size + batch) * projection_size
            tl.store(output_ptr + output_base + projection, h, mask=projection_mask)
        tl.store(hn_ptr + batch * projection_size + projection, h, mask=projection_mask)
        tl.store(cn_ptr + batch * hidden_size + hidden, c, mask=hidden_mask)


__all__ = ["lstm_layer_kernel", "lstm_projected_layer_kernel"]

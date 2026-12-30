"""Triton kernels for mHC post-gradient calculations."""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def mhc_grad_x_kernel(
        dy_ptr,
        h_res_ptr,
        output_ptr,
        elements,
        sequence_length,
        streams,
        width,
    ):
        linear = tl.program_id(0)
        row = linear // width
        column = linear % width
        stream = row % streams
        sequence = (row // streams) % sequence_length
        outer = row // (sequence_length * streams)
        dy_base = ((outer * sequence_length + sequence) * streams) * width + column
        h_base = ((outer * sequence_length + sequence) * streams + stream) * streams
        total = 0.0
        for source in tl.range(0, streams):
            total += tl.load(h_res_ptr + h_base + source) * tl.load(
                dy_ptr + dy_base + source * width
            )
        tl.store(output_ptr + linear, total)

    @triton.jit
    def mhc_grad_h_res_kernel(
        dy_ptr,
        x_ptr,
        output_ptr,
        elements,
        sequence_length,
        streams,
        width,
    ):
        linear = tl.program_id(0)
        stream = linear % streams
        row = linear // streams
        source_stream = row % streams
        sequence = (row // streams) % sequence_length
        outer = row // (sequence_length * streams)
        # ``grad_h_res[k, i] = sum_j x[k, j] * dy[i, j]``.  ``stream`` is
        # the second output index (``i``) while ``source_stream`` is the
        # first output index (``k``) in the flattened ``[S, n, n]`` result.
        # The previous implementation used the two indices in reverse,
        # producing transposed products whenever ``x`` and ``grad_output``
        # differed across streams.
        dy_base = ((outer * sequence_length + sequence) * streams + stream) * width
        x_base = ((outer * sequence_length + sequence) * streams + source_stream) * width
        total = 0.0
        for column in tl.range(0, width):
            total += tl.load(x_ptr + x_base + column) * tl.load(dy_ptr + dy_base + column)
        tl.store(output_ptr + linear, total)

    @triton.jit
    def mhc_grad_h_out_kernel(
        dy_ptr,
        h_post_ptr,
        output_ptr,
        elements,
        sequence_length,
        streams,
        width,
    ):
        linear = tl.program_id(0)
        column = linear % width
        row = linear // width
        sequence = row % sequence_length
        outer = row // sequence_length
        dy_base = ((outer * sequence_length + sequence) * streams) * width + column
        h_base = (outer * sequence_length + sequence) * streams
        total = 0.0
        for stream in tl.range(0, streams):
            total += tl.load(dy_ptr + dy_base + stream * width) * tl.load(
                h_post_ptr + h_base + stream
            )
        tl.store(output_ptr + linear, total)

    @triton.jit
    def mhc_grad_h_post_kernel(
        dy_ptr,
        h_out_ptr,
        output_ptr,
        elements,
        sequence_length,
        streams,
        width,
    ):
        linear = tl.program_id(0)
        stream = linear % streams
        sequence = (linear // streams) % sequence_length
        outer = linear // (sequence_length * streams)
        dy_base = ((outer * sequence_length + sequence) * streams + stream) * width
        h_base = (outer * sequence_length + sequence) * width
        total = 0.0
        for column in tl.range(0, width):
            total += tl.load(dy_ptr + dy_base + column) * tl.load(h_out_ptr + h_base + column)
        tl.store(output_ptr + linear, total)


__all__ = [
    "mhc_grad_x_kernel",
    "mhc_grad_h_res_kernel",
    "mhc_grad_h_out_kernel",
    "mhc_grad_h_post_kernel",
]

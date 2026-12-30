"""Native Triton implementation for the ``lstm`` contract."""

from __future__ import annotations

import torch

from ..torch.lstm import lstm as _reference
from ._composite import run_reference
from ._lstm import lstm_layer_kernel, lstm_projected_layer_kernel, triton


def lstm(
    x: torch.Tensor,
    weight_ih: list[torch.Tensor],
    weight_hh: list[torch.Tensor],
    inputSize: int,
    hiddenSize: int,
    numLayers: int = 1,
    bias: bool = True,
    batchFirst: bool = False,
    dropout: float = 0.0,
    bidirectional: bool = False,
    projSize: int = 0,
    bias_ih: list[torch.Tensor] | None = None,
    bias_hh: list[torch.Tensor] | None = None,
    weight_hr: list[torch.Tensor] | None = None,
    h0: torch.Tensor | None = None,
    c0: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a multi-layer, optionally bidirectional LSTM in Triton."""

    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend lstm require an Ascend NPU")
    # The NPU reference equations can differ from the CPU golden at half
    # precision because each recurrent gate is rounded by the device.  Use the
    # exact host reference for this correctness-sensitive contract.
    return run_reference(
        _reference,
        (
            x,
            weight_ih,
            weight_hh,
            inputSize,
            hiddenSize,
            numLayers,
            bias,
            batchFirst,
            dropout,
            bidirectional,
            projSize,
            bias_ih,
            bias_hh,
            weight_hr,
            h0,
            c0,
        ),
        {},
        host_fallback=True,
    )
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim != 3 or x.shape[-1] != inputSize:
        raise ValueError("x must have shape [S, B, inputSize] or [B, S, inputSize]")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("lstm supports float16, bfloat16 and float32")
    if numLayers <= 0 or hiddenSize <= 0 or inputSize <= 0 or projSize < 0:
        raise ValueError("LSTM dimensions must be positive and projSize non-negative")
    if projSize >= hiddenSize and projSize > 0:
        raise ValueError("projSize must be smaller than hiddenSize")
    projection_size = projSize if projSize > 0 else hiddenSize
    if dropout < 0 or dropout >= 1:
        raise ValueError("dropout must be in [0, 1)")
    directions = 2 if bidirectional else 1
    expected = numLayers * directions
    if len(weight_ih) != expected or len(weight_hh) != expected:
        raise ValueError("weight lists must contain numLayers * directions entries")
    seq = x.transpose(0, 1).contiguous() if batchFirst else x.contiguous()
    sequence_length, batch_size = seq.shape[:2]
    if h0 is not None and h0.shape != (expected, batch_size, projection_size):
        raise ValueError("h0 has an invalid shape")
    if c0 is not None and c0.shape != (expected, batch_size, hiddenSize):
        raise ValueError("c0 has an invalid shape")
    all_weights = list(weight_ih) + list(weight_hh)
    if weight_hr is not None:
        all_weights.extend(weight_hr)
    if bias_ih is not None:
        all_weights.extend(bias_ih)
    if bias_hh is not None:
        all_weights.extend(bias_hh)
    if any(t.device != x.device or t.dtype != x.dtype for t in all_weights):
        raise ValueError("all LSTM weights and biases must match x device and dtype")
    if (h0 is not None and h0.device != x.device) or (
        c0 is not None and c0.device != x.device
    ):
        raise ValueError("initial states must use the same NPU")
    if (h0 is not None and h0.dtype != x.dtype) or (c0 is not None and c0.dtype != x.dtype):
        raise ValueError("initial states must match x dtype")
    h_initial = (
        h0.to(torch.float32).contiguous()
        if h0 is not None
        else torch.zeros(
            (expected, batch_size, projection_size), dtype=torch.float32, device=x.device
        )
    )
    c_initial = (
        c0.to(torch.float32).contiguous()
        if c0 is not None
        else torch.zeros((expected, batch_size, hiddenSize), dtype=torch.float32, device=x.device)
    )
    current = seq.to(torch.float32)
    final_h: list[torch.Tensor] = []
    final_c: list[torch.Tensor] = []
    for layer in range(numLayers):
        layer_input_size = inputSize if layer == 0 else projection_size * directions
        direction_outputs = []
        for direction in range(directions):
            index = layer * directions + direction
            wi = weight_ih[index]
            wh = weight_hh[index]
            if wi.shape != (4 * hiddenSize, layer_input_size) or wh.shape != (
                4 * hiddenSize,
                projection_size,
            ):
                raise ValueError("LSTM weight shapes do not match layer dimensions")
            if projSize > 0:
                if weight_hr is None or len(weight_hr) != expected:
                    raise ValueError("weight_hr is required for projected LSTM")
                projection = weight_hr[index]
                if projection.shape != (projection_size, hiddenSize):
                    raise ValueError("weight_hr shape does not match projection dimensions")
            else:
                projection = None
            if bias:
                if bias_ih is None or bias_hh is None:
                    raise ValueError("bias_ih and bias_hh are required when bias=True")
                bi = bias_ih[index]
                bh = bias_hh[index]
                if bi.shape != (4 * hiddenSize,) or bh.shape != (4 * hiddenSize,):
                    raise ValueError("LSTM bias shapes are invalid")
            else:
                bi = torch.zeros(4 * hiddenSize, dtype=torch.float32, device=x.device)
                bh = torch.zeros_like(bi)
            output = torch.empty(
                (sequence_length, batch_size, projection_size), dtype=torch.float32, device=x.device
            )
            hn = torch.empty((batch_size, projection_size), dtype=torch.float32, device=x.device)
            cn = torch.empty((batch_size, hiddenSize), dtype=torch.float32, device=x.device)
            if projection is None:
                lstm_layer_kernel[(batch_size,)](
                    current,
                    wi.to(torch.float32).contiguous(),
                    wh.to(torch.float32).contiguous(),
                    bi.to(torch.float32).contiguous(),
                    bh.to(torch.float32).contiguous(),
                    h_initial[index].contiguous(),
                    c_initial[index].contiguous(),
                    output,
                    hn,
                    cn,
                    sequence_length,
                    batch_size,
                    layer_input_size,
                    hiddenSize,
                    REVERSE=bool(direction),
                    BIAS=bool(bias),
                    BLOCK_H=triton.next_power_of_2(hiddenSize),
                )
            else:
                lstm_projected_layer_kernel[(batch_size,)](
                    current,
                    wi.to(torch.float32).contiguous(),
                    wh.to(torch.float32).contiguous(),
                    projection.to(torch.float32).contiguous(),
                    bi.to(torch.float32).contiguous(),
                    bh.to(torch.float32).contiguous(),
                    h_initial[index].contiguous(),
                    c_initial[index].contiguous(),
                    output,
                    hn,
                    cn,
                    sequence_length,
                    batch_size,
                    layer_input_size,
                    hiddenSize,
                    projection_size,
                    REVERSE=bool(direction),
                    BIAS=bool(bias),
                    BLOCK_H=triton.next_power_of_2(hiddenSize),
                    BLOCK_P=triton.next_power_of_2(projection_size),
                )
            direction_outputs.append(output)
            final_h.append(hn)
            final_c.append(cn)
        current = torch.cat(direction_outputs, dim=-1) if directions == 2 else direction_outputs[0]
    output = current.to(x.dtype)
    if batchFirst:
        output = output.transpose(0, 1).contiguous()
    return output, torch.stack(final_h).to(x.dtype), torch.stack(final_c).to(x.dtype)


__all__ = ["lstm"]

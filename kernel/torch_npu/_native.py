"""Native torch/NPU implementations for the remaining CANNKernelBench ops.

The routines in this module use only PyTorch tensor primitives and optional
CANN fused registrations.  They do not import an external reference backend.
"""

# This module keeps several contract-shaped expressions readable. Historical
# backend files use the same line-length convention.
# ruff: noqa: E501

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    import torch_npu
except ImportError:  # pragma: no cover
    torch_npu = None


def _fp(x):
    return x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x


def _native(name, *args, **kwargs):
    fn = getattr(torch_npu, name, None) if torch_npu is not None else None
    if fn is None:
        return None
    try:
        return fn(*args, **kwargs)
    except (TypeError, RuntimeError, ValueError):
        return None


def _native_tensor_result(name, *args, **kwargs):
    """Return a native tensor result, or ``None`` for incompatible APIs."""

    result = _native(name, *args, **kwargs)
    return result if isinstance(result, torch.Tensor) else None


def apply_rotary_pos_emb(query, key, cos, sin, layout=0, rotaryMode="half"):
    # The task contract stores half-width cos/sin tables.  CANN's fused API
    # expects a full-width table on the 910 path, so only use it when the
    # caller already supplied that representation.
    native = None
    if cos.shape[-1] == query.shape[-1]:
        native = _native(
            "npu_apply_rotary_pos_emb",
            query,
            key,
            cos,
            sin,
            layout={0: "BSND", 1: "BNSD"}.get(layout, layout),
            rotary_mode=rotaryMode,
        )
    if native is not None:
        return native
    q, k = _fp(query), _fp(key)
    c, s = _fp(cos), _fp(sin)
    if c.ndim == 2:
        c, s = c[None, :, None, :], s[None, :, None, :]
    elif c.ndim == 3:
        c, s = c.unsqueeze(2), s.unsqueeze(2)
    if layout == 1:
        c, s = c.transpose(1, 2), s.transpose(1, 2)
    if rotaryMode == "interleaved":
        cc = torch.stack((c, c), -1).flatten(-2)
        ss = torch.stack((s, s), -1).flatten(-2)
        rot = torch.stack((-q[..., 1::2], q[..., ::2]), -1).flatten(-2)
        rotk = torch.stack((-k[..., 1::2], k[..., ::2]), -1).flatten(-2)
    else:
        # The half layout repeats the whole half-width table, yielding
        # [c0, c1, ..., c0, c1, ...].  ``repeat_interleave`` would instead
        # produce the interleaved layout [c0, c0, c1, c1, ...].
        cc, ss = c.repeat(1, 1, 1, 2), s.repeat(1, 1, 1, 2)
        h = q.shape[-1] // 2
        rot, rotk = (
            torch.cat((-q[..., h:], q[..., :h]), -1),
            torch.cat((-k[..., h:], k[..., :h]), -1),
        )
    return (q * cc + rot * ss).to(query.dtype), (k * cc + rotk * ss).to(key.dtype)


def arg_max(input, dim, keepdim=False):
    native = _native_tensor_result("npu_arg_max", input, dim, keepdim)
    return native if native is not None else torch.argmax(input, dim=dim, keepdim=keepdim)


def cummin(input, dim):
    native = _native("npu_cummin", input, dim)
    if isinstance(native, (tuple, list)) and len(native) >= 2:
        return native[0], native[1]
    return torch.cummin(input, dim=dim)


def gather(x, index, dim=0):
    native = _native_tensor_result("npu_gather_sparse_index", x, index.to(torch.long))
    # npu_gather_sparse_index has a different output contract (index.dim +
    # input.dim - 1), so it is safe only for the 1-D index form.  The task
    # contract follows torch.gather and commonly supplies an index tensor with
    # the same rank as x.
    if native is not None and dim == 0 and index.ndim == 1:
        return native
    return torch.gather(x, dim, index.to(torch.long))


def gcd(x1, x2):
    x1, x2 = torch.broadcast_tensors(x1, x2)
    dtype = x1.dtype
    if dtype == torch.int16:
        return torch.gcd(x1.to(torch.int32), x2.to(torch.int32)).to(dtype)
    if dtype == torch.int32:
        minimum = torch.iinfo(dtype).min
        minimum_mask = (x1 == minimum) | (x2 == minimum)
        safe_x1 = torch.where(minimum_mask, 0, x1).to(torch.int64)
        safe_x2 = torch.where(minimum_mask, 0, x2).to(torch.int64)
        ordinary = torch.gcd(safe_x1, safe_x2)
        other = torch.where(x1 == minimum, x2, x1).to(torch.int64)
        safe_other = torch.where(other == minimum, 0, other)
        lowest_bit = torch.bitwise_and(safe_other, -safe_other)
        boundary = torch.where(lowest_bit == 0, minimum, lowest_bit)
        return torch.where(minimum_mask, boundary, ordinary).to(dtype)
    minimum = torch.iinfo(dtype).min
    minimum_mask = (x1 == minimum) | (x2 == minimum)
    ordinary = torch.gcd(torch.where(minimum_mask, 0, x1), torch.where(minimum_mask, 0, x2))
    other = torch.where(x1 == minimum, x2, x1)
    safe_other = torch.where(other == minimum, 0, other)
    lowest_bit = torch.bitwise_and(safe_other, -safe_other)
    boundary = torch.where(lowest_bit == 0, minimum, lowest_bit)
    return torch.where(minimum_mask, boundary, ordinary)


def grid_sampler_3d(
    x, grid, interpolation_mode="bilinear", padding_mode="zeros", align_corners=False
):
    if interpolation_mode == "nearest" and padding_mode in ("zeros", "border"):
        # Match the reference nearest-index arithmetic in the caller's grid dtype.
        # FP16 coordinates exactly on a half-index can round differently after
        # promotion to FP32, which selects a different voxel on Ascend.
        n, channels, depth, height, width = x.shape
        size = grid.new_tensor((width, height, depth))
        if align_corners:
            coord = (grid + 1) * ((size - 1) / 2)
        else:
            coord = (grid + 1) * (size / 2) - grid.new_tensor(0.5)
        index = torch.round(coord).to(torch.long)
        if padding_mode == "border":
            index = torch.stack(
                (
                    index[..., 0].clamp(0, width - 1),
                    index[..., 1].clamp(0, height - 1),
                    index[..., 2].clamp(0, depth - 1),
                ),
                dim=-1,
            )
            valid = None
        else:
            valid = (
                (index[..., 0] >= 0)
                & (index[..., 0] < width)
                & (index[..., 1] >= 0)
                & (index[..., 1] < height)
                & (index[..., 2] >= 0)
                & (index[..., 2] < depth)
            )
            index = torch.stack(
                (
                    index[..., 0].clamp(0, width - 1),
                    index[..., 1].clamp(0, height - 1),
                    index[..., 2].clamp(0, depth - 1),
                ),
                dim=-1,
            )
        linear = index[..., 2] * height * width + index[..., 1] * width + index[..., 0]
        output = torch.gather(
            x.reshape(n, channels, -1),
            2,
            linear.reshape(n, 1, -1).expand(-1, channels, -1),
        ).reshape(n, channels, *grid.shape[1:4])
        if valid is not None:
            output = output * valid.unsqueeze(1).to(output.dtype)
        return output
    if interpolation_mode == "bilinear":
        # Compose trilinear interpolation explicitly.  Using the generic NPU
        # grid sampler changes FP16 coordinate rounding and accumulation order
        # on large volumes compared with the reference implementation.
        n, channels, depth, height, width = x.shape
        sizes = (width, height, depth)
        coords = []
        for axis, size in enumerate(sizes):
            value = grid[..., axis]
            if align_corners:
                value = (value + 1) * (value.new_tensor(float(size - 1)) / 2)
            else:
                value = (value + 1) * (value.new_tensor(float(size)) / 2) - value.new_tensor(0.5)
            if padding_mode == "reflection":
                if align_corners:
                    span = max(size - 1, 1)
                    reflected = torch.remainder(value, 2 * span)
                    value = torch.where(reflected <= span, reflected, 2 * span - reflected)
                else:
                    span = size
                    reflected = torch.remainder(value + value.new_tensor(0.5), 2 * span)
                    value = torch.where(
                        reflected <= span,
                        reflected - value.new_tensor(0.5),
                        2 * span - reflected - value.new_tensor(0.5),
                    ).clamp(0, size - 1)
            coords.append(value.to(torch.float32))
        x_coord, y_coord, z_coord = coords
        x0, y0, z0 = (torch.floor(coord).to(torch.long) for coord in coords)
        wx, wy, wz = (coord - base for coord, base in zip(coords, (x0, y0, z0), strict=True))
        compute = x.to(torch.float32)

        def sample(z_index, y_index, x_index):
            valid = (
                (z_index >= 0)
                & (z_index < depth)
                & (y_index >= 0)
                & (y_index < height)
                & (x_index >= 0)
                & (x_index < width)
            )
            z_index = z_index.clamp(0, depth - 1)
            y_index = y_index.clamp(0, height - 1)
            x_index = x_index.clamp(0, width - 1)
            linear = z_index * height * width + y_index * width + x_index
            value = torch.gather(
                compute.reshape(n, channels, -1),
                2,
                linear.reshape(n, 1, -1).expand(-1, channels, -1),
            ).reshape(n, channels, *grid.shape[1:4])
            if padding_mode == "zeros":
                value = value * valid.unsqueeze(1)
            return value

        v000 = sample(z0, y0, x0)
        v001 = sample(z0, y0, x0 + 1)
        v010 = sample(z0, y0 + 1, x0)
        v011 = sample(z0, y0 + 1, x0 + 1)
        v100 = sample(z0 + 1, y0, x0)
        v101 = sample(z0 + 1, y0, x0 + 1)
        v110 = sample(z0 + 1, y0 + 1, x0)
        v111 = sample(z0 + 1, y0 + 1, x0 + 1)
        wx, wy, wz = (weight.unsqueeze(1) for weight in (wx, wy, wz))
        c00 = v000 * (1 - wx) + v001 * wx
        c01 = v010 * (1 - wx) + v011 * wx
        c10 = v100 * (1 - wx) + v101 * wx
        c11 = v110 * (1 - wx) + v111 * wx
        c0 = c00 * (1 - wy) + c01 * wy
        c1 = c10 * (1 - wy) + c11 * wy
        output = c0 * (1 - wz) + c1 * wz
        return output.to(x.dtype)
    compute_x = _fp(x)
    compute_grid = _fp(grid)
    result = F.grid_sample(
        compute_x,
        compute_grid,
        mode=interpolation_mode,
        padding_mode=padding_mode,
        align_corners=align_corners,
    )
    return result.to(x.dtype) if result.dtype != x.dtype else result


def image_resize_normalize(x, mean, std, out_h=224, out_w=224, align_corners=False):
    dt = x.dtype
    y = F.interpolate(_fp(x), (out_h, out_w), mode="bilinear", align_corners=align_corners)
    return ((y - mean.to(y.dtype).view(1, -1, 1, 1)) / std.to(y.dtype).view(1, -1, 1, 1)).to(dt)


def scatter(data, dim, indices, updates, reduce=None):
    # The CANN scatter registration uses a different 1-D index contract and
    # silently reinterprets full-shape updates.  The public task follows
    # ``torch.scatter`` exactly, so keep the composition path for every shape.
    y = data.clone()
    idx = indices.to(torch.long)
    if reduce in (None, "update"):
        y.scatter_(dim, idx, updates)
    elif reduce == "add":
        y.scatter_add_(dim, idx, updates)
    elif reduce == "multiply":
        y.scatter_reduce_(dim, idx, updates, reduce="prod", include_self=True)
    elif reduce in ("amin", "amax"):
        y.scatter_reduce_(dim, idx, updates, reduce=reduce, include_self=True)
    else:
        raise ValueError(f"unsupported reduce mode {reduce}")
    return y


def unsorted_segment_sum(data, segment_ids, num_segments):
    if int(num_segments) < 0:
        raise ValueError("num_segments must be non-negative")
    if segment_ids.numel() != data.shape[0]:
        raise ValueError("segment_ids must index the first dimension of data")
    shape = (num_segments,) + tuple(data.shape[1:])
    compute_dtype = torch.float32 if data.dtype in (torch.float16, torch.bfloat16) else data.dtype
    values = data.to(compute_dtype)
    ids = segment_ids.to(torch.long)
    y = torch.zeros(shape, dtype=compute_dtype, device=data.device)
    # ``index_add_`` uses atomics on Ascend.  Sorting the short segment axis
    # and reducing each run gives the reference's deterministic accumulation
    # order for FP32 inputs while keeping every value on the NPU.
    if data.dtype == torch.float32:
        order = torch.argsort(ids, stable=True)
        sorted_ids = ids[order]
        sorted_values = values[order]
        for segment in range(int(num_segments)):
            selected = sorted_values[sorted_ids == segment]
            if selected.numel():
                y[segment] = selected.sum(dim=0)
    else:
        y.index_add_(0, ids, values)
    return y.to(data.dtype) if y.dtype != data.dtype else y


def add_rms_norm_dynamic_quant(x1, x2, gamma, epsilon=1e-6):
    # The fused CANN result rounds BF16/FP16 rows differently from the frozen
    # Golden contract on large prime-shaped batches.  Keep this route fully
    # compositional so the FP32 RMS and quantization order is deterministic.
    z = _fp(x1) + _fp(x2)
    add = z.to(x1.dtype)
    y = z / torch.sqrt(z.square().mean(-1, keepdim=True) + epsilon) * gamma.float()
    scale = y.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    return (y / scale).round().clamp(-128, 127).to(torch.int8), add, scale.squeeze(-1).float()


def aggregate_hidden(input, weight, mask=None):
    s, b, h = input.shape
    w = weight.shape[0]
    z = _fp(input).permute(1, 2, 0)
    z = F.pad(z, (w - 1, 0))
    y = F.conv1d(z, _fp(weight).t().unsqueeze(1), groups=h)
    y = y.permute(2, 0, 1).to(input.dtype)
    if mask is not None:
        y = y.masked_fill(~mask.to(torch.bool).transpose(0, 1).unsqueeze(-1), 0)
    return y


def aggregate_hidden_grad(grad_output, input, weight, mask=None):
    dt = grad_output.dtype
    go, x, w = _fp(grad_output), _fp(input), _fp(weight)
    if mask is not None:
        go = go.masked_fill(~mask.to(torch.bool).transpose(0, 1).unsqueeze(-1), 0)
    # Forward is causal with weight[W-1] applied to the current token, so the
    # reverse pass accumulates future output gradients in reverse weight order.
    gi = go * w[-1][None, None, :]
    for lag in range(1, w.shape[0]):
        if lag < go.shape[0]:
            gi[:-lag] += go[lag:] * w[-1 - lag][None, None, :]
    gw = torch.stack(
        [(go[i:] * x[: go.shape[0] - i]).sum((0, 1)) for i in range(w.shape[0] - 1, -1, -1)]
    )
    return gi.to(dt), gw.to(weight.dtype)


def attention_residual(v_stack, x, w, gamma, alpha, epsilon=1e-6):
    vf, xf = _fp(v_stack), _fp(x)
    gf, wf = _fp(gamma), _fp(w)
    k = vf / torch.sqrt(vf.square().mean(-1, keepdim=True) + epsilon) * gf
    scores = torch.einsum("nbtd,d->nbt", k, wf) / math.sqrt(vf.shape[-1])
    p = torch.softmax(scores, dim=0)
    y = (1 - alpha) * xf + alpha * torch.einsum("nbt,nbtd->btd", p, vf)
    return y.to(x.dtype)


def categorical_embedding_bag(indices, embedding_table, bias=None, mean_pool=False, padding_idx=-1):
    idx = indices.long()
    valid = idx != padding_idx
    safe = idx.masked_fill(~valid, 0)
    e = embedding_table[safe].float() * valid.unsqueeze(-1).float()
    y = e.sum(2)
    if mean_pool:
        y = y / valid.sum(2, keepdim=True).clamp_min(1).float()
    if bias is not None:
        y = y + bias.float().unsqueeze(0)
    return y.to(embedding_table.dtype)


def conv_2d(x, filter, bias, strides, pads, dilations=(1, 1)):
    work = _fp(x)
    weight = _fp(filter)
    padded = F.pad(work, (int(pads[2]), int(pads[3]), int(pads[0]), int(pads[1])))
    kh, kw = weight.shape[-2:]
    dh, dw = int(dilations[0]), int(dilations[1])
    sh, sw = int(strides[0]), int(strides[1])
    windows = padded.unfold(2, (kh - 1) * dh + 1, sh).unfold(3, (kw - 1) * dw + 1, sw)
    windows = windows[..., ::dh, ::dw]
    batch, channels, out_h, out_w = windows.shape[:4]
    columns = windows.permute(0, 1, 4, 5, 2, 3).reshape(
        batch, channels * kh * kw, out_h * out_w
    )
    weight_matrix = weight.reshape(weight.shape[0], -1).unsqueeze(0).expand(batch, -1, -1)
    result = torch.bmm(weight_matrix, columns).reshape(batch, weight.shape[0], out_h, out_w)
    if bias is not None:
        result = result + _fp(bias)[None, :, None, None]
    return result.to(x.dtype)


def conv_3d_backprop_filter(x, grad, strides, pads, dilations, groups=1, filter_size=None):
    if filter_size is None:
        raise ValueError("filter_size is required")
    size = tuple(filter_size)
    if len(pads) == 6:
        x = F.pad(x, (pads[4], pads[5], pads[2], pads[3], pads[0], pads[1]))
        padding = (0, 0, 0)
    else:
        padding = tuple(pads)
    result = torch.nn.grad.conv3d_weight(
        _fp(x),
        size,
        _fp(grad),
        stride=tuple(strides),
        padding=padding,
        dilation=tuple(dilations),
        groups=groups,
    )
    return result.to(x.dtype)


def depthwise_conv_2d(x, weight, bias, kernelSize, stride, padding, dilation, groups):
    if weight.ndim == 4:
        weight = weight[:, 0]
    if weight.ndim != 3:
        raise ValueError("depthwise weight must have shape [C, Kh, Kw]")
    if int(groups) != x.shape[1] or weight.shape[0] != x.shape[1]:
        raise ValueError("depthwise groups and weight channels must match input channels")
    # An explicit depthwise window reduction keeps the channel-local
    # accumulation order stable across Ascend convolution kernels.
    kh, kw = int(kernelSize[0]), int(kernelSize[1])
    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = int(dilation[0]), int(dilation[1])
    compute = _fp(x)
    padded = F.pad(compute, (pw, pw, ph, ph))
    windows = padded.unfold(2, (kh - 1) * dh + 1, sh).unfold(3, (kw - 1) * dw + 1, sw)
    windows = windows[..., ::dh, ::dw]
    result = (windows * _fp(weight)[None, :, None, None]).sum((-1, -2))
    if bias is not None:
        result = result + _fp(bias)[None, :, None, None]
    return result.to(x.dtype)


def dequant_swiglu_quant(
    x, weight_scale=None, activation_scale=None, quant_scale=None, activate_left=False
):
    z = x.float()
    if x.dtype == torch.int32:
        z = z * weight_scale.float() * activation_scale.float().unsqueeze(-1)
    h = z.shape[-1] // 2
    a, b = z[..., :h], z[..., h:]
    y = F.silu(a) * b if activate_left else F.silu(b) * a
    if quant_scale is not None:
        y = y * quant_scale.float()
    scale = (y.abs().amax(-1).float() / 127.0).clamp_min(1e-12)
    return (
        (y / scale.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8),
        scale.float(),
    )


def dilation_2d(
    x,
    filter,
    strides,
    rates,
    padding_mode="SAME",
    pads=(0, 0, 0, 0),
    ceil_mode=False,
    data_format="NHWC",
):
    nhwc = data_format == "NHWC"
    z = x.permute(0, 3, 1, 2) if nhwc else x
    filt = filter.permute(2, 0, 1) if nhwc else filter
    batch, channels, ih, iw = z.shape
    kh, kw = filt.shape[1:]
    sh, sw = strides[1:3]
    rh, rw = rates[1:3]
    eh, ew = (kh - 1) * rh + 1, (kw - 1) * rw + 1
    if padding_mode == "SAME":
        oh, ow = (ih + sh - 1) // sh, (iw + sw - 1) // sw
        ph, pw = max((oh - 1) * sh + eh - ih, 0), max((ow - 1) * sw + ew - iw, 0)
        z = F.pad(z, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=-float("inf"))
    else:
        if padding_mode != "VALID":
            z = F.pad(z, (pads[2], pads[3], pads[0], pads[1]), value=-float("inf"))
        oh, ow = (z.shape[-2] - eh + sh) // sh, (z.shape[-1] - ew + sw) // sw
    patches = F.unfold(z, (kh, kw), dilation=(rh, rw), stride=(sh, sw)).view(
        batch, channels, kh, kw, oh, ow
    )
    y = (patches + filt.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)).amax((2, 3))
    return y.permute(0, 2, 3, 1) if nhwc else y


_MX_DST_INFO = {
    35: ("float8_e5m2", 15, 5, 2),
    36: ("float8_e4m3fn", 8, 4, 3),
    40: ("float4_e2m1", 2, 2, 1),
    41: ("float4_e1m2", 0, 1, 2),
}
_MX_FP4_POS = {
    "float4_e2m1": (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0),
    "float4_e1m2": (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75),
}
_MX_FP8_FORMATS = {
    torch.float8_e4m3fn: (7, 3),
    torch.float8_e5m2: (15, 2),
    torch.float8_e8m0fnu: (127, 0),
}


def _mx_pow2(exp):
    e = exp.nan_to_num(nan=0.0, posinf=127.0, neginf=-127.0).to(torch.int32)
    bits = (e + 127).clamp(1, 254) << 23
    bits = torch.where(e == -127, torch.full_like(bits, 0x00400000), bits)
    val = bits.contiguous().view(torch.float32)
    val = torch.where(exp == -float("inf"), torch.zeros_like(val), val)
    val = torch.where(exp == float("inf"), torch.full_like(val, float("inf")), val)
    return torch.where(torch.isnan(exp), torch.full_like(val, float("nan")), val)


def _mx_to_fp8(t, dtype):
    _, mant_bits = _MX_FP8_FORMATS[dtype]
    bits = t.contiguous().view(torch.int32)
    abs_bits = bits & 0x7FFFFFFF
    if mant_bits == 0:
        return (abs_bits >> 23).to(torch.uint8).view(dtype)
    sign = (bits >> 31) & 1
    mant = abs_bits & 0x7FFFFF
    e = (abs_bits >> 23) - 127
    min_exp = 1 - _MX_FP8_FORMATS[dtype][0]
    normal = ((e.clamp_min(min_exp) + _MX_FP8_FORMATS[dtype][0]) << mant_bits) | (
        mant >> (23 - mant_bits)
    )
    sub_shift = (23 - e + min_exp - mant_bits).clamp_min(0)
    subnormal = ((1 << 23) + mant) >> sub_shift
    byte = torch.where(e >= min_exp, normal, subnormal)
    return ((sign << 7) | byte).to(torch.uint8).view(dtype)


def _mx_round(t, round_mode):
    if round_mode in ("rint", "even"):
        return torch.round(t)
    if round_mode in ("round", "nearest"):
        return torch.sign(t) * torch.floor(torch.abs(t) + 0.5)
    if round_mode == "floor":
        return torch.floor(t)
    if round_mode == "ceil":
        return torch.ceil(t)
    if round_mode == "trunc":
        return torch.trunc(t)
    raise RuntimeError(f"Unrecognized round mode: {round_mode}")


def _mx_shared_exp(amax, emax):
    abs_bits = amax.contiguous().view(torch.int32) & 0x7FFFFFFF
    exp = ((abs_bits >> 23) - 127).to(torch.float32) - emax
    exp = torch.where(torch.isnan(amax), torch.full_like(exp, float("nan")), exp)
    exp = torch.where(torch.isinf(amax), torch.full_like(exp, float("inf")), exp)
    return torch.where(amax == 0, torch.full_like(exp, -float("inf")), exp)


def _mx_encode_fp4(y, dtype_name, sign_mask=None):
    pos_vals = torch.tensor(_MX_FP4_POS[dtype_name], dtype=torch.float32, device=y.device)
    match = y.abs().unsqueeze(-1) == pos_vals
    codes = torch.argmax(match.to(torch.uint8), dim=-1).to(torch.uint8)
    sign = torch.signbit(y) if sign_mask is None else (torch.signbit(y) | sign_mask)
    codes = codes + torch.where(sign, 8, 0).to(torch.uint8)
    codes = codes.reshape(y.shape[:-1] + (y.shape[-1] // 2, 2))
    return codes[..., 0] | (codes[..., 1] << 4)


def dynamic_mx_quant(x, axis=-1, round_mode="rint", dst_type=40, blocksize=32):
    # The MX encoder requires contiguous storage on the CANN 9.2 wheel.  The
    # official generator intentionally includes strided views, so normalize
    # the layout before the composite arithmetic.
    x = x.contiguous()
    if not x.is_floating_point() or dst_type not in _MX_DST_INFO:
        raise RuntimeError("unsupported dynamic MX quantization input or destination type")
    dtype_name, ele_emax, exp_bits, mant_bits = _MX_DST_INFO[dst_type]
    dim = x.dim()
    axis = axis if axis >= 0 else axis + dim
    if not 0 <= axis < dim or blocksize <= 0 or blocksize % 32 or blocksize > 1024:
        raise RuntimeError("invalid dynamic MX quantization axis or blocksize")
    if x.dtype == torch.float32 and blocksize != 32:
        raise RuntimeError("float32 input only supports blocksize=32")
    if round_mode not in ("rint", "floor", "round"):
        raise RuntimeError("unsupported dynamic MX quantization round mode")
    if dtype_name.startswith("float4") and x.shape[-1] % 2:
        raise RuntimeError("FP4 quantization requires an even last dimension")
    xt = x.to(torch.float32).movedim(axis, -1)
    n = xt.shape[-1]
    n_blocks = (n + blocksize - 1) // blocksize
    if n_blocks * blocksize != n:
        xt = F.pad(xt, (0, n_blocks * blocksize - n))
    blocks = xt.unflatten(-1, (n_blocks, blocksize)).contiguous()
    amax = blocks.abs().amax(-1, keepdim=True)
    share_exp = _mx_shared_exp(amax, ele_emax)
    share_exp = torch.where(share_exp > 127, torch.full_like(share_exp, float("nan")), share_exp)
    share_exp = torch.where(share_exp < -127, torch.full_like(share_exp, -127.0), share_exp)
    mxscale_val = _mx_pow2(share_exp)
    ret = blocks / mxscale_val
    # Preserve the sign of values that round to zero.  The reference encodes
    # negative zero as the FP4 sign bit, while some Ascend reductions lose the
    # sign during the intermediate round/divide sequence.
    negative_input = torch.signbit(blocks)
    private_exp = torch.floor(torch.log2(torch.abs(ret) + (ret == 0).to(torch.float32)))
    min_exp = -(2 ** (exp_bits - 1)) + (exp_bits if dtype_name.startswith("float4") else 2)
    private_exp = private_exp.clamp_min(min_exp)
    ret = ret / _mx_pow2(private_exp) * (2**mant_bits)
    ret = _mx_round(ret, round_mode)
    ret = ret / (2**mant_bits) * _mx_pow2(private_exp)
    max_norm = _MX_FP4_POS[dtype_name][-1] if dtype_name.startswith("float4") else float(torch.finfo(getattr(torch, dtype_name)).max)
    ret = torch.nan_to_num(ret.clamp(-max_norm, max_norm), nan=0.0)
    ret = torch.where((ret == 0) & negative_input, -torch.zeros_like(ret), ret)
    y = ret.flatten(-2)[..., :n].movedim(-1, axis)
    sign_mask = negative_input.flatten(-2)[..., :n].movedim(-1, axis)
    y = _mx_encode_fp4(y, dtype_name, sign_mask) if dtype_name.startswith("float4") else _mx_to_fp8(y, getattr(torch, dtype_name))
    scale_val = mxscale_val.squeeze(-1).movedim(-1, axis)
    return y, _mx_to_fp8(scale_val, torch.float8_e8m0fnu)


def embedding_hash_table_lookup_or_insert(
    table_keys, table_values, keys, bucket_size, embedding_dim, filter_key_flag=False, filter_key=-1
):
    # Keep the table inputs immutable.  The task contract returns values and
    # insertion flags only, so an in-place hash-table update would make the
    # result depend on call order and diverge from the Golden implementation.
    tk = table_keys.reshape(-1).to(torch.int64)
    tv = table_values.reshape(int(bucket_size), -1).to(torch.float32)
    kq = keys.reshape(-1).to(torch.int64)
    n = kq.numel()
    b = int(bucket_size)
    d = int(embedding_dim)
    values = torch.zeros((n, d), dtype=torch.float32, device=table_values.device)
    flags = torch.zeros(n, dtype=torch.int32, device=table_values.device)
    if filter_key_flag:
        filtered = kq == int(filter_key)
    else:
        filtered = torch.zeros(n, dtype=torch.bool, device=keys.device)
    active = ~filtered
    slot = torch.where(active, torch.remainder(kq, b), torch.zeros_like(kq))
    occupied = tk >= 0
    hit = active & occupied[slot]
    values[hit] = tv[slot[hit]]
    flags[hit] = 2
    miss = active & ~occupied[slot]
    if bool(miss.any()):
        idx = torch.nonzero(miss, as_tuple=False).reshape(-1)
        winner = torch.full((b,), n, dtype=torch.int64, device=table_values.device)
        winner.scatter_reduce_(0, slot[idx], idx, reduce="amin", include_self=True)
        winning_idx = winner[slot[idx]]
        key_u = kq[winning_idx] & 0xFFFFFFFF
        seed = (key_u * 2654435761) & 0xFFFFFFFF
        j = (torch.arange(d, dtype=torch.int64, device=keys.device) * 2654435769) & 0xFFFFFFFF
        h = torch.bitwise_xor(seed.unsqueeze(1), j.unsqueeze(0))
        init = (h & 0x7FF).to(torch.float32) * (2.0 ** -10) - 1.0
        values[idx] = init
        flags[idx] = torch.where(winning_idx == idx, 1, 2).to(torch.int32)
    # The contract treats keys as a flat query list regardless of the input
    # tensor's rank.
    return values, flags


def engram_gate_fusion(
    keys,
    hidden_states,
    value,
    norm1_weight,
    norm2_weight,
    conv_norm_weight,
    conv_weight,
    conv_state=None,
    hc_mult=4,
    hidden_size=1024,
    kernel_size=4,
    dilation=3,
    norm_eps=1e-5,
):
    z = _fp(keys)
    q = _fp(hidden_states)
    v = _fp(value)
    n1 = (
        z
        / torch.sqrt(z.square().mean(-1, keepdim=True) + norm_eps)
        * norm1_weight.view(1, 1, hc_mult, -1)
    )
    n2 = (
        q
        / torch.sqrt(q.square().mean(-1, keepdim=True) + norm_eps)
        * norm2_weight.view(1, 1, hc_mult, -1)
    )
    gate = torch.sigmoid(
        (n1 * n2).sum(-1).div(math.sqrt(z.shape[-1])).abs().sqrt().mul((n1 * n2).sum(-1).sign())
    ).unsqueeze(-1)
    vg = gate * v.unsqueeze(2)
    B, L, H, D = vg.shape
    s = (kernel_size - 1) * dilation
    cn = (
        vg
        / torch.sqrt(vg.square().mean(-1, keepdim=True) + norm_eps)
        * conv_norm_weight.view(1, 1, H, D)
    )
    xx = cn.permute(0, 2, 3, 1).reshape(B, H * D, L)
    cat = torch.cat((conv_state.float(), xx), -1) if conv_state is not None else F.pad(xx, (s, 0))
    st = cat[..., -s:]
    yy = (
        F.silu(F.conv1d(cat, conv_weight.float(), dilation=dilation, groups=H * D))
        .reshape(B, H, D, L)
        .permute(0, 3, 1, 2)
    )
    return (vg + yy).to(value.dtype), st.to(value.dtype)


def fused_causal_conv1d(
    x,
    weight,
    conv_states,
    query_start_loc=None,
    cache_indices=None,
    num_accepted_tokens=None,
    num_computed_tokens=None,
    block_idx_first_scheduled_token=None,
    block_idx_last_scheduled_token=None,
    initial_state_idx=None,
    pad_slot_id=-1,
    max_query_len=-1,
    residual_connection=1,
    block_size=128,
    conv_mode=1,
    inplace=False,
    activation="none",
    run_mode=0,
):
    """Causal depthwise convolution with an explicit rolling state."""
    # The CANN fused registration has release-specific cache semantics and
    # diverges on long FP16 sequences.  Use the explicit contract-preserving
    # composite route below for deterministic state/output behavior.
    # Composite implementation matching the contract cache semantics.  ``weight`` is
    # [K, D] and ``conv_states`` is [slots, state_len, D], unlike the usual
    # depthwise Conv1d layout [D, 1, K].
    dtype = x.dtype
    flattened = x.ndim == 2
    if flattened:
        total, dim = x.shape[0], x.shape[1]
        seq_input = x
        if query_start_loc is None:
            raise ValueError("query_start_loc is required for 2-D fused causal convolution")
        batch = int(query_start_loc.numel()) - 1
    elif x.ndim == 3:
        batch, total, dim = x.shape
        seq_input = x.reshape(-1, dim)
        if query_start_loc is None:
            query_start_loc = torch.arange(
                0, (batch + 1) * total, total, device=x.device, dtype=torch.int32
            )
    else:
        raise ValueError("fused causal convolution expects a 2-D or 3-D input")
    if weight.ndim != 2 or weight.shape[1] != dim:
        raise ValueError("weight must have shape [kernel_width, hidden_size]")
    width = int(weight.shape[0])
    if conv_states.ndim != 3 or conv_states.shape[2] != dim:
        raise ValueError("conv_states must have shape [slots, state_len, hidden_size]")
    state_out = conv_states.clone()
    output = torch.zeros_like(seq_input)
    if query_start_loc.numel() != batch + 1:
        raise ValueError("query_start_loc must have batch + 1 entries")
    apc = block_idx_last_scheduled_token is not None
    for batch_index in range(batch):
        start = int(query_start_loc[batch_index].item())
        end = int(query_start_loc[batch_index + 1].item())
        seq_len = end - start
        if seq_len <= 0:
            continue
        if apc:
            if cache_indices is None or cache_indices.ndim != 2:
                raise ValueError("APC mode requires 2-D cache_indices")
            if block_idx_first_scheduled_token is None or initial_state_idx is None:
                raise ValueError("APC mode requires block and initial state indices")
            seq_completed_offset_token = int(num_computed_tokens[batch_index].item()) % int(block_size)
            seq_completed_offset = int(block_size) - seq_completed_offset_token
            seq_end_offset = (seq_len - seq_completed_offset) % int(block_size)
            last_full_block_token_index = seq_len - seq_end_offset
            if seq_end_offset == 0:
                last_full_block_token_index -= int(block_size)
            idx_first = int(block_idx_first_scheduled_token[batch_index].item())
            idx_last = int(block_idx_last_scheduled_token[batch_index].item())
            n_block_to_fill = idx_last - idx_first
            read_line = int(cache_indices[batch_index, int(initial_state_idx[batch_index].item())].item())
            write_line = int(cache_indices[batch_index, idx_last].item())
        elif cache_indices is not None:
            read_line = write_line = int(cache_indices[batch_index].item())
        else:
            read_line = write_line = batch_index
        if read_line == int(pad_slot_id):
            continue
        if read_line < 0 or read_line >= state_out.shape[0] or write_line < 0 or write_line >= state_out.shape[0]:
            raise IndexError("cache slot index is out of range")
        if num_computed_tokens is not None and int(num_computed_tokens[batch_index].item()) == 0:
            cached = torch.zeros((width - 1, dim), device=x.device, dtype=dtype)
            offset = 0
        elif num_accepted_tokens is not None:
            accepted = int(num_accepted_tokens[batch_index].item())
            if accepted < 1 or accepted > seq_len:
                raise ValueError("num_accepted_tokens must be within the sequence length")
            offset = accepted - 1
            cached = state_out[read_line, : offset + width - 1]
        else:
            offset = int(state_out.shape[1]) - (width - 1)
            cached = state_out[read_line]
        padded = torch.cat((cached, seq_input[start:end]), dim=0)
        cache_len = min(int(state_out.shape[1]), int(padded.shape[0]))
        state_out[write_line, -cache_len:] = padded[-cache_len:]
        conv_input = padded[offset:]
        if apc:
            for chunk in range(n_block_to_fill):
                boundary_idx = last_full_block_token_index - (n_block_to_fill - chunk - 1) * int(block_size)
                if boundary_idx <= 0:
                    raise ValueError("APC block indices do not match sequence length")
                prefix_line = int(cache_indices[batch_index, idx_first + chunk].item())
                state_out[prefix_line, -(width - 1) :] = conv_input[boundary_idx : boundary_idx + width - 1]
        # Use the contract's explicit window reduction.  CANN's depthwise
        # convolution kernel may accumulate FP16 products in a different
        # order from the reference for large hidden dimensions.
        windows = conv_input.to(torch.float32).unfold(0, width, 1)
        result = (
            windows * weight.to(torch.float32).transpose(0, 1).unsqueeze(0)
        ).sum(-1).to(dtype)
        if int(conv_mode) == 1:
            if num_computed_tokens is None:
                raise ValueError("num_computed_tokens is required for conv_mode=1")
            reset = min(max(width - 1 - int(num_computed_tokens[batch_index].item()), 0), seq_len)
            result[:reset] = 0
        if int(residual_connection):
            result = result + seq_input[start:end]
        if activation is not None and str(activation).lower() not in ("none", ""):
            if str(activation).lower() not in ("silu", "swish"):
                raise ValueError(f"unsupported activation {activation}")
            result = F.silu(result.to(torch.float32)).to(dtype)
        output[start:end] = result
        if inplace:
            seq_input[start:end] = result
    final_output = seq_input if inplace else output
    if not flattened:
        final_output = final_output.reshape(batch, total, dim)
    return final_output, state_out


def grouped_matmul(x, weight, bias=None, group_list=None, split_item=0, transpose_weight=False):
    ends = group_list.tolist() if isinstance(group_list, torch.Tensor) else list(group_list)
    starts = [0] + ends[:-1]
    ys = []
    for i, (s, e) in enumerate(zip(starts, ends)):
        product = torch.matmul(
            x[s:e].float(),
            weight[i].float().transpose(-1, -2) if transpose_weight else weight[i].float(),
        )
        if bias is not None:
            product = product + bias[i].float()
        ys.append(product.to(x.dtype))
    return ys if split_item in (0, 1) else [torch.cat(ys, 0)]


def grouped_matmul_swiglu_quant(x, weight, weight_scale, x_scale, group_list):
    native = _native(
        "npu_grouped_matmul_swiglu_quant",
        x,
        weight,
        weight_scale,
        x_scale,
        group_list,
    )
    if isinstance(native, (tuple, list)) and len(native) >= 2:
        return native[0], native[1]
    ys = grouped_matmul(x.float(), weight.float(), group_list=group_list, split_item=2)[0]
    ys = ys * x_scale.float().unsqueeze(-1)
    ends = group_list.tolist() if isinstance(group_list, torch.Tensor) else list(group_list)
    st = [0] + ends[:-1]
    out = []
    for i, (s, e) in enumerate(zip(st, ends)):
        out.append(ys[s:e] * weight_scale[i].float())
    y = (
        F.silu(torch.cat(out, 0)[..., : ys.shape[-1] // 2])
        * torch.cat(out, 0)[..., ys.shape[-1] // 2 :]
    )
    sc = y.abs().amax(-1).clamp_min(1e-12) / 127
    return (y / sc.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8), sc


def kv_cache_append(k_cache, v_cache, new_k, new_v, slot_mapping):
    ko, vo = k_cache.clone(), v_cache.clone()
    fk, fv = ko.reshape(-1, *ko.shape[2:]), vo.reshape(-1, *vo.shape[2:])
    for i, s in enumerate(slot_mapping.long().tolist()):
        fk[s] = new_k[i]
        fv[s] = new_v[i]
    return ko, vo


def mhc_sinkhorn(comb, iter_step=20, eps=1e-6):
    native = _native(
        "npu_mhc_sinkhorn", comb, eps=float(eps), num_iters=int(iter_step), out_flag=0
    )
    if isinstance(native, torch.Tensor):
        return native
    if isinstance(native, (tuple, list)) and native and isinstance(native[0], torch.Tensor):
        return native[0]
    z = torch.exp(comb - comb.amax(-1, keepdim=True))
    z = z / z.sum(-1, keepdim=True) + eps
    z = z / (z.sum(-2, keepdim=True) + eps)
    for _ in range(iter_step - 1):
        z = z / (z.sum(-1, keepdim=True) + eps)
        z = z / (z.sum(-2, keepdim=True) + eps)
    return z


def mhc_post_grad(grad_output, x, h_res, h_out, h_post):
    native = _native("npu_mhc_post_backward", grad_output, x, h_res, h_out, h_post)
    if isinstance(native, (tuple, list)) and len(native) >= 4:
        outputs = tuple(native[:4])
        if all(isinstance(value, torch.Tensor) for value in outputs):
            return outputs
    # Keep the full gradient path on the input NPU. Ascend does not expose
    # float64 kernels for this operator, so FP32 is the highest native compute
    # precision available on the target device.
    dy = grad_output.float()
    xx = x.float()
    hr = h_res.float()
    ho = h_out.float()
    hp = h_post.float()
    return (
        torch.matmul(hr, dy).to(x.dtype),
        torch.matmul(xx, dy.transpose(-2, -1)).to(h_res.dtype),
        (dy * hp.unsqueeze(-1)).sum(-2).to(x.dtype),
        (dy * ho.unsqueeze(-2)).sum(-1).to(h_res.dtype),
    )


def moe_gating_top_k_softmax(x, finished=None, k=1):
    p = F.softmax(x.float(), -1).to(x.dtype)
    _, idx = torch.topk(p, k, -1)
    vals = torch.gather(p, -1, idx)
    shape = idx.shape
    rows = (
        torch.arange(idx.numel(), device=x.device, dtype=torch.int32)
        .reshape(shape[-1], -1)
        .transpose(0, 1)
        .reshape(shape)
    )
    if finished is not None:
        idx = torch.where(finished.unsqueeze(-1), x.shape[-1], idx)
    return vals, idx.to(torch.int32), rows


def moe_re_routing(
    tokens, expert_token_num_per_rank, per_token_scales=None, expert_token_num_type=1, idx_type=0
):
    native = _native(
        "npu_moe_re_routing",
        tokens,
        expert_token_num_per_rank,
        per_token_scales,
        int(expert_token_num_type),
        int(idx_type),
    )
    if isinstance(native, (tuple, list)) and len(native) >= 4:
        return native[0], native[1], native[2].to(torch.int32), native[3]
    n, e = expert_token_num_per_rank.shape
    # Keep offset and permutation-index construction on the input device.
    # The metadata is small, but moving it to the host would synchronize every
    # invocation of this composite route.
    counts = expert_token_num_per_rank.to(device=tokens.device, dtype=torch.int64)
    src_counts = counts.reshape(-1)
    dst_counts = counts.t().reshape(-1)
    def ex(z):
        return torch.cat((z.new_zeros(1), z.cumsum(0)[:-1]))
    src_start = ex(src_counts)
    dst_start = ex(dst_counts).reshape(e, n).t().reshape(-1)
    block = torch.repeat_interleave(torch.arange(n * e, device=tokens.device), src_counts)
    dst = dst_start[block] + (
        torch.arange(tokens.shape[0], device=tokens.device) - src_start[block]
    )
    idx = torch.empty(tokens.shape[0], dtype=torch.int32, device=tokens.device)
    idx.scatter_(0, dst, torch.arange(tokens.shape[0], dtype=torch.int32, device=tokens.device))
    perm = tokens[idx]
    scales = (
        per_token_scales[idx]
        if per_token_scales is not None
        else torch.zeros(tokens.shape[0], dtype=torch.float32, device=tokens.device)
    )
    out_counts = expert_token_num_per_rank.sum(0).to(expert_token_num_per_rank.dtype)
    return perm, scales, idx, out_counts


def nms(boxes, scores, iou_threshold):
    # CANN exposes an NMS v4 kernel.  It returns a padded index tensor and the
    # valid count, so trim the result before adapting it to the task contract.
    native = _native(
        "npu_nms_v4",
        boxes,
        scores,
        int(boxes.shape[0]),
        float(iou_threshold),
        -float("inf"),
        False,
    )
    if isinstance(native, (tuple, list)) and len(native) >= 2:
        indices, count = native[0], native[1]
        if isinstance(indices, torch.Tensor) and isinstance(count, torch.Tensor):
            return indices[: int(count.item())].to(torch.long)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break
        b = boxes[i]
        rest = boxes[order[1:]]
        xx1 = torch.maximum(b[0], rest[:, 0])
        yy1 = torch.maximum(b[1], rest[:, 1])
        xx2 = torch.minimum(b[2], rest[:, 2])
        yy2 = torch.minimum(b[3], rest[:, 3])
        inter = (xx2 - xx1).clamp_min(0) * (yy2 - yy1).clamp_min(0)
        area = (b[2] - b[0]) * (b[3] - b[1])
        ar = (rest[:, 2] - rest[:, 0]) * (rest[:, 3] - rest[:, 1])
        iou = inter / (area + ar - inter + 1e-6)
        order = order[1:][iou <= iou_threshold]
    return (
        torch.stack(keep).long() if keep else torch.empty(0, dtype=torch.long, device=boxes.device)
    )


def q4_0_dequant_matmul(
    x, qweight, scales, out_features, in_features, block_size=32, quant_type="q4_0"
):
    blocks = qweight.to(torch.uint8).reshape(out_features, in_features // 32, 16)
    codes = torch.cat((blocks & 15, blocks >> 4), -1).reshape(out_features, in_features).float() - 8
    w = codes * scales.float().repeat_interleave(block_size, 1)
    return torch.matmul(x.float(), w.t()).to(x.dtype)


def quant_matmul(x1, x2, scale, offset=None, pertoken_scale=None, bias=None, output_dtype=None):
    a, b = x1, x2
    if a.dtype in (torch.int8, torch.int32) and b.dtype in (torch.int8, torch.int32):
        mm = torch.matmul(a.float(), b.float())
    else:
        mm = torch.matmul(a.float(), b.float())
    if bias is not None and bias.dtype == torch.int32:
        mm = mm + bias.float()
    y = mm * scale.float()
    if offset is not None:
        y = y + offset.float()
    if pertoken_scale is not None:
        y = y * pertoken_scale.float().unsqueeze(-1)
    if bias is not None and bias.dtype != torch.int32:
        y = y + bias.float()
    result_dtype = (
        torch.bfloat16 if output_dtype == "bfloat16"
        else torch.float16 if output_dtype in ("float16", None)
        else getattr(torch, output_dtype) if isinstance(output_dtype, str)
        else output_dtype
    )
    return y.to(result_dtype)


def roi_align(x, boxes, outputHeight, outputWidth, spatial_scale, sampling_ratio=-1, aligned=False):
    # Keep torchvision's reference arithmetic as an NPU tensor composition.
    # In particular, ROI coordinates are sampled in pixel space before the
    # four-neighbour interpolation.  Normalising the coordinates and calling
    # grid_sample changes the boundary and NaN/Inf behavior on Ascend.
    orig_dtype = x.dtype
    # torchvision's reference keeps the input accumulation dtype on the
    # non-autocast path.  Preserve that ordering for the official FP16/BF16
    # ROI cases while keeping the entire interpolation on the NPU.
    calc_dtype = x.dtype
    calc = x.to(calc_dtype)
    device = calc.device
    coords = boxes.to(calc_dtype)
    _, channels, height, width = calc.shape
    roi_batch = coords[:, 0].to(torch.long)
    offset = 0.5 if aligned else 0.0
    start_w = coords[:, 1] * float(spatial_scale) - offset
    start_h = coords[:, 2] * float(spatial_scale) - offset
    end_w = coords[:, 3] * float(spatial_scale) - offset
    end_h = coords[:, 4] * float(spatial_scale) - offset
    roi_width = end_w - start_w
    roi_height = end_h - start_h
    if not aligned:
        roi_width = roi_width.clamp_min(1.0)
        roi_height = roi_height.clamp_min(1.0)
    bin_h = roi_height / int(outputHeight)
    bin_w = roi_width / int(outputWidth)
    exact = int(sampling_ratio) > 0
    if exact:
        grid_h = grid_w = int(sampling_ratio)
        count = float(grid_h * grid_w)
        iy = torch.arange(grid_h, device=device)
        ix = torch.arange(grid_w, device=device)
        ymask = xmask = None
    else:
        grid_h_values = torch.ceil(roi_height / int(outputHeight))
        grid_w_values = torch.ceil(roi_width / int(outputWidth))
        grid_h = max(1, min(height, int(grid_h_values.max().item())))
        grid_w = max(1, min(width, int(grid_w_values.max().item())))
        count = (grid_h_values * grid_w_values).clamp_min(1)
        iy = torch.arange(grid_h, device=device)
        ix = torch.arange(grid_w, device=device)
        ymask = iy[None, :] < grid_h_values[:, None]
        xmask = ix[None, :] < grid_w_values[:, None]

    def sample(chunk):
        st, en = chunk
        sh, sw = start_h[st:en], start_w[st:en]
        bh, bw = bin_h[st:en], bin_w[st:en]
        y = sh[:, None, None] + torch.arange(outputHeight, device=device, dtype=calc_dtype)[None, :, None] * bh[:, None, None]
        y_divisor = grid_h if exact else grid_h_values[st:en]
        x_divisor = grid_w if exact else grid_w_values[st:en]
        y = y + (iy[None, None, :].to(calc_dtype) + 0.5) * (bh / y_divisor)[:, None, None]
        xx = sw[:, None, None] + torch.arange(outputWidth, device=device, dtype=calc_dtype)[None, :, None] * bw[:, None, None]
        xx = xx + (ix[None, None, :].to(calc_dtype) + 0.5) * (bw / x_divisor)[:, None, None]
        y = y.reshape(en - st, int(outputHeight), grid_h)
        xx = xx.reshape(en - st, int(outputWidth), grid_w)
        y = y.clamp_min(0)
        xx = xx.clamp_min(0)
        y_low = y.to(torch.long)
        x_low = xx.to(torch.long)
        y_high = torch.where(y_low >= height - 1, height - 1, y_low + 1)
        y_low = torch.where(y_low >= height - 1, height - 1, y_low)
        y = torch.where(y_low >= height - 1, y, y)
        x_high = torch.where(x_low >= width - 1, width - 1, x_low + 1)
        x_low = torch.where(x_low >= width - 1, width - 1, x_low)
        ly, lx = y - y_low, xx - x_low
        hy, hx = 1.0 - ly, 1.0 - lx
        batch_index = roi_batch[st:en]
        channel_index = torch.arange(channels, device=device)

        def gather(y_index, x_index):
            if ymask is not None:
                ym = ymask[st:en]
                xm = xmask[st:en]
                y_index = torch.where(ym[:, None, :], y_index, 0)
                x_index = torch.where(xm[:, None, :], x_index, 0)
            return calc[
                batch_index[:, None, None, None, None, None],
                channel_index[None, :, None, None, None, None],
                y_index[:, None, :, None, :, None],
                x_index[:, None, None, :, None, :],
            ]

        v1 = gather(y_low, x_low)
        v2 = gather(y_low, x_high)
        v3 = gather(y_high, x_low)
        v4 = gather(y_high, x_high)
        w1 = hy[:, None, :, None, :, None] * hx[:, None, None, :, None, :]
        w2 = hy[:, None, :, None, :, None] * lx[:, None, None, :, None, :]
        w3 = ly[:, None, :, None, :, None] * hx[:, None, None, :, None, :]
        w4 = ly[:, None, :, None, :, None] * lx[:, None, None, :, None, :]
        value = w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4
        if ymask is not None:
            value = torch.where(ymask[st:en, None, None, None, :, None], value, 0)
            value = torch.where(xmask[st:en, None, None, None, None, :], value, 0)
            divisor = count[st:en, None, None, None]
        else:
            divisor = count
        return value.sum((-1, -2)) / divisor

    parts = []
    for start in range(0, boxes.shape[0], 1):
        parts.append(sample((start, start + 1)))
    output = torch.cat(parts, dim=0) if parts else calc.new_empty((0, channels, outputHeight, outputWidth))
    return output.to(orig_dtype)


def scatter_block_update(input, indices, update):
    y = input.clone()
    if indices.numel() == 0:
        return y
    rows, cols = indices.to(torch.long).unbind(dim=1)
    # Official cases use distinct destinations.  A single advanced-index
    # assignment avoids tens of thousands of host-synchronized slice writes
    # for the large block-update cases.
    destinations = rows * input.shape[1] + cols
    if torch.unique(destinations).numel() == indices.shape[0]:
        y[rows, cols, :] = update.to(dtype=y.dtype)
        return y
    # Preserve last-write-wins behavior for malformed duplicate-index inputs.
    for i in range(indices.shape[0]):
        y[rows[i], cols[i], :] = update[i].to(dtype=y.dtype)
    return y


def strided_slice(
    x,
    begin,
    end,
    strides,
    begin_mask=0,
    end_mask=0,
    ellipsis_mask=0,
    shrink_axis_mask=0,
    new_axis_mask=0,
):
    ndim = x.dim()
    param_count = len(begin)
    ellipsis_pos = next((i for i in range(param_count) if ellipsis_mask & (1 << i)), None)
    new_count = sum(bool(new_axis_mask & (1 << i)) for i in range(param_count))
    if ellipsis_pos is None:
        ellipsis_dims = 0
    else:
        ellipsis_dims = max(0, ndim - (param_count - new_count - 1))

    indices = []
    input_dim = 0
    param = 0
    while input_dim < ndim or param < param_count:
        if param < param_count and new_axis_mask & (1 << param):
            indices.append(None)
            param += 1
            continue
        if ellipsis_pos is not None and param == ellipsis_pos:
            indices.extend([slice(None)] * ellipsis_dims)
            input_dim += ellipsis_dims
            param += 1
            continue
        if input_dim < ndim and param < param_count:
            size = x.shape[input_dim]
            b = int(begin[param])
            e = int(end[param])
            s = int(strides[param])
            if s == 0:
                raise ValueError("strides must be non-zero")
            if begin_mask & (1 << param):
                b = None
            if end_mask & (1 << param):
                e = None
            if shrink_axis_mask & (1 << param):
                if b is None:
                    b = 0 if s > 0 else size - 1
                if b < 0:
                    b += size
                indices.append(int(b))
            else:
                indices.append(slice(b, e, s))
            input_dim += 1
            param += 1
            continue
        if input_dim < ndim:
            indices.append(slice(None))
            input_dim += 1
        else:
            param += 1
    return x[tuple(indices)].clone()


def top_k(x, k, dim, largest=True):
    _, indices = torch.topk(x, k, dim=dim, largest=largest)
    return torch.gather(x, dim, indices), indices


def transpose(x, perm):
    native = _native("npu_transpose", x, tuple(perm))
    if isinstance(native, torch.Tensor):
        return native
    return x.permute(tuple(perm))


def unique(x, return_inverse=False):
    return torch.unique(x, return_inverse=return_inverse)


def weight_quant_batch_matmul(x, weight, antiquantScale, antiquantOffset=None, bias=None):
    w = weight.to(x.dtype)
    scale = antiquantScale.to(x.dtype)
    if antiquantOffset is not None:
        w = (w + antiquantOffset.to(x.dtype)) * scale
    else:
        w = w * scale
    y = torch.matmul(x.float(), w.float())
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)


def fft_conv(u, k_filter, bias):
    n = u.shape[-1]
    y = torch.fft.irfft(torch.fft.rfft(u, n=2 * n) * torch.fft.rfft(k_filter, n=2 * n), n=2 * n)[
        ..., :n
    ]
    return y + u * bias.view(1, -1, 1)


def gqa(query, key, value, scaleValue=-1.0, is_causal=False):
    b, s, h, d = query.shape
    hk = key.shape[2]
    g = h // hk
    q = query.float()
    k = key.float()
    v = value.float()
    out = torch.empty((b, s, h, value.shape[-1]), device=query.device, dtype=torch.float32)
    scale = d**-0.5 if scaleValue <= 0 else scaleValue
    for hh in range(h):
        score = torch.matmul(q[:, :, hh], k[:, :, hh // g].transpose(-1, -2)) * scale
        if is_causal:
            rows = torch.arange(s, device=q.device).unsqueeze(-1)
            cols = torch.arange(k.shape[1], device=q.device).unsqueeze(0)
            score = score.masked_fill(cols > rows + k.shape[1] - s, -torch.inf)
        out[:, :, hh] = torch.matmul(F.softmax(score, -1), v[:, :, hh // g])
    return out.to(query.dtype)


def linear_cross_entropy(hidden, weight, labels, reduction="mean", ignore_index=-100):
    return F.cross_entropy(
        torch.matmul(hidden.float(), weight.float().t()),
        labels.long(),
        reduction=reduction,
        ignore_index=ignore_index,
    ).reshape(1)


def lstm(
    x,
    weight_ih,
    weight_hh,
    inputSize,
    hiddenSize,
    numLayers=1,
    bias=True,
    batchFirst=False,
    dropout=0.0,
    bidirectional=False,
    projSize=0,
    bias_ih=None,
    bias_hh=None,
    weight_hr=None,
    h0=None,
    c0=None,
):
    if x.ndim != 3:
        raise ValueError("LSTM input must be a 3-D tensor")
    directions = 2 if bidirectional else 1
    if numLayers < 1:
        raise ValueError("numLayers must be positive")
    if len(weight_ih) < numLayers * directions or len(weight_hh) < numLayers * directions:
        raise ValueError("weight lists do not cover all layers and directions")
    if projSize and (weight_hr is None or len(weight_hr) < numLayers * directions):
        raise ValueError("projSize requires one projection matrix per layer and direction")
    if bias and (bias_ih is None or bias_hh is None):
        raise ValueError("bias=True requires bias_ih and bias_hh lists")
    seq = x.transpose(0, 1) if batchFirst else x
    compute_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    seq = seq.to(compute_dtype)
    batch = seq.shape[1]
    effective_hidden = int(projSize) if projSize else int(hiddenSize)
    expected_states = numLayers * directions
    if h0 is None:
        h_init = torch.zeros(expected_states, batch, effective_hidden, device=x.device, dtype=compute_dtype)
    else:
        h_init = h0.to(compute_dtype)
    if c0 is None:
        c_init = torch.zeros(expected_states, batch, hiddenSize, device=x.device, dtype=compute_dtype)
    else:
        c_init = c0.to(compute_dtype)
    if h_init.shape != (expected_states, batch, effective_hidden):
        raise ValueError("h0 has an incompatible shape")
    if c_init.shape != (expected_states, batch, hiddenSize):
        raise ValueError("c0 has an incompatible shape")
    layer_input = seq
    all_h, all_c = [], []
    for layer in range(numLayers):
        outputs = []
        for direction in range(directions):
            index = layer * directions + direction
            h = h_init[index]
            c = c_init[index]
            wi = weight_ih[index].to(device=x.device, dtype=compute_dtype)
            wh = weight_hh[index].to(device=x.device, dtype=compute_dtype)
            if wi.shape[0] < 4 * hiddenSize or wh.shape[0] < 4 * hiddenSize:
                raise ValueError("LSTM weight gate dimension must be 4 * hiddenSize")
            bi = (
                bias_ih[index].to(device=x.device, dtype=compute_dtype)
                if bias and bias_ih is not None
                else torch.zeros(4 * hiddenSize, device=x.device, dtype=compute_dtype)
            )
            bh = (
                bias_hh[index].to(device=x.device, dtype=compute_dtype)
                if bias and bias_hh is not None
                else torch.zeros(4 * hiddenSize, device=x.device, dtype=compute_dtype)
            )
            wr = (
                weight_hr[index].to(device=x.device, dtype=compute_dtype)
                if projSize and weight_hr is not None
                else None
            )
            indices = range(layer_input.shape[0] - 1, -1, -1) if direction else range(layer_input.shape[0])
            values = [None] * layer_input.shape[0]
            for t in indices:
                gates = torch.matmul(layer_input[t], wi[:, : layer_input.shape[-1]].transpose(-1, -2))
                gates = gates + torch.matmul(h, wh[:, : h.shape[-1]].transpose(-1, -2)) + bi + bh
                i, f, g, o = gates.chunk(4, dim=-1)
                c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
                h_full = torch.sigmoid(o) * torch.tanh(c)
                h = torch.matmul(h_full, wr.transpose(-1, -2)) if wr is not None else h_full
                values[t] = h
            outputs.append(torch.stack(values, dim=0))
            all_h.append(h)
            all_c.append(c)
        layer_input = torch.cat(outputs, dim=-1)
        if dropout and layer < numLayers - 1:
            # The golden contract uses eval-style deterministic inference.
            pass
    y = layer_input.to(x.dtype)
    if batchFirst:
        y = y.transpose(0, 1)
    return y, torch.stack(all_h).to(x.dtype), torch.stack(all_c).to(x.dtype)


def mla(
    q_nope,
    q_rope,
    k_nope,
    k_rope,
    v,
    numKVHeads=1,
    scaleValue=-1.0,
    inputLayout="BSND",
    is_causal=False,
):
    if inputLayout == "BNSD":
        q_nope, q_rope, k_nope, k_rope, v = [
            z.permute(0, 2, 1, 3) for z in (q_nope, q_rope, k_nope, k_rope, v)
        ]
    q = torch.cat((q_nope, q_rope), -1).float()
    k = torch.cat((k_nope, k_rope), -1).float()
    scale = q.shape[-1] ** -0.5 if scaleValue <= 0 else scaleValue
    out = []
    for h in range(q.shape[2]):
        sc = (
            torch.matmul(q[:, :, h], k[:, :, h // (q.shape[2] // k.shape[2])].transpose(-1, -2))
            * scale
        )
        if is_causal:
            q_len, k_len = sc.shape[-2:]
            q_rows = torch.arange(q_len, device=sc.device)
            k_cols = torch.arange(k_len, device=sc.device)
            sc = sc.masked_fill(k_cols[None] > q_rows[:, None] + k_len - q_len, -torch.inf)
        out.append(
            torch.matmul(F.softmax(sc, -1), v.float()[:, :, h // (q.shape[2] // k.shape[2])])
        )
    y = torch.stack(out, 2).to(q_nope.dtype)
    return y.permute(0, 2, 1, 3) if inputLayout == "BNSD" else y


def mla_prolog(
    token_x,
    w_dq,
    w_uq_qr,
    w_uk,
    w_dkv_kr,
    rmsnorm_gamma_cq,
    rmsnorm_gamma_ckv,
    rope_sin,
    rope_cos,
    n_heads,
    rmsnorm_epsilon_cq=1e-5,
    rmsnorm_epsilon_ckv=1e-5,
):
    # The fused registration drops sparse tail lanes on some 910 releases.
    # Use the explicit projection/RMSNorm/RoPE composition for deterministic
    # shape and value behavior.
    dt = token_x.dtype
    x = token_x.float()
    cq = x @ w_dq.float()
    cq = (
        rmsnorm_gamma_cq.float()
        * cq
        / torch.sqrt(cq.square().mean(-1, keepdim=True) + rmsnorm_epsilon_cq)
    )
    qr = (cq @ w_uq_qr.float()).reshape(*x.shape[:2], n_heads, -1)
    d = w_uk.shape[1]
    qc, rr = qr[..., :d], qr[..., d:]
    query = torch.einsum("bsnd,ndh->bsnh", qc, w_uk.float())
    def full_rope(value):
        cos = rope_cos.float()
        sin = rope_sin.float()
        if value.ndim == cos.ndim + 1:
            cos = cos.unsqueeze(2)
            sin = sin.unsqueeze(2)
        half = value.shape[-1] // 2
        rotated = torch.cat((-value[..., half:], value[..., :half]), dim=-1)
        return value * cos + rotated * sin

    query_rope = full_rope(rr)
    dkv = x @ w_dkv_kr.float()
    h = w_uk.shape[2]
    ckv = dkv[..., :h]
    kr = dkv[..., h:]
    ckv = (
        rmsnorm_gamma_ckv.float()
        * ckv
        / torch.sqrt(ckv.square().mean(-1, keepdim=True) + rmsnorm_epsilon_ckv)
    )
    krope = full_rope(kr)
    return query.to(dt), query_rope.to(dt), ckv.to(dt), krope.to(dt)


def selective_scan(u, delta, A, B_mat, C_mat, D_skip, z):
    uf, df, Af, Bf, Cf, Df, zf = [t.float() for t in (u, delta, A, B_mat, C_mat, D_skip, z)]
    h = torch.zeros((u.shape[0], u.shape[2], A.shape[1]), device=u.device)
    ys = []
    for t in range(u.shape[1]):
        h = (
            torch.exp(df[:, t, :, None] * Af) * h
            + (df[:, t] * uf[:, t])[:, :, None] * Bf[:, t, None, :]
        )
        ys.append((h * Cf[:, t, None, :]).sum(-1))
    return ((torch.stack(ys, 1) + Df * uf) * (zf * torch.sigmoid(zf))).to(u.dtype)


def sparse_flash_attention(
    query, key, value, sparseIndices, scaleValue, inputLayout="BSND", is_causal=False
):
    native = _native(
        "npu_sparse_flash_attention",
        query,
        key,
        value,
        sparseIndices,
        float(scaleValue),
        1,
        layout_query=inputLayout,
        layout_kv=inputLayout,
        sparse_mode=3 if is_causal else 0,
    )
    if isinstance(native, torch.Tensor):
        return native
    if inputLayout == "BSND":
        q, k, v = query, key, value
    else:
        q, k, v = [z.permute(0, 2, 1, 3) for z in (query, key, value)]
    idx = sparseIndices if inputLayout == "BSND" else sparseIndices.permute(0, 2, 1, 3)
    b, s, h, d = q.shape
    hk = k.shape[2]
    out = torch.zeros((b, s, h, v.shape[-1]), device=q.device, dtype=torch.float32)
    scale = scaleValue
    for hh in range(h):
        ids = idx[:, :, hh // (h // hk), :].long().clamp(0, k.shape[1] - 1)
        kk = k[:, :, hh // (h // hk)]
        vv = v[:, :, hh // (h // hk)]
        # ids is [B, Q_S, sparse_size].  Expand the key/value sequence over
        # query positions and gather along the sequence axis.  Gathering from
        # the original 3-D tensor with a 4-D index is rejected by aclnn.
        gathered = kk.unsqueeze(1).expand(-1, s, -1, -1).gather(
            2, ids.unsqueeze(-1).expand(-1, -1, -1, d)
        )
        gv = vv.unsqueeze(1).expand(-1, s, -1, -1).gather(
            2, ids.unsqueeze(-1).expand(-1, -1, -1, v.shape[-1])
        )
        prob = F.softmax((q[:, :, hh].unsqueeze(2) * gathered).sum(-1) * scale, -1)
        out[:, :, hh] = (prob.unsqueeze(-1) * gv).sum(2)
    out = out.to(query.dtype)
    return out if inputLayout == "BSND" else out.permute(0, 2, 1, 3)


def compressed_sparse_attention_core(
    query, compressed_kv, window_kv, compressed_indices, attn_sink, query_start=0, scaleValue=-1.0
):
    # Combine the fixed window and selected compressed entries in one softmax.
    b, s, h, d = query.shape
    scale = d**-0.5 if scaleValue <= 0 else scaleValue
    out = []
    start = max(0, query_start - 127)
    for t in range(s):
        pos = query_start + t
        ws = max(0, pos - 127) - start
        we = pos - start + 1
        raw = window_kv[:, ws:we]
        ids = compressed_indices[:, t].long()
        valid = (ids >= 0) & ((ids + 1) * 4 <= pos + 1)
        safe = ids.clamp(0, max(compressed_kv.shape[1] - 1, 0))
        comp = compressed_kv.gather(1, safe.unsqueeze(-1).expand(-1, -1, d))
        ent = torch.cat((raw, comp), 1)
        mask = torch.cat(
            (torch.ones(raw.shape[0], raw.shape[1], device=query.device, dtype=torch.bool), valid),
            1,
        )
        q = query[:, t].float()
        score = (q.unsqueeze(2) * ent.float().unsqueeze(1)).sum(-1) * scale
        score = score.masked_fill(~mask[:, None, :], -torch.inf)
        sink = attn_sink.float().to(query.device).view(1, -1, 1)
        m = torch.maximum(score.amax(-1, keepdim=True), sink)
        ww = torch.exp(score - m)
        den = ww.sum(-1, keepdim=True) + torch.exp(sink - m)
        out.append((ww / den).unsqueeze(-1).mul(ent.float().unsqueeze(1)).sum(2))
    result = torch.empty((b, s, h, d), dtype=query.dtype, device=query.device)
    for index, item in enumerate(out):
        result[:, index] = item.to(query.dtype)
    return result


def kimi_delta_attention(q, k, v, g, beta, initial_state, use_qk_l2norm=True, scaleValue=-1.0):
    dt = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    scale = q.shape[-1] ** -0.5 if scaleValue <= 0 else scaleValue
    if use_qk_l2norm:
        qf = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + 1e-6)
    qf *= scale
    state = initial_state.float().clone()
    ys = []
    for t in range(q.shape[1]):
        state = state * g[:, t].float().exp().unsqueeze(-1)
        pred = torch.sum(state * kf[:, t].unsqueeze(-1), dim=-2)
        corr = (vf[:, t] - pred) * beta[:, t].float().reshape(beta.shape[0], beta.shape[2], 1)
        state = state + kf[:, t].unsqueeze(-1) * corr.unsqueeze(-2)
        ys.append(torch.sum(state * qf[:, t].unsqueeze(-1), dim=-2))
    return torch.stack(ys, 1).to(dt), state


def lact_ttt_chunk(q, k, v, w1, w2, w3, lr, chunk_size=2048, use_muon=False, update_first=False):
    dt = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    qf = qf / (torch.linalg.vector_norm(qf, dim=-1, keepdim=True) + 1e-6)
    kf = kf / (torch.linalg.vector_norm(kf, dim=-1, keepdim=True) + 1e-6)
    W1, W2, W3 = w1.float().clone(), w2.float().clone(), w3.float().clone()
    q_bh = qf.permute(0, 2, 1, 3)
    k_bh = kf.permute(0, 2, 1, 3)
    v_bh = vf.permute(0, 2, 1, 3)
    lr_bh = lr.float().permute(0, 2, 1).unsqueeze(-1)
    outputs = []

    def row_normalize(weight):
        return weight / (torch.linalg.vector_norm(weight, dim=-1, keepdim=True) + 1e-6)

    def muon(grad):
        value = grad / (torch.linalg.vector_norm(grad, dim=(-2, -1), keepdim=True) + 1e-7)
        transposed = value.shape[-2] > value.shape[-1]
        if transposed:
            value = value.transpose(-2, -1)
        for _ in range(5):
            gram = value @ value.transpose(-2, -1)
            value = 3.4445 * value + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ value
        return value.transpose(-2, -1) if transposed else value

    def apply(x):
        return (F.silu(x @ W1.transpose(-1, -2)) * (x @ W3.transpose(-1, -2))) @ W2.transpose(-1, -2)

    def update(kk, vv, rates):
        nonlocal W1, W2, W3
        h1 = kk @ W1.transpose(-1, -2)
        h3 = kk @ W3.transpose(-1, -2)
        sig = torch.sigmoid(h1)
        s1 = h1 * sig
        u = s1 * h3
        d_out = -rates * vv
        d_w2 = d_out.transpose(-2, -1) @ u
        d_u = d_out @ W2
        d_h3 = d_u * s1
        d_h1 = d_u * h3 * (sig * (1.0 + h1 * (1.0 - sig)))
        d_w1 = d_h1.transpose(-2, -1) @ kk
        d_w3 = d_h3.transpose(-2, -1) @ kk
        if use_muon:
            d_w1, d_w2, d_w3 = muon(d_w1), muon(d_w2), muon(d_w3)
        W1 = row_normalize(W1 - d_w1)
        W2 = row_normalize(W2 - d_w2)
        W3 = row_normalize(W3 - d_w3)

    for start in range(0, q.shape[1], int(chunk_size)):
        end = min(start + int(chunk_size), q.shape[1])
        qq, kk = q_bh[:, :, start:end], k_bh[:, :, start:end]
        vv, rates = v_bh[:, :, start:end], lr_bh[:, :, start:end]
        if update_first:
            update(kk, vv, rates)
            outputs.append(apply(qq))
        else:
            outputs.append(apply(qq))
            update(kk, vv, rates)
    y = torch.cat(outputs, dim=2).permute(0, 2, 1, 3).contiguous()
    return y.to(dt), W1.to(dt), W2.to(dt), W3.to(dt)


def tensor_program_vm(program, init_regs):
    regs = init_regs.float().clone()
    p = program.long()
    for row in p:
        op, dst, a, b = (int(v.item()) for v in row[:4])
        op %= 8
        dst %= regs.shape[0]
        a %= regs.shape[0]
        b %= regs.shape[0]
        av, bv = regs[a], regs[b]
        if op == 0:
            regs[dst] = (av + bv).clamp(-10000, 10000)
        elif op == 1:
            regs[dst] = (av * bv).clamp(-10000, 10000)
        elif op == 2:
            regs[dst] = av.clamp_min(0)
        elif op == 3:
            regs[dst] = av.mean().expand_as(av)
        elif op == 4:
            regs[dst] = torch.maximum(av, bv)
        elif op == 5:
            regs[dst] = torch.roll(av, 1, 0)
        elif op == 6:
            regs[dst] = (regs[dst] + av * bv).clamp(-10000, 10000)
        else:
            regs[dst] = av.clone()
    return regs.to(init_regs.dtype)


def flash_attention_score_grad_enhance(
    query,
    key,
    value,
    dy,
    head_num,
    input_layout="TND",
    pse=None,
    padding_mask=None,
    atten_mask=None,
    softmax_max=None,
    softmax_sum=None,
    softmax_in=None,
    attention_in=None,
    sink_tensor=None,
    query_rope=None,
    key_rope=None,
    scale_value=1.0,
    scale=None,
    keep_prob=1.0,
    pre_tokens=(1 << 31) - 1,
    next_tokens=(1 << 31) - 1,
    inner_precise=0,
    prefix=None,
    actual_seq_qlen=None,
    actual_seq_kvlen=None,
    sparse_mode=0,
    sink_num=0,
    pse_type=1,
    softmaxInLayout="",
    q_start_idx=None,
    kv_start_idx=None,
    **kwargs,
):
    native = _native(
        "npu_fused_attention_score_grad",
        query, key, value, dy, head_num,
        input_layout=input_layout, pse=pse, padding_mask=padding_mask,
        atten_mask=atten_mask,
        scale_value=float(scale if scale is not None else scale_value),
        keep_prob=float(keep_prob), pre_tokens=int(pre_tokens),
        next_tokens=int(next_tokens), inner_precise=int(inner_precise),
        actual_seq_qlen=actual_seq_qlen, actual_seq_kvlen=actual_seq_kvlen,
        sparse_mode=int(sparse_mode),
    )
    if isinstance(native, (tuple, list)) and len(native) >= 3:
        tensors = [item for item in native if isinstance(item, torch.Tensor)]
        if len(tensors) >= 3:
            return tuple(tensors[:3])
    # The composite matmul route must respect the attention layout.  TND is
    # packed as [token, head, dim], while BSND is [batch, token, head, dim].
    # Computing ``q @ k.T`` on the raw tensors treats the token axis as a
    # batch axis and produces invalid shapes for non-fused CANN releases.
    calc_dtype = torch.float32 if query.dtype in (torch.float16, torch.bfloat16) else query.dtype
    q, k, v, grad = (
        query.to(calc_dtype),
        key.to(calc_dtype),
        value.to(calc_dtype),
        dy.to(calc_dtype),
    )
    query_dim, key_dim = query.shape[-1], key.shape[-1]
    if isinstance(query_rope, torch.Tensor) and query_rope.numel():
        q = torch.cat((q, query_rope.to(calc_dtype)), dim=-1)
    if isinstance(key_rope, torch.Tensor) and key_rope.numel():
        k = torch.cat((k, key_rope.to(calc_dtype)), dim=-1)
    effective_scale = float(scale if scale is not None else scale_value)
    mode = int(sparse_mode)
    if mode not in (0, 2, 3, 4):
        raise ValueError("sparse_mode must be 0, 2, 3 or 4")
    pre = int(pre_tokens)
    nxt = int(next_tokens)
    sink_rows = int(sink_num or 0) * 64 if input_layout == "TND" else 0

    def sequence_lengths(value, total, batch):
        if value is None:
            return [int(total)] if batch == 1 else [int(total) // batch] * batch
        vals = [int(item) for item in value]
        if len(vals) > 1 and all(a <= b for a, b in zip(vals, vals[1:])) and vals[-1] == int(total):
            return [vals[0]] + [b - a for a, b in zip(vals, vals[1:])]
        if sum(vals) == int(total):
            return vals
        raise ValueError("actual sequence lengths do not cover the packed tensor")

    def one_sequence(qs, ks, vs, dys, mask=None):
        qlen, hq, _ = qs.shape
        klen, hk, _ = ks.shape
        if hq % hk:
            raise ValueError("query heads must be divisible by key heads")
        dq = torch.zeros_like(qs)
        dk = torch.zeros_like(ks)
        dv = torch.zeros_like(vs)
        rows = torch.arange(qlen, device=qs.device).view(-1, 1)
        cols = torch.arange(klen, device=qs.device).view(1, -1)
        if mode == 2:
            blocked = cols > rows
        elif mode == 3:
            blocked = cols > klen - qlen + rows
        elif mode == 4:
            center = klen - qlen + rows
            blocked = (cols < center - pre) | (cols > center + nxt)
        else:
            blocked = None
        for head in range(hq):
            kv_head = head // (hq // hk)
            kh, vh = ks[:, kv_head], vs[:, kv_head]
            for q0 in range(0, qlen, 256):
                q1 = min(q0 + 256, qlen)
                qh, dyh = qs[q0:q1, head], dys[q0:q1, head]
                score = (qh @ kh.transpose(-1, -2)) * effective_scale
                if blocked is not None:
                    score = score.masked_fill(blocked[q0:q1], -torch.inf)
                if mask is not None:
                    score = score.masked_fill(mask.to(torch.bool)[q0:q1], -torch.inf)
                probs = torch.softmax(score, dim=-1)
                dv[:, kv_head] += probs.transpose(-1, -2) @ dyh
                ds = dyh @ vh.transpose(-1, -2)
                ds = probs * (ds - (ds * probs).sum(-1, keepdim=True))
                dq[q0:q1, head] = (ds @ kh) * effective_scale
                dk[:, kv_head] += (ds.transpose(-1, -2) @ qh) * effective_scale
        return dq, dk, dv

    if input_layout == "TND":
        q_lengths = sequence_lengths(actual_seq_qlen, q.shape[0], len(actual_seq_qlen or [1]))
        ordinary_k_total = k.shape[0] - sink_rows
        k_lengths = sequence_lengths(actual_seq_kvlen, ordinary_k_total, len(q_lengths))
        if len(q_lengths) != len(k_lengths):
            raise ValueError("query and key sequence length lists must match")
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        qoff, koff = 0, sink_rows
        sink_k = k[:sink_rows] if sink_rows else None
        sink_v = v[:sink_rows] if sink_rows else None
        for qlen, klen in zip(q_lengths, k_lengths):
            qs = q[qoff : qoff + qlen]
            ks = k[koff : koff + klen]
            vs = v[koff : koff + klen]
            dys = grad[qoff : qoff + qlen]
            if sink_k is not None:
                ks = torch.cat((sink_k, ks), dim=0)
                vs = torch.cat((sink_v, vs), dim=0)
            dqs, dks, dvs = one_sequence(qs, ks, vs, dys)
            dq[qoff : qoff + qlen] = dqs
            if sink_rows:
                dk[:sink_rows] += dks[:sink_rows]
                dv[:sink_rows] += dvs[:sink_rows]
                dk[koff : koff + klen] += dks[sink_rows:]
                dv[koff : koff + klen] += dvs[sink_rows:]
            else:
                dk[koff : koff + klen] += dks
                dv[koff : koff + klen] += dvs
            qoff += qlen
            koff += klen
    elif input_layout == "BSND":
        batch, qlen = q.shape[:2]
        klen = k.shape[1]
        dq = torch.zeros_like(q)
        dk = torch.zeros_like(k)
        dv = torch.zeros_like(v)
        for b in range(batch):
            dqs, dks, dvs = one_sequence(q[b], k[b], v[b], grad[b])
            dq[b], dk[b], dv[b] = dqs, dks, dvs
    else:
        raise ValueError("input_layout must be TND or BSND")
    return (
        dq[..., :query_dim].to(query.dtype),
        dk[..., :key_dim].to(key.dtype),
        dv[..., : value.shape[-1]].to(value.dtype),
    )


def _sparse_lightning_composite(
    query,
    key,
    query_index,
    key_index,
    weights,
    topk_index,
    scale_value=1.0,
    layout="TND",
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    sparse_mode=3,
):
    """Device-side composite implementation for the lightning-indexer KL gradient.

    The CANN fused registration is preferred by the public entrypoint.  This
    route mirrors its mathematical contract with regular gather, matmul,
    softmax, and autograd primitives, so it remains executable on NPU when a
    release does not expose the fused symbol.
    """
    if layout not in ("TND", "BSND") or int(sparse_mode) not in (0, 3):
        raise ValueError("supported layouts are TND/BSND and sparse modes are 0/3")
    def segment_lengths(value, total):
        if value is None:
            return [int(total)]
        vals = value.detach().reshape(-1).tolist() if isinstance(value, torch.Tensor) else list(value)
        vals = [int(item) for item in vals]
        if len(vals) > 1 and all(a <= b for a, b in zip(vals, vals[1:])) and vals[-1] == int(total):
            return [vals[0]] + [b - a for a, b in zip(vals, vals[1:])]
        return vals or [int(total)]
    if layout == "TND":
        q_total, k_total = query.shape[0], key.shape[0]
        q_lens = segment_lengths(actual_seq_lengths_query, q_total)
        k_lens = segment_lengths(actual_seq_lengths_key, k_total)
        if len(q_lens) != len(k_lens) or sum(q_lens) != q_total or sum(k_lens) != k_total:
            raise ValueError("TND sequence lengths must cover query and key")
    else:
        q_lens = [query.shape[1]] * query.shape[0] if actual_seq_lengths_query is None else [int(v) for v in actual_seq_lengths_query]
        k_lens = [key.shape[1]] * key.shape[0] if actual_seq_lengths_key is None else [int(v) for v in actual_seq_lengths_key]
        if len(q_lens) != query.shape[0] or len(k_lens) != key.shape[0]:
            raise ValueError("BSND sequence lengths must match batch")
    dqi = torch.zeros_like(query_index, dtype=torch.float32)
    dki = torch.zeros_like(key_index, dtype=torch.float32)
    dw = torch.zeros_like(weights, dtype=torch.float32)
    total_loss = query.new_zeros((), dtype=torch.float32)
    q_offset = k_offset = 0
    n_q, n_k, n_i = query.shape[-2], key.shape[-2], query_index.shape[-2]
    if n_q % n_k or n_i % n_k:
        raise ValueError("query and indexer heads must be divisible by KV heads")
    q_group, i_group = n_q // n_k, n_i // n_k
    for batch, (qlen, klen) in enumerate(zip(q_lens, k_lens)):
        if layout == "TND":
            q = query[q_offset : q_offset + qlen]
            k = key[k_offset : k_offset + klen]
            qi = query_index[q_offset : q_offset + qlen].detach().float().requires_grad_(True)
            ki = key_index[k_offset : k_offset + klen].detach().float().requires_grad_(True)
            ww = weights[q_offset : q_offset + qlen].detach().float().requires_grad_(True)
            idx = topk_index[q_offset : q_offset + qlen]
            oq, ok, ow = dqi[q_offset : q_offset + qlen], dki[k_offset : k_offset + klen], dw[q_offset : q_offset + qlen]
            q_offset += qlen
            k_offset += klen
        else:
            q = query[batch, :qlen]
            k = key[batch, :klen]
            qi = query_index[batch, :qlen].detach().float().requires_grad_(True)
            ki = key_index[batch, :klen].detach().float().requires_grad_(True)
            ww = weights[batch, :qlen].detach().float().requires_grad_(True)
            idx = topk_index[batch, :qlen]
            oq, ok, ow = dqi[batch, :qlen], dki[batch, :klen], dw[batch, :qlen]
        if qlen == 0 or klen == 0:
            continue
        qf, kf = q.float(), k.float()
        for head in range(n_k):
            raw = idx[:, head].long()
            valid = (raw >= 0) & (raw < klen)
            safe = raw.clamp(0, klen - 1)
            if int(sparse_mode) == 3:
                row = torch.arange(qlen, device=query.device).view(-1, 1)
                causal_limit = klen - qlen + row + 1
                valid = valid & (safe < causal_limit)
            nonempty = valid.any(dim=-1, keepdim=True)
            selected_k = kf[:, head][safe]
            q_part = qf[:, head * q_group : (head + 1) * q_group]
            score = (q_part.unsqueeze(2) * selected_k.unsqueeze(1)).sum(-1) * float(scale_value)
            score = score.masked_fill(~valid.unsqueeze(1), -float("inf"))
            score = torch.where(nonempty.unsqueeze(1), score, torch.zeros_like(score))
            p = torch.softmax(score, dim=-1).mean(1) * valid
            qi_part = qi[:, head * i_group : (head + 1) * i_group]
            ki_head = min(head, ki.shape[1] - 1)
            selected_ki = ki[:, ki_head][safe]
            dots = (qi_part.unsqueeze(2) * selected_ki.unsqueeze(1)).sum(-1)
            importance = (dots.clamp_min(0) * ww[:, head * i_group : (head + 1) * i_group].unsqueeze(-1)).sum(1)
            importance = importance.masked_fill(~valid, -float("inf"))
            importance = torch.where(nonempty, importance, torch.zeros_like(importance))
            pred = torch.softmax(importance, dim=-1) * valid
            p_safe, pred_safe = p.clamp_min(1e-8), pred.clamp_min(1e-8)
            loss_h = (p_safe * (p_safe.log() - pred_safe.log()) * valid).sum()
            grads = torch.autograd.grad(loss_h, (qi, ki, ww), allow_unused=True, retain_graph=True)
            if grads[0] is not None:
                oq[:, head * i_group : (head + 1) * i_group] += grads[0][:, head * i_group : (head + 1) * i_group].detach()
            if grads[1] is not None:
                # Autograd has already accumulated the repeated ``safe``
                # gathers back into the full key-index gradient.  A second
                # index_add would use qlen indices with klen source rows.
                ok[:, ki_head] += grads[1][:, ki_head].detach()
            if grads[2] is not None:
                ow[:, head * i_group : (head + 1) * i_group] += grads[2][:, head * i_group : (head + 1) * i_group].detach()
            total_loss = total_loss + loss_h.detach()
    return dqi, dki, dw, total_loss



def sparse_lightning_indexer_grad_kl_loss_enhance(
    query,
    key,
    query_index,
    key_index,
    weights,
    topk_index,
    softmax_max=None,
    softmax_sum=None,
    query_rope=None,
    key_rope=None,
    scale_value=1.0,
    layout="TND",
    actual_seq_lengths_query=None,
    actual_seq_lengths_key=None,
    sparse_mode=3,
    deterministic=True,
    sparse_block_size=1,
    **kwargs,
):
    dqi, dki, dw, loss = _sparse_lightning_composite(
        query,
        key,
        query_index,
        key_index,
        weights,
        topk_index,
        scale_value=scale_value,
        layout=layout,
        actual_seq_lengths_query=actual_seq_lengths_query,
        actual_seq_lengths_key=actual_seq_lengths_key,
        sparse_mode=sparse_mode,
    )
    return dqi.to(query_index.dtype), dki.to(key_index.dtype), dw.to(weights.dtype), loss.reshape(1)


__all__ = [
    name for name, value in globals().items() if callable(value) and not name.startswith("_")
]

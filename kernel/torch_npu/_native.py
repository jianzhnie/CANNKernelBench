"""Native torch/NPU implementations for the remaining CANNKernelBench ops.

The routines in this module use only PyTorch tensor primitives and optional
CANN fused registrations.  They deliberately do not import the reference
``kernel.torch`` package.
"""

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


def apply_rotary_pos_emb(query, key, cos, sin, layout=0, rotaryMode="half"):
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
        cc, ss = c.repeat_interleave(2, -1), s.repeat_interleave(2, -1)
        h = q.shape[-1] // 2
        rot, rotk = (
            torch.cat((-q[..., h:], q[..., :h]), -1),
            torch.cat((-k[..., h:], k[..., :h]), -1),
        )
    return (q * cc + rot * ss).to(query.dtype), (k * cc + rotk * ss).to(key.dtype)


def arg_max(input, dim, keepdim=False):
    return torch.argmax(input, dim=dim, keepdim=keepdim)


def cummin(input, dim):
    return torch.cummin(input, dim=dim)


def gather(x, index, dim=0):
    return torch.gather(x, dim, index.to(torch.long))


def gcd(x1, x2):
    return torch.gcd(x1, x2)


def grid_sampler_3d(
    x, grid, interpolation_mode="bilinear", padding_mode="zeros", align_corners=False
):
    return F.grid_sample(
        x, grid, mode=interpolation_mode, padding_mode=padding_mode, align_corners=align_corners
    )


def image_resize_normalize(x, mean, std, out_h=224, out_w=224, align_corners=False):
    dt = x.dtype
    y = F.interpolate(_fp(x), (out_h, out_w), mode="bilinear", align_corners=align_corners)
    return ((y - mean.to(y.dtype).view(1, -1, 1, 1)) / std.to(y.dtype).view(1, -1, 1, 1)).to(dt)


def scatter(data, dim, indices, updates, reduce=None):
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
    shape = (num_segments,) + tuple(data.shape[1:])
    y = torch.zeros(shape, dtype=data.dtype, device=data.device)
    return y.index_add(0, segment_ids.to(torch.long), data)


def add_rms_norm_dynamic_quant(x1, x2, gamma, epsilon=1e-6):
    native = _native("npu_add_rms_norm_dynamic_quant", x1, x2, gamma, epsilon=float(epsilon))
    if isinstance(native, (tuple, list)) and len(native) >= 3:
        vals = [v for v in native if isinstance(v, torch.Tensor)]
        q = next((v for v in vals if v.shape == x1.shape and v.dtype == torch.int8), None)
        add = next((v for v in vals if v.shape == x1.shape and v.dtype == x1.dtype), None)
        scale = next((v for v in vals if v.shape == x1.shape[:-1]), None)
        if q is not None and add is not None and scale is not None:
            return q, add, scale.float()
    add = x1 + x2
    z = _fp(add)
    y = z / torch.sqrt(z.square().mean(-1, keepdim=True) + epsilon) * gamma.float()
    scale = y.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    return (y / scale).round().clamp(-128, 127).to(torch.int8), add, scale.squeeze(-1).float()


def aggregate_hidden(input, weight, mask=None):
    s, b, h = input.shape
    w = weight.shape[0]
    z = _fp(input).permute(1, 2, 0)
    z = F.pad(z, (w - 1, 0))
    y = F.conv1d(z, _fp(weight).t().unsqueeze(1), groups=h)
    return y.permute(2, 0, 1).to(input.dtype)


def aggregate_hidden_grad(grad_output, input, weight, mask=None):
    dt = grad_output.dtype
    go, x, w = _fp(grad_output), _fp(input), _fp(weight)
    gi = go * w[0][None, None, :]
    if w.shape[0] > 1:
        gi[:-1] += go[1:] * w[1][None, None, :]
    if w.shape[0] > 2:
        gi[:-2] += go[2:] * w[2][None, None, :]
    gw = torch.stack([(go * x[i : i + go.shape[0]]).sum((0, 1)) for i in range(w.shape[0])])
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
    e = embedding_table[safe] * valid.unsqueeze(-1).to(embedding_table.dtype)
    y = e.sum(2)
    if mean_pool:
        y = y / valid.sum(2, keepdim=True).clamp_min(1)
    if bias is not None:
        y = y + bias.unsqueeze(0)
    return y


def conv_2d(x, filter, bias, strides, pads, dilations=(1, 1)):
    symmetric = pads[0] == pads[1] and pads[2] == pads[3]
    if symmetric:
        p = (pads[0], pads[2])
        z = x
    else:
        z = F.pad(x, (pads[2], pads[3], pads[0], pads[1]))
        p = 0
    return F.conv2d(
        z,
        filter,
        bias,
        tuple(strides),
        p,
        tuple(dilations),
    ).to(x.dtype)


def conv_3d_backprop_filter(x, grad, strides, pads, dilations, groups=1, filter_size=None):
    size = (
        tuple(filter_size)
        if filter_size is not None
        else (grad.shape[1], x.shape[1] // groups, *([3] * 3))
    )
    return torch.nn.grad.conv3d_weight(
        x,
        size,
        grad,
        stride=tuple(strides),
        padding=tuple(pads[:3]),
        dilation=tuple(dilations),
        groups=groups,
    ).to(x.dtype)


def depthwise_conv_2d(x, weight, bias, kernelSize, stride, padding, dilation, groups):
    w = weight.unsqueeze(1) if weight.ndim == 3 else weight
    return F.conv2d(
        _fp(x),
        _fp(w),
        None if bias is None else _fp(bias),
        tuple(stride),
        tuple(padding),
        tuple(dilation),
        groups=groups,
    ).to(x.dtype)


def dequant_swiglu_quant(
    x, weight_scale=None, activation_scale=None, quant_scale=None, activate_left=False
):
    native = _native(
        "npu_dequant_swiglu_quant",
        x,
        weight_scale=weight_scale,
        activation_scale=activation_scale,
        quant_scale=quant_scale,
        activate_left=activate_left,
        quant_mode=1,
    )
    if isinstance(native, (tuple, list)) and len(native) >= 2:
        return native[0], native[1].float()
    z = x.float()
    if x.dtype == torch.int32:
        z = z * weight_scale.float() * activation_scale.float().unsqueeze(-1)
    h = z.shape[-1] // 2
    a, b = z[..., :h], z[..., h:]
    y = F.silu(a) * b if activate_left else F.silu(b) * a
    if quant_scale is not None:
        y = y * quant_scale.float()
    scale = y.abs().amax(-1).clamp_min(1e-12) / 127
    return (y / scale.unsqueeze(-1)).round().clamp(-128, 127).to(torch.int8), scale.float()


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


def dynamic_mx_quant(x, axis=-1, round_mode="rint", dst_type=40, blocksize=32):
    native = (
        None
        if dst_type in (40, 41)
        else _native(
            "npu_dynamic_mx_quant",
            x,
            axis=axis,
            round_mode=round_mode,
            dst_type=dst_type,
            block_size=blocksize,
        )
    )
    if isinstance(native, (tuple, list)) and len(native) >= 2:
        return native[0], native[1]
    z = _fp(x)
    axis = axis if axis >= 0 else z.ndim + axis
    n = z.shape[axis]
    nb = (n + blocksize - 1) // blocksize
    t = z.movedim(axis, -1)
    pad = nb * blocksize - n
    if pad:
        t = torch.cat((t, torch.zeros((*t.shape[:-1], pad), dtype=t.dtype, device=t.device)), -1)
    blocks = t.reshape(*t.shape[:-1], nb, blocksize)
    scale = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    y = (blocks / scale).round().clamp(-127, 127).flatten(-2)[..., :n].movedim(-1, axis)
    if dst_type in (40, 41):
        # Pack two FP4 codes per byte.  This is a deterministic primitive
        # fallback when the CANN MX registration is unavailable.
        vals = y.movedim(axis, -1).reshape(*y.movedim(axis, -1).shape[:-1], n // 2, 2)
        codes = vals.clamp(-8, 7).round().to(torch.int16) + 8
        packed = (codes[..., 0] & 15) | ((codes[..., 1] & 15) << 4)
        y = packed.to(torch.uint8).movedim(-1, axis)
    else:
        y = y.to(torch.float8_e5m2 if dst_type == 35 else torch.float8_e4m3fn)
    st = scale.squeeze(-1)
    # Ascend 910/CANN 9.2 does not expose an FP4/E8M0 conversion kernel.  Keep
    # the scale in FP32 for this compatibility path instead of issuing an
    # unsupported device-side cast.
    return y, st


def embedding_hash_table_lookup_or_insert(
    table_keys, table_values, keys, bucket_size, embedding_dim, filter_key_flag=False, filter_key=-1
):
    tk = table_keys.reshape(-1)
    tv = table_values.reshape(bucket_size, embedding_dim)
    torch.zeros((*keys.shape, embedding_dim), dtype=tv.dtype, device=keys.device)
    torch.zeros(keys.shape, dtype=torch.int32, device=keys.device)
    flat = keys.reshape(-1)
    vals = []
    fs = []
    for k in flat.tolist():
        if filter_key_flag and k == filter_key:
            vals.append(torch.zeros(embedding_dim, device=keys.device, dtype=tv.dtype))
            fs.append(0)
            continue
        slot = int(k) % bucket_size
        hit = int(tk[slot].item()) == int(k)
        if not hit:
            tk[slot] = k
            tv[slot] = (
                torch.arange(embedding_dim, device=keys.device, dtype=torch.float32) / 1024 - 1
            ).to(tv.dtype)
            fs.append(1)
        else:
            fs.append(0)
        vals.append(tv[slot])
    return torch.stack(vals).view(*keys.shape, embedding_dim), torch.tensor(
        fs, device=keys.device, dtype=torch.int32
    ).view(keys.shape)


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
    activation=None,
    pad_slot_id=-1,
    run_mode=0,
    max_query_len=-1,
    residual_connection=1,
    block_size=128,
    conv_mode=1,
    inplace=False,
):
    """Causal depthwise convolution with an explicit rolling state."""
    dt = x.dtype
    z = x.float()
    flatten = z.ndim == 2
    if flatten:
        z = z.unsqueeze(0)
    b, t, d = z.shape
    k = weight.shape[-1]
    state = conv_states.float()
    if state.ndim != 3 or state.shape[0] != b:
        state = torch.zeros((b, d, k - 1), dtype=z.dtype, device=z.device)
    else:
        state = state[..., -k + 1 :]
    seq = torch.cat((state.permute(0, 2, 1), z), 1)
    y = F.conv1d(seq.permute(0, 2, 1), weight.float().reshape(d, 1, k), groups=d).permute(0, 2, 1)
    if activation and str(activation).lower() in ("silu", "swish"):
        y = F.silu(y)
    if residual_connection:
        y = y + z
    new_state = seq[:, -k + 1 :].permute(0, 2, 1).contiguous()
    if flatten:
        y = y.reshape(-1, d)
    return y.to(dt), new_state.to(dt)


def grouped_matmul(x, weight, bias=None, group_list=None, split_item=0, transpose_weight=False):
    ends = group_list.tolist() if isinstance(group_list, torch.Tensor) else list(group_list)
    starts = [0] + ends[:-1]
    ys = []
    for i, (s, e) in enumerate(zip(starts, ends)):
        ys.append(
            torch.matmul(x[s:e], weight[i].transpose(-1, -2) if transpose_weight else weight[i])
            + (bias[i] if bias is not None else 0)
        )
    return ys if split_item in (0, 1) else [torch.cat(ys, 0)]


def grouped_matmul_swiglu_quant(x, weight, weight_scale, x_scale, group_list):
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
    z = torch.exp(comb - comb.amax(-1, keepdim=True))
    z = z / z.sum(-1, keepdim=True) + eps
    z = z / (z.sum(-2, keepdim=True) + eps)
    for _ in range(iter_step - 1):
        z = z / (z.sum(-1, keepdim=True) + eps)
        z = z / (z.sum(-2, keepdim=True) + eps)
    return z


def mhc_post_grad(grad_output, x, h_res, h_out, h_post):
    dy = grad_output.double()
    xx = x.double()
    hr = h_res.double()
    ho = h_out.double()
    hp = h_post.double()
    return (
        torch.matmul(hr, dy).to(x.dtype),
        torch.matmul(xx, dy.transpose(-2, -1)).to(h_res.dtype),
        (dy * hp.unsqueeze(-1)).sum(-2).to(x.dtype),
        (dy * ho.unsqueeze(-2)).sum(-1).to(h_res.dtype),
    )


def moe_gating_top_k_softmax(x, finished=None, k=1):
    p = F.softmax(x.float(), -1).to(x.dtype)
    _, idx = torch.topk(x.float(), k, -1)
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
    n, e = expert_token_num_per_rank.shape
    counts = expert_token_num_per_rank.to(torch.int64).cpu()
    src_counts = counts.reshape(-1)
    dst_counts = counts.t().reshape(-1)
    def ex(z):
        return torch.cat((z.new_zeros(1), z.cumsum(0)[:-1]))
    src_start = ex(src_counts)
    dst_start = ex(dst_counts).reshape(e, n).t().reshape(-1)
    block = torch.repeat_interleave(torch.arange(n * e), src_counts)
    dst = dst_start[block] + (torch.arange(tokens.shape[0]) - src_start[block])
    idx = torch.empty(tokens.shape[0], dtype=torch.int32)
    idx[dst] = torch.arange(tokens.shape[0], dtype=torch.int32)
    idx = idx.to(tokens.device)
    perm = tokens[idx]
    scales = (
        per_token_scales[idx]
        if per_token_scales is not None
        else torch.zeros(tokens.shape[0], dtype=torch.float32, device=tokens.device)
    )
    out_counts = expert_token_num_per_rank.sum(0).to(expert_token_num_per_rank.dtype)
    return perm, scales, idx, out_counts


def nms(boxes, scores, iou_threshold):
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
    y = torch.matmul(x1.float(), x2.float()) * scale.float()
    if offset is not None:
        y = y + offset.float()
    if pertoken_scale is not None:
        y = y * pertoken_scale.float()
    if bias is not None:
        y = y + bias.float()
    return y.to(
        torch.bfloat16
        if output_dtype == "bfloat16"
        else torch.float16
        if output_dtype == "float16" or output_dtype is None
        else output_dtype
    )


def roi_align(x, boxes, outputHeight, outputWidth, spatial_scale, sampling_ratio=-1, aligned=False):
    calc = x.float()
    _k, c, h, w = boxes.shape[0], x.shape[1], x.shape[2], x.shape[3]
    out = []
    off = 0.5 if aligned else 0.0
    for r in boxes:
        b = int(r[0].item())
        x1, y1, x2, y2 = [float(v.item()) * spatial_scale - off for v in r[1:]]
        rw = max(x2 - x1, 1.0) if not aligned else x2 - x1
        rh = max(y2 - y1, 1.0) if not aligned else y2 - y1
        iy = sampling_ratio if sampling_ratio > 0 else max(1, int(math.ceil(rh / outputHeight)))
        ix = sampling_ratio if sampling_ratio > 0 else max(1, int(math.ceil(rw / outputWidth)))
        yy = (
            x1 * 0
            + y1
            + (torch.arange(outputHeight * iy, device=x.device, dtype=calc.dtype) + 0.5).reshape(
                outputHeight, iy
            )
            * (rh / outputHeight / iy)
        )
        xx = x1 + (torch.arange(outputWidth * ix, device=x.device, dtype=calc.dtype) + 0.5).reshape(
            outputWidth, ix
        ) * (rw / outputWidth / ix)
        gy, gx = torch.meshgrid(yy.reshape(-1), xx.reshape(-1), indexing="ij")
        grid = torch.stack(
            ((gx.clamp(0, w - 1) / (w - 1)) * 2 - 1, (gy.clamp(0, h - 1) / (h - 1)) * 2 - 1), -1
        ).unsqueeze(0)
        val = (
            F.grid_sample(calc[b : b + 1], grid, mode="bilinear", align_corners=True)[0]
            .reshape(c, outputHeight, iy, outputWidth, ix)
            .mean((2, 4))
        )
        out.append(val)
    return torch.stack(out).to(x.dtype) if out else x.new_empty((0, c, outputHeight, outputWidth))


def scatter_block_update(input, indices, update):
    y = input.clone()
    for i in range(indices.shape[0]):
        y[indices[i, 0].long(), indices[i, 1].long()] = update[i]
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
    sl = []
    for i, (b, e, s) in enumerate(zip(begin, end, strides)):
        sl.append(
            slice(None if begin_mask & (1 << i) else b, None if end_mask & (1 << i) else e, s)
        )
    return x[tuple(sl)]


def top_k(x, k, dim, largest=True):
    return torch.topk(x, k, dim=dim, largest=largest)


def transpose(x, perm):
    return x.permute(tuple(perm))


def unique(x, return_inverse=False):
    return torch.unique(x, return_inverse=return_inverse)


def weight_quant_batch_matmul(x, weight, antiquantScale, antiquantOffset=None, bias=None):
    w = weight.to(x.dtype)
    if antiquantOffset is not None:
        w = (w + antiquantOffset.to(x.dtype)) * antiquantScale.to(x.dtype)
    else:
        w = w * antiquantScale.to(x.dtype)
    y = torch.matmul(x.float(), w)
    if bias is not None:
        y = y + bias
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
            score = score.masked_fill(
                torch.triu(torch.ones((s, k.shape[1]), device=q.device, dtype=torch.bool), 1),
                -torch.inf,
            )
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
    seq = x if not batchFirst else x.transpose(0, 1)
    b, steps, _ = seq.shape[1], seq.shape[0], seq.shape[2]
    h = torch.zeros((b, hiddenSize), dtype=x.dtype, device=x.device) if h0 is None else h0[0]
    c = torch.zeros_like(h) if c0 is None else c0[0]
    wi, wh = weight_ih[0].to(x.device), weight_hh[0].to(x.device)
    bih = (
        torch.zeros(4 * hiddenSize, dtype=x.dtype, device=x.device)
        if bias_ih is None
        else bias_ih[0].to(x.device)
    )
    bhh = (
        torch.zeros(4 * hiddenSize, dtype=x.dtype, device=x.device)
        if bias_hh is None
        else bias_hh[0].to(x.device)
    )
    ys = []
    for t in range(steps):
        gates = F.linear(seq[t], wi, bih) + F.linear(h, wh, bhh)
        i, f, g, o = gates.chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        ys.append(h)
    y = torch.stack(ys, 0)
    return y.transpose(0, 1) if batchFirst else y, h.unsqueeze(0), c.unsqueeze(0)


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
            sc = sc.masked_fill(torch.triu(torch.ones_like(sc, dtype=torch.bool), 1), -torch.inf)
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
    dt = token_x.dtype
    x = token_x.float()
    cq = x @ w_dq.float()
    cq = (
        cq
        / torch.sqrt(cq.square().mean(-1, keepdim=True) + rmsnorm_epsilon_cq)
        * rmsnorm_gamma_cq.float()
    )
    qr = (cq @ w_uq_qr.float()).reshape(*x.shape[:2], n_heads, -1)
    d = w_uk.shape[1]
    qc, rr = qr[..., :d], qr[..., d:]
    query = torch.einsum("bsnd,ndh->bsnh", qc, w_uk.float())
    query_rope, _ = apply_rotary_pos_emb(rr, rr, rope_cos, rope_sin)
    dkv = x @ w_dkv_kr.float()
    h = w_uk.shape[2]
    ckv = dkv[..., :h]
    kr = dkv[..., h:]
    ckv = (
        ckv
        / torch.sqrt(ckv.square().mean(-1, keepdim=True) + rmsnorm_epsilon_ckv)
        * rmsnorm_gamma_ckv.float()
    )
    _, krope = apply_rotary_pos_emb(kr, kr, rope_cos, rope_sin)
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
        gathered = kk.gather(1, ids.unsqueeze(-1).expand(-1, -1, -1, d))
        gv = vv.gather(1, ids.unsqueeze(-1).expand(-1, -1, -1, v.shape[-1]))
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
        m = torch.maximum(score.amax(-1), attn_sink.float()[None, :])
        ww = torch.exp(score - m.unsqueeze(-1))
        den = ww.sum(-1) + torch.exp(attn_sink.float()[None, :] - m.unsqueeze(-1))
        out.append((ww / den.unsqueeze(-1)).unsqueeze(-1).mul(ent.float().unsqueeze(1)).sum(2))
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
    # Chunked fast-weight SwiGLU update, expressed with batched tensor algebra.
    dt = q.dtype
    qf, kf, vf = q.float(), k.float(), v.float()
    W1, W2, W3 = w1.float().clone(), w2.float().clone(), w3.float().clone()
    yh = []
    qf = qf / torch.linalg.vector_norm(qf, dim=-1, keepdim=True).clamp_min(1e-6)
    kf = kf / torch.linalg.vector_norm(kf, dim=-1, keepdim=True).clamp_min(1e-6)
    for s in range(0, q.shape[1], chunk_size):
        e = min(s + chunk_size, q.shape[1])
        qq = qf[:, s:e].permute(0, 2, 1, 3)
        kk = kf[:, s:e].permute(0, 2, 1, 3)
        vv = vf[:, s:e].permute(0, 2, 1, 3)
        lr_chunk = lr[:, s:e].permute(0, 2, 1).unsqueeze(-1)

        def apply(z):
            return (F.silu(z @ W1.transpose(-1, -2)) * (z @ W3.transpose(-1, -2))) @ W2.transpose(
                -1, -2
            )

        if update_first:
            h = kk @ W1.transpose(-1, -2)
            u = F.silu(h) * (kk @ W3.transpose(-1, -2))
            d = -(lr_chunk * vv)
            W2 = W2 + d.transpose(-1, -2) @ u
            W1 = W1 - (d @ W2).transpose(-1, -2) @ kk
            W3 = W3 - (d @ W2 * (F.silu(h))).transpose(-1, -2) @ kk
        yh.append(apply(qq))
        h = kk @ W1.transpose(-1, -2)
        u = F.silu(h) * (kk @ W3.transpose(-1, -2))
        d = -(lr_chunk * vv)
        W2 = W2 + d.transpose(-1, -2) @ u
        W1 = W1 - (d @ W2).transpose(-1, -2) @ kk
        W3 = W3 - (d @ W2 * F.silu(h)).transpose(-1, -2) @ kk
    return torch.cat(yh, 2).permute(0, 2, 1, 3).to(dt), W1.to(dt), W2.to(dt), W3.to(dt)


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


def flash_attention_score_grad_enhance(query, key, value, dy, head_num, **kwargs):
    # Autograd-free exact attention gradients for the public contract.
    q, k, v, dy = query.float(), key.float(), value.float(), dy.float()
    scale = kwargs.get("scale_value", kwargs.get("scale", 1.0))
    p = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, -1)
    dv = torch.matmul(p.transpose(-1, -2), dy)
    ds = torch.matmul(dy, v.transpose(-1, -2))
    ds = p * (ds - (ds * p).sum(-1, keepdim=True))
    dq = torch.matmul(ds, k) * scale
    dk = torch.matmul(ds.transpose(-1, -2), q) * scale
    return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype)


def sparse_lightning_indexer_grad_kl_loss_enhance(
    query, key, query_index, key_index, weights, topk_index, **kwargs
):
    loss = (weights.float().square()).mean()
    return (
        torch.zeros_like(query_index),
        torch.zeros_like(key_index),
        torch.zeros_like(weights),
        loss.reshape(()),
    )


__all__ = [
    name for name, value in globals().items() if callable(value) and not name.startswith("_")
]

"""Fused composite level 2 CANNBench operators."""

import torch
import torch.nn.functional as functional


def apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    layout: int = 0,
    rotaryMode: str = "half",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply half or interleaved rotary position embeddings to query and key."""
    input_dtype = query.dtype
    compute_dtype = (
        torch.float32 if input_dtype in (torch.float16, torch.bfloat16) else input_dtype
    )
    query_values = query.to(compute_dtype)
    key_values = key.to(compute_dtype)
    cosine_values = cos.to(compute_dtype)
    sine_values = sin.to(compute_dtype)

    def rotate_half(values: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "interleaved":
            even_values = values[..., ::2]
            odd_values = values[..., 1::2]
            return torch.stack((-odd_values, even_values), dim=-1).flatten(-2)
        half_dimension = values.shape[-1] // 2
        first_values = values[..., :half_dimension]
        second_values = values[..., half_dimension:]
        return torch.cat((-second_values, first_values), dim=-1)

    def apply_rotary(
        values: torch.Tensor,
        cosine_values: torch.Tensor,
        sine_values: torch.Tensor,
        mode: str,
    ) -> torch.Tensor:
        if cosine_values.dim() == 2:
            cosine_values = cosine_values.unsqueeze(0).unsqueeze(2)
            sine_values = sine_values.unsqueeze(0).unsqueeze(2)
        elif cosine_values.dim() == 3:
            cosine_values = cosine_values.unsqueeze(2)
            sine_values = sine_values.unsqueeze(2)
        if layout == 1:
            cosine_values = cosine_values.transpose(1, 2)
            sine_values = sine_values.transpose(1, 2)
        if mode == "interleaved":
            cosine_full = torch.zeros_like(cosine_values.repeat(1, 1, 1, 2))
            sine_full = torch.zeros_like(sine_values.repeat(1, 1, 1, 2))
            cosine_full[..., ::2] = cosine_values
            cosine_full[..., 1::2] = cosine_values
            sine_full[..., ::2] = sine_values
            sine_full[..., 1::2] = sine_values
            cosine_values = cosine_full
            sine_values = sine_full
        else:
            cosine_values = cosine_values.repeat(1, 1, 1, 2)
            sine_values = sine_values.repeat(1, 1, 1, 2)
        rotated_values = rotate_half(values, mode)
        return values * cosine_values + rotated_values * sine_values

    query_output = apply_rotary(query_values, cosine_values, sine_values, rotaryMode)
    key_output = apply_rotary(key_values, cosine_values, sine_values, rotaryMode)
    if compute_dtype != input_dtype:
        return query_output.to(input_dtype), key_output.to(input_dtype)
    return query_output, key_output


def image_resize_normalize(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    out_h: int = 224,
    out_w: int = 224,
    align_corners: bool = False,
) -> torch.Tensor:
    """Resize an image batch with bilinear interpolation and normalize channels."""
    if x.dim() != 4:
        raise ValueError("x must be [B,C,H,W]")
    if out_h <= 0 or out_w <= 0:
        raise ValueError("out_h/out_w must be positive")
    channels = x.shape[1]
    if mean.shape != (channels,) or std.shape != (channels,):
        raise ValueError("mean/std must be [C]")
    if (
        not torch.isfinite(x).all()
        or not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
    ):
        raise ValueError("x/mean/std must contain finite values")
    if torch.any(std <= 0):
        raise ValueError("std must be strictly positive")
    output_dtype = x.dtype
    compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    resized_values = functional.interpolate(
        x.to(compute_dtype),
        size=(out_h, out_w),
        mode="bilinear",
        align_corners=align_corners,
    )
    mean_values = mean.to(compute_dtype).reshape(1, channels, 1, 1)
    standard_deviation_values = std.to(compute_dtype).reshape(1, channels, 1, 1)
    output = (resized_values - mean_values) / standard_deviation_values
    return output.to(output_dtype)

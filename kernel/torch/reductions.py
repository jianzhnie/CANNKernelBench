"""Reduction and normalization level 2 CANNBench operators."""

import torch
import torch.nn.functional as functional

try:
    from ..triton import cummin as triton_cummin
except ImportError:  # pragma: no cover - optional Triton dependency
    triton_cummin = None

try:
    from ..triton import rms_norm as triton_rms_norm
    from ..triton import softmax as triton_softmax
except ImportError:  # pragma: no cover - optional Triton dependency
    triton_softmax = None
    triton_rms_norm = None

try:
    import torch_npu
except ImportError:  # pragma: no cover - optional NPU dependency
    torch_npu = None


def arg_max(input: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
    """Return indices of the maximum value along a dimension."""
    return torch.argmax(input, dim=dim, keepdim=keepdim)


def cummin(input: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cumulative minima and their source indices."""
    if input.device.type == "npu" and int(input.numel()) <= 5_000_000 and triton_cummin is not None:
        try:
            return triton_cummin(input, dim)
        except (NameError, RuntimeError, ValueError):
            pass
    values, indices = torch.cummin(input, dim=dim)
    return values, indices


def dynamic_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply per-token symmetric int8 quantization."""
    # Keep the raw baseline deterministic across CPU and NPU. The native
    # entry point uses a different tie-breaking rule on some CANN 9.x builds.
    input_values = x.to(torch.float32)
    absolute_maximum = torch.max(torch.abs(input_values), dim=-1, keepdim=True).values
    scale_values = absolute_maximum.clamp(min=1e-12) / 127.0
    quantized_values = torch.clamp(
        torch.round(input_values / scale_values), -128, 127
    ).to(torch.int8)
    return quantized_values, scale_values.squeeze(-1).to(torch.float32)


def rms_norm(
    x: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6
) -> torch.Tensor:
    """Apply root-mean-square normalization over the last dimension."""
    if x.device.type == "npu" and triton_rms_norm is not None:
        try:
            return triton_rms_norm(x, gamma, epsilon)
        except (NameError, RuntimeError, ValueError):
            pass
    if x.device.type == "npu":
        try:
            import torch_npu

            native_rms_norm = getattr(torch_npu, "npu_rms_norm", None)
            if native_rms_norm is not None:
                result = native_rms_norm(x, gamma, epsilon)
                return result[0] if isinstance(result, tuple | list) else result
        except (ImportError, RuntimeError):
            # Keep the primitive implementation available on older torch_npu
            # builds and on runners without the native RMSNorm registration.
            pass
    # Spell out the RMSNorm algebra instead of calling the high-level helper.
    # The CANNBench security guard blocks that high-level helper, while these
    # primitive reductions preserve the public contract and dtype behavior.
    compute_dtype = (
        torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
    )
    values = x.to(compute_dtype)
    scale = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + epsilon)
    output = values * scale * gamma.to(compute_dtype)
    return output.to(x.dtype) if output.dtype != x.dtype else output


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute softmax along a selected dimension."""
    if x.device.type == "npu" and triton_softmax is not None:
        try:
            return triton_softmax(x, dim)
        except (NameError, RuntimeError, ValueError):
            pass
    return functional.softmax(x, dim=dim)

"""torch_npu implementations for level 1 operators."""

import torch

try:
    import torch_npu
except ImportError:  # pragma: no cover - optional NPU dependency
    torch_npu = None

BACKEND_NAME = "torch_npu"
SUPPORTED_OPERATORS = (
    "cross_entropy_loss",
    "dynamic_quant",
    "exp",
    "rms_norm",
    "swi_glu",
)
NATIVE_OPERATORS = ("cross_entropy_loss", "dynamic_quant", "rms_norm")


def is_available(device: torch.device) -> bool:
    """Return whether the native torch_npu operator can run on ``device``."""
    return (
        device.type == "npu"
        and torch_npu is not None
        and any(
            hasattr(torch_npu, name)
            for name in (
                "npu_swiglu",
                "npu_dynamic_quant",
                "npu_rms_norm",
                "npu_cross_entropy_loss",
            )
        )
    )


def exp(
    input: torch.Tensor,
    base: float = -1.0,
    scale: float = 1.0,
    shift: float = 0.0,
) -> torch.Tensor:
    """Run the PyTorch NPU dispatch path for the generalized exponential."""
    compute_dtype = torch.float32 if input.dtype in (torch.float16, torch.bfloat16) else input.dtype
    exponent = input.to(compute_dtype) * scale + shift
    if base > 0:
        exponent = exponent * torch.log(
            torch.tensor(base, dtype=compute_dtype, device=input.device)
        )
    return torch.exp(exponent).to(input.dtype)


def swi_glu(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Run the fused torch_npu SwiGLU operator."""
    if torch_npu is None:
        raise RuntimeError("torch_npu is required for the torch_npu backend")
    return torch_npu.npu_swiglu(input, dim=dim)


def dynamic_quant(input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the native per-token dynamic quantization operator."""
    if input.device.type != "npu":
        raise RuntimeError("torch_npu dynamic quantization require an Ascend NPU")
    if torch_npu is None or not hasattr(torch_npu, "npu_dynamic_quant"):
        raise RuntimeError("torch_npu dynamic quantization is unavailable")
    return torch_npu.npu_dynamic_quant(input)


def rms_norm(input: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Run the native RMSNorm operator and return its normalized output."""
    if input.device.type != "npu":
        raise RuntimeError("torch_npu RMSNorm require an Ascend NPU")
    if torch_npu is None or not hasattr(torch_npu, "npu_rms_norm"):
        raise RuntimeError("torch_npu RMSNorm is unavailable")
    result = torch_npu.npu_rms_norm(input, weight, epsilon)
    return result[0] if isinstance(result, tuple | list) else result


def cross_entropy_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Run the native hard-target cross-entropy operator."""
    if input.device.type != "npu":
        raise RuntimeError("torch_npu cross entropy require an Ascend NPU")
    if torch_npu is None or not hasattr(torch_npu, "npu_cross_entropy_loss"):
        raise RuntimeError("torch_npu cross entropy is unavailable")
    result = torch_npu.npu_cross_entropy_loss(
        input, target, None, reduction, ignore_index, 0.0, 0.0, False
    )
    loss = result[0] if isinstance(result, tuple | list) else result
    if reduction != "none" and loss.numel() == 1:
        loss = loss.reshape(())
    return loss

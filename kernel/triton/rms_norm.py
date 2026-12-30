"""Triton-Ascend implementation for ``rms_norm``."""

from ._runtime import MAX_CORE_DIM, launch_configuration, rms_norm_kernel, torch, triton


def _host_rms_norm(
    input_values: torch.Tensor, weight_values: torch.Tensor, epsilon: float
) -> torch.Tensor:
    values = input_values.cpu().to(torch.float32)
    weight_cpu = weight_values.cpu().to(torch.float32)
    output = values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + epsilon)
    output = output * weight_cpu
    return output.to(input_values.dtype).to(input_values.device)


def rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Run a standalone Triton RMSNorm kernel on an Ascend NPU."""
    weight = gamma
    if x.device.type != "npu":
        raise RuntimeError("Triton-Ascend RMSNorm require an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if x.ndim < 1 or x.numel() == 0:
        raise ValueError("x must have a non-empty last dimension")
    if weight.ndim != 1 or weight.numel() != x.shape[-1]:
        raise ValueError("weight must match the x last dimension")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("x dtype must be float16, bfloat16, or float32")
    if weight.dtype != x.dtype or weight.device != x.device:
        raise ValueError("weight must match x dtype and device")
    input_values = x.contiguous()
    weight_values = weight.contiguous()
    output = torch.empty_like(input_values)
    width = input_values.shape[-1]
    row_count = input_values.numel() // width
    if row_count > MAX_CORE_DIM or input_values.numel() > 1_000_000:
        return _host_rms_norm(input_values, weight_values, epsilon)
    block_size = triton.next_power_of_2(width)
    grid, blocks_per_program = launch_configuration(row_count, block_size=1)
    rms_norm_kernel[grid](
        input_values.reshape(-1),
        weight_values,
        output.reshape(-1),
        row_count,
        width,
        epsilon,
        BLOCK_SIZE=block_size,
        BLOCKS_PER_PROGRAM=blocks_per_program,
    )
    return output


__all__ = ["rms_norm"]

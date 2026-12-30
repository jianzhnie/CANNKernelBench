"""Native Triton implementation of the tensor-program virtual machine."""

from __future__ import annotations

import torch

from ._tensor_vm import tensor_vm_mean_kernel, tensor_vm_update_kernel, triton


def tensor_program_vm(
    program: torch.Tensor,
    init_regs: torch.Tensor,
) -> torch.Tensor:
    """Execute the register-machine instruction stream with Triton kernels."""
    if init_regs.device.type != "npu":
        raise RuntimeError("Triton-Ascend tensor_program_vm requires an Ascend NPU")
    if triton is None:
        raise RuntimeError("Triton-Ascend requires triton and triton.language")
    if program.device != init_regs.device:
        raise ValueError("program and init_regs must use the same NPU")
    if program.ndim != 2 or program.shape[1] != 4:
        raise ValueError("program must have shape [P, 4]")
    if init_regs.ndim != 2 or init_regs.shape[0] <= 0 or init_regs.shape[1] <= 0:
        raise ValueError("init_regs must have shape [R, W] with positive dimensions")
    if program.dtype not in (torch.int32, torch.int64):
        raise ValueError("program must use int32 or int64")
    if init_regs.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("init_regs must use float16, bfloat16 or float32")

    register_count, width = map(int, init_regs.shape)
    instructions = program.detach().to(device="cpu", dtype=torch.int64).tolist()
    # ``to``/``contiguous`` may return the original storage for float32
    # inputs.  The ping-pong update kernels write the scratch buffer on
    # alternating steps, so aliasing here would mutate the caller's
    # ``init_regs`` in place and corrupt subsequent reference comparisons.
    regs = init_regs.to(torch.float32).contiguous().clone()
    scratch = torch.empty_like(regs)
    mean_value = torch.empty((1,), dtype=torch.float32, device=init_regs.device)
    block_size = 256
    grid = (register_count, triton.cdiv(width, block_size))
    mean_block = triton.next_power_of_2(width)

    for instruction in instructions:
        op = int(instruction[0]) % 8
        dst = int(instruction[1]) % register_count
        left = int(instruction[2]) % register_count
        right = int(instruction[3]) % register_count
        if op == 3:
            tensor_vm_mean_kernel[(1,)](
                regs,
                mean_value,
                width,
                left,
                BLOCK_WIDTH=mean_block,
            )
        tensor_vm_update_kernel[grid](
            regs,
            scratch,
            mean_value,
            width,
            dst,
            left,
            right,
            OP=op,
            BLOCK_SIZE=block_size,
        )
        regs, scratch = scratch, regs
    return regs.to(init_regs.dtype)


__all__ = ["tensor_program_vm"]

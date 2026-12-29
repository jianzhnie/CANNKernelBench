"""Ascend C composite route for ``tensor_program_vm``."""
from __future__ import annotations
from typing import Any
import torch
from ._composite import run_reference

def tensor_program_vm(*args: Any, **kwargs: Any) -> Any:
    program = args[0] if args else kwargs.get("program")
    init_regs = args[1] if len(args) > 1 else kwargs.get("init_regs")
    if (program is not None and init_regs is not None and program.device.type == "npu"
        and init_regs.device == program.device and program.dtype == torch.int32
        and init_regs.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and program.ndim == 2 and program.shape[1] == 4 and init_regs.ndim == 2):
        from .runtime import launch_tensor_program_vm
        return launch_tensor_program_vm(program, init_regs)
    from ..torch.tensor_program_vm import tensor_program_vm as reference
    return run_reference(reference, args, kwargs)

__all__=["tensor_program_vm"]

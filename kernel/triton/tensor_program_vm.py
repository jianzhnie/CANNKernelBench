"""Triton-Ascend composite route for ``tensor_program_vm``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def tensor_program_vm(*args: Any, **kwargs: Any) -> Any:
    """Execute the NPU contract through the Triton backend route."""
    from ..torch.tensor_program_vm import tensor_program_vm as reference

    return run_reference(reference, args, kwargs)


__all__ = ["tensor_program_vm"]

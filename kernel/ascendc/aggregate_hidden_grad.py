"""Ascend C composite route for ``aggregate_hidden_grad``."""

from __future__ import annotations

from typing import Any

from ._composite import run_reference


def aggregate_hidden_grad(*args: Any, **kwargs: Any) -> Any:
    grad_output = args[0] if args else kwargs.get("grad_output")
    input_values = args[1] if len(args) > 1 else kwargs.get("input")
    weight = args[2] if len(args) > 2 else kwargs.get("weight")
    mask = args[3] if len(args) > 3 else kwargs.get("mask")
    if (
        grad_output is not None
        and input_values is not None
        and weight is not None
        and grad_output.device.type == "npu"
        and input_values.device == grad_output.device
        and weight.device == grad_output.device
        and (mask is None or mask.device == grad_output.device)
        and grad_output.ndim == 3
        and input_values.shape == grad_output.shape
        and weight.ndim == 2
        and weight.shape == (3, grad_output.shape[-1])
        and (mask is None or mask.shape == (grad_output.shape[1], grad_output.shape[0]))
    ):
        if int(grad_output.numel()) > 5_000_000:
            from ..torch.aggregate_hidden_grad import aggregate_hidden_grad as reference

            return run_reference(reference, args, kwargs)
        from .runtime import launch_aggregate_hidden_grad

        return launch_aggregate_hidden_grad(grad_output, input_values, weight, mask)
    from ..torch.aggregate_hidden_grad import aggregate_hidden_grad as reference

    return run_reference(reference, args, kwargs)


__all__ = ["aggregate_hidden_grad"]

"""Shared helpers used by optional NPU backend adapters.

The backend packages expose the same reference-composition contract.  Keeping
the validation, argument filtering, host fallback, and dimension canonicalising
logic here prevents small differences between backend routes from becoming
observable API bugs.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterator
from typing import Any

import torch


def iter_tensors(value: Any) -> Iterator[torch.Tensor]:
    """Yield tensors nested in the supported argument containers."""

    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from iter_tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from iter_tensors(item)


def move_value(value: Any, device: torch.device) -> Any:
    """Move tensors in a nested argument or result container."""

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [move_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_value(item, device) for item in value)
    if isinstance(value, dict):
        return {key: move_value(item, device) for key, item in value.items()}
    return value


def _npu_tensors(
    args: tuple[Any, ...], kwargs: dict[str, Any], error_message: str
) -> tuple[torch.Tensor, ...]:
    tensors = tuple(iter_tensors(args)) + tuple(iter_tensors(kwargs))
    if not tensors or any(tensor.device.type != "npu" for tensor in tensors):
        raise RuntimeError(error_message)
    return tensors


def run_reference(
    reference: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    error_message: str,
    host_fallback: bool = False,
) -> Any:
    """Run a reference contract after validating NPU inputs.

    ``host_fallback`` is used only for contracts whose reference implementation
    is intentionally evaluated on CPU.  The result is moved back to the first
    input tensor's device, including tensors nested in keyword arguments.
    """

    tensors = _npu_tensors(args, kwargs, error_message)
    signature = inspect.signature(reference)
    if not any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        accepted = {
            name
            for name, parameter in signature.parameters.items()
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        }
        kwargs = {name: value for name, value in kwargs.items() if name in accepted}

    if host_fallback:
        device = tensors[0].device
        cpu_device = torch.device("cpu")
        result = reference(*move_value(args, cpu_device), **move_value(kwargs, cpu_device))
        return move_value(result, device)
    return reference(*args, **kwargs)


def canonical_input(input: torch.Tensor, dim: int) -> tuple[torch.Tensor, int]:
    """Move an even split dimension to a contiguous last-axis layout."""

    normalized_dim = dim if dim >= 0 else input.ndim + dim
    if normalized_dim < 0 or normalized_dim >= input.ndim:
        raise ValueError("dim is out of range")
    if input.size(normalized_dim) % 2:
        raise ValueError("the split dimension must be even")
    if normalized_dim == input.ndim - 1:
        return input.contiguous(), normalized_dim
    return input.movedim(normalized_dim, -1).contiguous(), normalized_dim


__all__ = ["canonical_input", "iter_tensors", "move_value", "run_reference"]

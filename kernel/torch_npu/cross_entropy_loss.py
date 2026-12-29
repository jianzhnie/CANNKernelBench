"""Native torch_npu cross-entropy entry point."""

from ._runtime import cross_entropy_loss

__all__ = ["cross_entropy_loss"]

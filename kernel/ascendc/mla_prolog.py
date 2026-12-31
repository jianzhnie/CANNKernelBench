"""Standalone Ascend C MLA prolog."""
from __future__ import annotations
from typing import Any

def mla_prolog(*args: Any, **kwargs: Any) -> Any:
    names = ("token_x", "w_dq", "w_uq_qr", "w_uk", "w_dkv_kr", "rmsnorm_gamma_cq", "rmsnorm_gamma_ckv", "rope_sin", "rope_cos")
    values = [args[i] if len(args) > i else kwargs.get(name) for i, name in enumerate(names)]
    n_heads = args[9] if len(args) > 9 else kwargs.get("n_heads")
    eps_cq = args[10] if len(args) > 10 else kwargs.get("rmsnorm_epsilon_cq", 1e-5)
    eps_ckv = args[11] if len(args) > 11 else kwargs.get("rmsnorm_epsilon_ckv", 1e-5)
    if any(t is None for t in values) or values[0].device.type != "npu":
        raise RuntimeError("Ascend C mla_prolog requires NPU tensors")
    if any(t.device != values[0].device for t in values):
        raise RuntimeError("Ascend C mla_prolog requires one NPU device")
    from .runtime import launch_mla_prolog
    return launch_mla_prolog(*values, int(n_heads), float(eps_cq), float(eps_ckv))

__all__ = ["mla_prolog"]

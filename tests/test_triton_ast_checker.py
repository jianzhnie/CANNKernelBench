"""Regression tests for the Triton-Ascend AST degeneration gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
CHECKER = ROOT / ".agents/skills/operator-workflow/scripts/validate_triton_impl.py"


def write_candidate(tmp_path: Path, runtime: str, candidate: str) -> Path:
    (tmp_path / "runtime.py").write_text(runtime, encoding="utf-8")
    module = tmp_path / "candidate.py"
    module.write_text(candidate, encoding="utf-8")
    return module


def run_checker(module: Path, operator: str = "op") -> tuple[int, dict]:
    result = subprocess.run(
        [
            sys.executable,
            str(CHECKER),
            "--module",
            str(module),
            "--operator",
            operator,
            "--json",
            "--strict",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode, json.loads(result.stdout)


def test_triton_ast_checker_accepts_relative_runtime_launch(tmp_path: Path) -> None:
    module = write_candidate(
        tmp_path,
        """
import triton

@triton.jit
def fused_kernel(x, y):
    return x, y
""",
        """
import torch
from .runtime import fused_kernel

def op(x):
    output = torch.empty_like(x)
    fused_kernel[(1,)](x, output)
    return output
""",
    )

    returncode, payload = run_checker(module)

    assert returncode == 0
    assert payload["valid"] is True
    assert payload["classification"] == "native"
    assert payload["checks"]["triton_kernel_exists"]["passed"] is True
    assert payload["checks"]["kernel_called_from_entry"]["called"] == ["fused_kernel"]


def test_triton_ast_checker_reports_missing_jit_kernel(tmp_path: Path) -> None:
    module = write_candidate(
        tmp_path,
        """
def fused_kernel(x, y):
    return x, y
""",
        """
from .runtime import fused_kernel

def op(x):
    fused_kernel[(1,)](x, x)
    return x
""",
    )

    returncode, payload = run_checker(module)

    assert returncode == 1
    assert payload["valid"] is False
    assert payload["regression_type"] == 1


def test_triton_ast_checker_reports_kernel_not_called(tmp_path: Path) -> None:
    module = write_candidate(
        tmp_path,
        """
import triton

@triton.jit
def fused_kernel(x, y):
    return x, y
""",
        """
from .runtime import fused_kernel

def op(x):
    return x
""",
    )

    returncode, payload = run_checker(module)

    assert returncode == 1
    assert payload["valid"] is False
    assert payload["regression_type"] == 2


def test_triton_ast_checker_reports_torch_computation(tmp_path: Path) -> None:
    module = write_candidate(
        tmp_path,
        """
import triton

@triton.jit
def fused_kernel(x, y):
    return x, y
""",
        """
import torch
from .runtime import fused_kernel

def op(x):
    output = torch.empty_like(x)
    output = torch.softmax(x, dim=-1)
    fused_kernel[(1,)](x, output)
    return output
""",
    )

    returncode, payload = run_checker(module)

    assert returncode == 1
    assert payload["valid"] is False
    assert payload["regression_type"] == 3
    violations = payload["checks"]["no_forbidden_torch_ops"]["violations"]
    assert violations[0]["call"] == "torch.softmax"


def test_triton_ast_checker_rejects_host_fallback(tmp_path: Path) -> None:
    module = write_candidate(
        tmp_path,
        """
import triton

@triton.jit
def fused_kernel(x, y):
    return x, y
""",
        """
import torch
from .runtime import fused_kernel

def _host_fallback(x):
    return x.cpu()

def op(x):
    output = torch.empty_like(x)
    if x.numel() > 8:
        return _host_fallback(x)
    fused_kernel[(1,)](x, output)
    return output
""",
    )

    returncode, payload = run_checker(module)

    assert returncode == 1
    assert payload["valid"] is False
    assert payload["checks"]["no_host_fallback"]["passed"] is False


def test_triton_contract_checker_accepts_safe_reduction_and_autotune(tmp_path: Path) -> None:
    module = write_candidate(
        tmp_path,
        """
import triton
import triton.language as tl

@triton.autotune(configs=[triton.Config({}, num_warps=4)], key=['N'])
@triton.jit
def fused_kernel(x, y, N, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x + offsets, mask=offsets < N, other=0.0).to(tl.float32)
    total = tl.sum(values, axis=0)
    tl.store(y + offsets, total, mask=offsets < N)
""",
        """
import torch
from .runtime import fused_kernel

def op(x):
    x = x.contiguous()
    output = torch.empty_like(x)
    fused_kernel[(1,)](x, output, x.numel(), BLOCK=128)
    return output
""",
    )
    result = subprocess.run(
        [sys.executable, str(CHECKER), "--module", str(module), "--operator", "op", "--strict-contract"],
        cwd=ROOT, check=False, capture_output=True, text=True,
    )
    payload = json.loads(result.stdout)
    assert result.returncode == 0, payload
    assert payload["checks"]["triton_contract"]["passed"] is True


def test_triton_contract_checker_rejects_missing_mask_value(tmp_path: Path) -> None:
    module = write_candidate(
        tmp_path,
        """
import triton
import triton.language as tl
@triton.jit
def fused_kernel(x, y):
    values = tl.load(x, mask=True)
    tl.store(y, values, mask=True)
""",
        """
from .runtime import fused_kernel
def op(x):
    x = x.contiguous()
    fused_kernel[(1,)](x, x)
    return x
""",
    )
    result = subprocess.run(
        [sys.executable, str(CHECKER), "--module", str(module), "--operator", "op", "--strict-contract"],
        cwd=ROOT, check=False, capture_output=True, text=True,
    )
    payload = json.loads(result.stdout)
    assert result.returncode == 1
    assert payload["checks"]["triton_contract"]["checks"]["mask_safe_value"]["passed"] is False


def test_triton_contract_checker_rejects_try_except_and_pass(tmp_path: Path) -> None:
    module = write_candidate(
        tmp_path,
        """
import triton
@triton.jit
def fused_kernel(x, y):
    return x
""",
        """
from .runtime import fused_kernel
def op(x):
    try:
        return torch.matmul(x, x)
    except Exception:
        pass
    fused_kernel[(1,)](x, x)
    return x
""",
    )
    result = subprocess.run(
        [sys.executable, str(CHECKER), "--module", str(module), "--operator", "op", "--strict-contract"],
        cwd=ROOT, check=False, capture_output=True, text=True,
    )
    payload = json.loads(result.stdout)
    assert result.returncode == 1
    checks = payload["checks"]["triton_contract"]["checks"]
    assert checks["no_bypass_constructs"]["passed"] is False
    assert checks["no_high_level_torch"]["passed"] is False


def test_triton_ast_checker_classifies_reference_adapter(tmp_path: Path) -> None:
    module = tmp_path / "candidate.py"
    module.write_text(
        """
from .runtime import run_reference

def op(x):
    return run_reference(x)
""",
        encoding="utf-8",
    )
    (tmp_path / "runtime.py").write_text(
        "def run_reference(x):\n    return x\n", encoding="utf-8"
    )

    returncode, payload = run_checker(module)

    assert returncode == 0
    assert payload["valid"] is True
    assert payload["status"] == "skipped"
    assert payload["classification"] == "reference_adapter"


def test_triton_ast_checker_rejects_mixed_native_reference_route(tmp_path: Path) -> None:
    module = write_candidate(
        tmp_path,
        """
import triton

@triton.jit
def fused_kernel(x, y):
    return x, y

def run_reference(x):
    return x
""",
        """
from .runtime import fused_kernel, run_reference

def op(x):
    fused_kernel[(1,)](x, x)
    return run_reference(x)
""",
    )

    returncode, payload = run_checker(module)

    assert returncode == 1
    assert payload["classification"] == "mixed_route"
    assert payload["checks"]["native_route"]["passed"] is False


def test_real_exp_module_passes_without_importing_torch() -> None:
    returncode, payload = run_checker(ROOT / "kernel/triton/exp.py", "exp")

    assert returncode == 0
    assert payload["valid"] is True
    assert "exp_kernel" in payload["checks"]["triton_kernel_exists"]["kernels"]

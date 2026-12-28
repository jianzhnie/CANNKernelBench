"""Static checks for the standalone package's platform-sensitive paths."""

from __future__ import annotations

from pathlib import Path

from kernelbench.tools.rsi.score_cannbench_local import hap_score

PACKAGE_ROOT = Path(__file__).parents[1] / "cann_bench"


def test_package_does_not_use_forbidden_rms_norm_helper() -> None:
    """Keep the platform security guard workaround from regressing."""
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in PACKAGE_ROOT.rglob("*.py")
        if "__pycache__" not in path.parts
    )
    assert "functional.rms_norm" not in source
    assert "F.rms_norm" not in source


def test_package_does_not_import_main_repository_modules() -> None:
    """The archive must remain executable without the main repository."""
    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in PACKAGE_ROOT.rglob("*.py")
        if "__pycache__" not in path.parts
    )
    assert "import ascendkernel" not in source
    assert "from ascendkernel" not in source


def test_hap_score_uses_hardware_anchor() -> None:
    """Keep the local score aligned with the hardware-anchored metric."""
    score = hap_score(45.0, 90.0, 30.0, 3.0)
    assert score == 0.8


def test_hap_score_caps_hardware_limit_bonus() -> None:
    """Bound candidates that measure faster than the hardware anchor."""
    score = hap_score(5.0, 90.0, 30.0, 3.0)
    assert score == 3.0

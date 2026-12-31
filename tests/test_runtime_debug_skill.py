"""Tests for runtime error-code parsing and fail-closed classification."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / ".agents/skills/ascendc-runtime-debug/scripts"))

from parse_runtime_error import parse_text  # noqa: E402


def test_parse_known_runtime_codes() -> None:
    report = parse_text("[ERROR] ACLNN_ERR_INNER_TILING_ERROR 561002\n[ERROR] 507035\n")
    assert report["status"] == "diagnostic_required"
    assert report["error_count"] == 2
    assert report["errors"][0]["category"] == "tiling"
    assert report["errors"][1]["reason"] == "vector_core_exception"
    assert report["fail_closed"] is True


def test_unknown_family_code_is_not_guessed() -> None:
    report = parse_text("runtime returned 561999 while launching candidate\n")
    assert report["errors"][0]["category"] == "internal"
    assert report["errors"][0]["reason"] == "unknown_code_in_family"
    assert report["unknown_codes"] == []


def test_unknown_code_is_retained_for_review() -> None:
    report = parse_text("[ERROR] vendor code E12345\n")
    assert report["unknown_codes"] == ["E12345"]
    assert report["errors"][0]["reason"] == "unknown_code"

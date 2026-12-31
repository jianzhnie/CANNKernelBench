"""Tests for the offline-first Ascend C documentation search migration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / ".agents/skills/ascendc-docs-search/scripts/find_api_docs.py"


def _devkit(tmp_path: Path) -> Path:
    root = tmp_path / "devkit"
    (root / "docs/zh/api/SIMD-API").mkdir(parents=True)
    (root / "examples/01_simd_cpp_api").mkdir(parents=True)
    (root / "impl/adv_api/tiling").mkdir(parents=True)
    (root / "docs/zh/api/SIMD-API/Add.md").write_text(
        "# Add\n\nRestriction\n\nParameters\n", encoding="utf-8"
    )
    (root / "docs/zh/api/SIMD-API/Add-25.md").write_text(
        "# Add variant\n\nReturns\n", encoding="utf-8"
    )
    (root / "examples/01_simd_cpp_api/add_example.md").write_text(
        "TilingKey example\n", encoding="utf-8"
    )
    return root


def test_api_search_keeps_all_filename_variants(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--devkit-root",
            str(_devkit(tmp_path)),
            "--api",
            "Add",
            "--json",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert [item["variant"] for item in payload["results"]] == ["Add", "Add-25"]
    assert payload["online_fallback"] == "manual_approval_required"


def test_keyword_search_can_include_examples(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--devkit-root",
            str(_devkit(tmp_path)),
            "--keyword",
            "TilingKey",
            "--include-examples",
            "--json",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["results"][0]["kind"] == "example"
    assert payload["results"][0]["content_hits"][0]["line"] == 1


def test_search_requires_a_local_devkit(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--devkit-root", str(tmp_path / "missing"), "--api", "Add"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2

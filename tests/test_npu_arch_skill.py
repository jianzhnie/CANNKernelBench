"""Tests for the local NPU architecture migration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from tools.workflow_config import load_hardware_config

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / ".agents/skills/npu-arch/scripts/validate_architecture.py"


def test_architecture_validator_accepts_910c_family_mapping(tmp_path: Path) -> None:
    output = tmp_path / "architecture.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--output", str(output)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "pass"
    assert payload["expected_mapping"]["npu_arch"] == "DAV_2201"
    assert payload["fail_closed"] is True


def test_architecture_validator_rejects_reserved_runtime_identity(tmp_path: Path) -> None:
    identity = tmp_path / "identity.yaml"
    identity.write_text(
        yaml.safe_dump(
            {
                "soc": "Ascend910C",
                "target_hardware": "910c",
                "architecture": "A3",
                "npu_arch": "DAV_RESV",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    output = tmp_path / "architecture.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(identity), "--output", str(output)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "fail"
    assert any("reserved" in item for item in payload["errors"])


def test_architecture_skill_documents_runtime_resources() -> None:
    skill = (ROOT / ".agents/skills/npu-arch/SKILL.md").read_text(encoding="utf-8")
    assert "GetCoreNumAic" in skill
    assert "DAV_RESV" in skill
    assert "arch22" in skill
    assert load_hardware_config()["architecture"] == "A3"

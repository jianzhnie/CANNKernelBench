"""Tests for the 910C Ascend C API best-practices migration."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from tools.workflow_config import load_hardware_config

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / ".agents/skills/ascendc-api-best-practices/scripts/validate_api_plan.py"


def _plan(tmp_path: Path, api_name: str = "DataCopyPad") -> Path:
    hardware = load_hardware_config()
    path = tmp_path / "api_plan.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "operator": "exp",
                "target_hardware": hardware["target_hardware"],
                "soc": hardware["soc"],
                "cann_version": hardware["cann_version"],
                "arch_token": "dav-c220",
                "apis": [
                    {
                        "name": api_name,
                        "side": "kernel",
                        "doc_reference": "docs/zh/api/DataCopyPad.md",
                        "signature_verified": True,
                        "restriction_verified": True,
                        "architecture_verified": True,
                        "compile_smoke": "compile.log",
                        "precision_case": "exp.case0",
                        "evidence": ["docs/zh/api/DataCopyPad.md", "kernel_operator.h"],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def test_api_plan_validator_accepts_verified_910c_api(tmp_path: Path) -> None:
    output = tmp_path / "api_gate.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(_plan(tmp_path)),
            "--hardware-config",
            "config/hardware_910c.yaml",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "pass"
    assert payload["fail_closed"] is True


def test_api_plan_validator_rejects_dav3510_feature(tmp_path: Path) -> None:
    output = tmp_path / "api_gate.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(_plan(tmp_path, "FixpipeParamsArch3510")),
            "--hardware-config",
            "config/hardware_910c.yaml",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "fail"
    assert any("forbidden" in error for error in payload["errors"])

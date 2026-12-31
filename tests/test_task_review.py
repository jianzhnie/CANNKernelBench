"""Regression tests for the dependency-light task-review gate."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from tools.rsi.create_task_cards import operator_modules, task_card
from tools.workflow_config import load_workflow_config

ROOT = Path(__file__).parents[1]
REVIEW_SCRIPT = (
    ROOT / ".agents" / "skills" / "task-contract-review" / "scripts" / "review_task_card.py"
)


def write_card(tmp_path: Path, operator: str) -> Path:
    card = task_card(operator, load_workflow_config(), operator_modules(), tmp_path / "artifacts")
    path = tmp_path / "task_card.yaml"
    path.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    return path


def run_review(card: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(REVIEW_SCRIPT), "--input", str(card), "--strict", *extra],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_task_review_accepts_a_generated_card(tmp_path: Path) -> None:
    card_path = write_card(tmp_path, "exp")
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))

    result = run_review(card_path)

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "pass"
    assert payload["workloads"]["count"] == 20
    assert payload["entrypoints"]["selected_backend"] == "triton"
    assert payload["independent_judge"]["status"] == "pass"
    assert payload["independent_judge"]["judge"]["calibration"]["status"] == "not_run"
    assert "--backend triton" in card["validation"]["npu_command"]
    assert "--operator exp" in card["validation"]["npu_command"]


def test_task_review_accepts_nested_shapes_and_dtypes(tmp_path: Path) -> None:
    result = run_review(write_card(tmp_path, "lstm"))

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "pass"
    assert payload["workloads"]["optional_shape_cases"] > 0
    assert {"float16", "float32"}.issubset(payload["workloads"]["dtypes"])


def test_task_review_rejects_broken_entrypoint_wiring(tmp_path: Path) -> None:
    card_path = write_card(tmp_path, "exp")
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    card["reference"]["entry"] = "missing_entry"
    card_path.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")

    result = run_review(card_path)

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "fail"
    assert any("reference entry" in item for item in payload["errors"])

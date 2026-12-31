"""Regression tests for independent judge and baseline integrity gates."""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import yaml

from tools.rsi.create_task_cards import operator_modules, task_card
from tools.workflow_config import load_hardware_config, load_workflow_config

ROOT = Path(__file__).parents[1]
SCRIPT_ROOT = ROOT / ".agents" / "skills" / "task-contract-review" / "scripts"
PERFORMANCE_SCRIPT_ROOT = ROOT / ".agents" / "skills" / "performance-profile-ascend" / "scripts"


def load_script(name: str):
    path = (PERFORMANCE_SCRIPT_ROOT if name == "validate_baseline.py" else SCRIPT_ROOT) / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_card(tmp_path: Path, operator: str = "exp") -> Path:
    card = task_card(operator, load_workflow_config(), operator_modules(), tmp_path / "artifacts")
    path = tmp_path / "task_card.yaml"
    path.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    return path


def test_independent_judge_checks_contract_and_calibration(tmp_path: Path) -> None:
    card_path = write_card(tmp_path)
    judge = load_script("validate_judge.py")

    ready = judge.build_judge_definition(card_path)
    assert ready["status"] == "pass"
    assert ready["judge"]["official_case_count"] >= 3
    assert ready["judge"]["signature"]["output_count"] == 1
    assert ready["judge"]["calibration"]["status"] == "not_run"

    rows = [
        {
            "case_id": case_id,
            "max_abs_error": 0.0,
            "max_relative_error": 0.0,
            "tolerance": 1.0e-5,
            "output_count": 1,
        }
        for case_id in ready["judge"]["case_ids"]
    ]
    calibrated = judge.build_judge_definition(
        card_path,
        {"status": "pass", "rows": rows},
        require_calibration=True,
    )
    assert calibrated["status"] == "pass"
    assert calibrated["judge"]["calibration"]["status"] == "pass"


def test_independent_judge_rejects_missing_calibration_in_strict_mode(tmp_path: Path) -> None:
    card_path = write_card(tmp_path)
    judge = load_script("validate_judge.py")

    report = judge.build_judge_definition(card_path, require_calibration=True)

    assert report["status"] == "fail"
    assert "independent judge calibration is required" in report["errors"]


def baseline_payload(card_path: Path, source: Path) -> dict[str, object]:
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    hardware = load_hardware_config()
    return {
        "schema_version": 1,
        "kind": "reference",
        "operator": card["operator"],
        "contract_sha256": card["contract"]["content_sha256"],
        "source_digest": hashlib.sha256(source.read_bytes()).hexdigest(),
        "workflow_sha256": hashlib.sha256(
            (ROOT / "config" / "agent_workflow.yaml").read_bytes()
        ).hexdigest(),
        "hardware": {
            "soc": hardware["soc"],
            "target_hardware": hardware["target_hardware"],
            "cann_version": hardware["cann_version"],
        },
        "timing": {
            "basis": "device",
            "median_us": 4.0,
            "samples_us": [3.8, 4.0, 4.1, 4.2],
            "host_bound_ratio": 0.0,
            "host_bound_status": "device_bound",
        },
        "precision": {
            "pass": True,
            "all_cases_passed": True,
            "artifact": "gates/npu_precision.json",
        },
        "captured_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def test_baseline_integrity_accepts_matching_device_baseline(tmp_path: Path) -> None:
    card_path = write_card(tmp_path)
    source = ROOT / "kernel" / "torch" / "elementwise.py"
    validator = load_script("validate_baseline.py")
    baseline = baseline_payload(card_path, source)
    card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    hardware = ROOT / "config" / "hardware_910c.yaml"

    expected = validator.expected_from_files(
        task_card=card_path,
        hardware_config=hardware,
        source=source,
        timing_basis="device",
    )
    report = validator.validate_baseline(baseline, expected, max_age_seconds=60)

    assert report["status"] == "pass", report
    assert report["checks"] == {
        "provenance": True,
        "hardware": True,
        "timing": True,
        "precision": True,
        "freshness": True,
    }
    assert baseline["operator"] == card["operator"]


def test_baseline_integrity_rejects_host_bound_and_mismatch(tmp_path: Path) -> None:
    card_path = write_card(tmp_path)
    source = ROOT / "kernel" / "torch" / "elementwise.py"
    validator = load_script("validate_baseline.py")
    baseline = baseline_payload(card_path, source)
    baseline["timing"]["host_bound_ratio"] = 0.5  # type: ignore[index]
    baseline["timing"]["host_bound_status"] = "host_bound"  # type: ignore[index]
    baseline["contract_sha256"] = "0" * 64

    report = validator.validate_baseline(
        baseline,
        validator.expected_from_files(
            task_card=card_path,
            hardware_config=ROOT / "config" / "hardware_910c.yaml",
        ),
        max_age_seconds=60,
    )

    assert report["status"] == "fail"
    assert any("host_bound_ratio" in error for error in report["errors"])
    assert any("contract_sha256 mismatch" in error for error in report["errors"])


def test_baseline_cli_writes_integrity_report(tmp_path: Path) -> None:
    card_path = write_card(tmp_path)
    source = ROOT / "kernel" / "torch" / "elementwise.py"
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(baseline_payload(card_path, source), indent=2), encoding="utf-8"
    )
    output = tmp_path / "integrity.json"
    result = subprocess.run(
        [
            sys.executable,
            str(PERFORMANCE_SCRIPT_ROOT / "validate_baseline.py"),
            "--baseline",
            str(baseline_path),
            "--task-card",
            str(card_path),
            "--hardware-config",
            str(ROOT / "config" / "hardware_910c.yaml"),
            "--source",
            str(source),
            "--timing-basis",
            "device",
            "--max-age-seconds",
            "60",
            "--output",
            str(output),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "pass"

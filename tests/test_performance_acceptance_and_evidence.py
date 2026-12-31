"""Regression tests for performance acceptance, profile evidence, and execution identity."""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from tools.workflow_config import load_hardware_config

ROOT = Path(__file__).parents[1]
SKILL_ROOT = ROOT / ".agents" / "skills"


def hardware_identity() -> dict[str, str]:
    hardware = load_hardware_config()
    return {
        "soc": hardware["soc"],
        "target_hardware": hardware["target_hardware"],
        "cann_version": hardware["cann_version"],
    }


def load_script(skill: str, name: str):
    path = SKILL_ROOT / skill / "scripts" / name
    spec = importlib.util.spec_from_file_location(f"{skill}_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def performance_payload() -> dict[str, object]:
    hardware = load_hardware_config()
    return {
        "schema_version": 1,
        "operator": "exp",
        "backend": "ascendc",
        "precision_pass": True,
        "hardware": {
            "soc": hardware["soc"],
            "target_hardware": hardware["target_hardware"],
            "cann_version": hardware["cann_version"],
        },
        "timing": {
            "basis": "device",
            "boundary": "complete_call",
            "unit": "us",
            "warmup": 20,
            "iterations": 100,
            "synchronization": "device_event",
        },
        "acceptance": {"noise_floor_ratio": 0.01},
        "cases": [
            {
                "case_id": 1,
                "baseline": {"samples_us": [4.0, 4.1, 3.9, 4.0]},
                "candidate": {"samples_us": [3.7, 3.8, 3.8, 3.7]},
            },
            {
                "case_id": 2,
                "baseline": {"samples_us": [8.0, 8.1, 7.9, 8.0]},
                "candidate": {"samples_us": [7.6, 7.7, 7.6, 7.7]},
            },
        ],
    }


def test_performance_acceptance_accepts_stable_per_case_gain() -> None:
    script = load_script("performance-acceptance", "validate_performance.py")
    report = script.validate_performance(
        performance_payload(),
        hardware_identity(),
    )

    assert report["status"] == "pass", report
    assert report["promotion_eligible"] is True
    assert report["checks"]["per_case_no_regression"] is True
    assert report["summary"]["case_count"] == 2
    assert report["summary"]["geometric_mean_speedup"] > 1.0


def test_performance_acceptance_rejects_a_case_regression() -> None:
    script = load_script("performance-acceptance", "validate_performance.py")
    payload = performance_payload()
    payload["cases"][1]["candidate"] = {"samples_us": [8.4, 8.5, 8.4, 8.5]}  # type: ignore[index]

    report = script.validate_performance(payload)

    assert report["status"] == "fail"
    assert any("case 2 regressed" in error for error in report["errors"])


def write_execution_identity(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    source = tmp_path / "source.py"
    build = tmp_path / "kernel.bin"
    loaded = tmp_path / "loaded.bin"
    baseline = tmp_path / "baseline.json"
    precision = tmp_path / "precision.json"
    source.write_text("source", encoding="utf-8")
    build.write_bytes(b"build-artifact")
    loaded.write_bytes(build.read_bytes())
    baseline.write_text("{}", encoding="utf-8")
    precision.write_text("{}", encoding="utf-8")
    source_digest = digest(source)
    build_digest = digest(build)
    loaded_digest = digest(loaded)
    workflow_digest = digest(ROOT / "config" / "agent_workflow.yaml")
    payload: dict[str, object] = {
        "schema_version": 1,
        "operator": "exp",
        "backend": "ascendc",
        "commit": "abc123",
        "workflow_sha256": workflow_digest,
        "captured_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hardware": {
            **hardware_identity(),
            "device": "npu:0",
        },
        "source": {"path": str(source), "sha256": source_digest},
        "build": {
            "path": str(build),
            "sha256": build_digest,
            "source_sha256": source_digest,
        },
        "loaded": {
            "path": str(loaded),
            "sha256": loaded_digest,
            "build_sha256": build_digest,
        },
        "runtime": {
            "loader": "test-loader",
            "entry": "exp",
            "loaded_sha256": loaded_digest,
            "timing_basis": "device",
        },
        "artifacts": {"baseline": str(baseline), "precision": str(precision)},
    }
    path = tmp_path / "execution_identity.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, payload


def test_execution_identity_validates_the_full_artifact_chain(tmp_path: Path) -> None:
    path, payload = write_execution_identity(tmp_path)
    script = load_script("execution-identity", "validate_execution_identity.py")

    report = script.validate_execution_identity(
        payload,
        hardware_identity(),
        expected_workflow_sha256=digest(ROOT / "config" / "agent_workflow.yaml"),
        max_age_seconds=60,
    )

    assert path.is_file()
    assert report["status"] == "pass", report
    assert report["checks"] == {
        "schema": True,
        "provenance_chain": True,
        "hardware": True,
        "runtime": True,
        "artifacts": True,
        "freshness": True,
    }


def test_execution_identity_rejects_loaded_binary_mismatch(tmp_path: Path) -> None:
    _, payload = write_execution_identity(tmp_path)
    payload["runtime"]["loaded_sha256"] = "0" * 64  # type: ignore[index]
    script = load_script("execution-identity", "validate_execution_identity.py")

    report = script.validate_execution_identity(payload)

    assert report["status"] == "fail"
    assert any("runtime.loaded_sha256" in error for error in report["errors"])


def test_profile_evidence_binds_raw_files_and_identity(tmp_path: Path) -> None:
    identity_input, identity = write_execution_identity(tmp_path)
    identity_path = tmp_path / "execution_identity_report.json"
    identity_path.write_text(json.dumps({"status": "pass", "commit": "abc123"}), encoding="utf-8")
    source = Path(identity["source"]["path"])  # type: ignore[index]
    binary = Path(identity["loaded"]["path"])  # type: ignore[index]
    raw = tmp_path / "msprof.csv"
    summary = tmp_path / "summary.json"
    raw.write_text("duration_us\n4.0\n", encoding="utf-8")
    summary.write_text("{}", encoding="utf-8")
    payload = {
        "schema_version": 1,
        "run_id": "run-1",
        "operator": "exp",
        "backend": "ascendc",
        "commit": "abc123",
        "case_id": 1,
        "execution_identity_artifact": str(identity_path),
        "hardware": {
            **hardware_identity(),
            "device": "npu:0",
            "frequency_mhz": 1800,
        },
        "workload": {"shape": [1024, 4096], "dtype": "float16"},
        "source": {"path": str(source), "sha256": digest(source)},
        "binary": {"path": str(binary), "sha256": digest(binary)},
        "loaded": {"path": str(binary), "sha256": digest(binary)},
        "timing": {
            "basis": "device",
            "boundary": "complete_call",
            "unit": "us",
            "warmup": 20,
            "iterations": 100,
            "synchronization": "device_event",
            "samples_us": [3.8, 3.9, 3.9, 3.8],
        },
        "profile": {
            "tool": "msprof",
            "raw_files": [str(raw)],
            "summary_file": str(summary),
        },
    }
    script = load_script("profile-evidence", "validate_profile_evidence.py")

    report = script.validate_profile_evidence(
        payload,
        hardware_identity(),
        expected_identity_path=identity_path,
    )

    assert report["status"] == "pass", report
    assert report["checks"]["raw_profile"] is True


def test_performance_acceptance_cli_writes_report(tmp_path: Path) -> None:
    input_path = tmp_path / "comparison.json"
    output_path = tmp_path / "acceptance.json"
    input_path.write_text(json.dumps(performance_payload()), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(SKILL_ROOT / "performance-acceptance/scripts/validate_performance.py"),
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(output_path.read_text(encoding="utf-8"))["status"] == "pass"

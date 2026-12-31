"""Validate the source-to-build-to-loaded runtime identity chain."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")
DEVICE = re.compile(r"^npu:\d+$")


def _load_mapping(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        try:
            value = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            raise ValueError(f"{label} could not be parsed: {error}") from error
    except OSError as error:
        raise ValueError(f"{label} could not be read: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a mapping")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_timestamp(value: Any) -> dt.datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _artifact(mapping: Any, label: str, errors: list[str]) -> tuple[str | None, str | None]:
    if not isinstance(mapping, dict):
        errors.append(f"{label} must be a mapping")
        return None, None
    path_value = mapping.get("path")
    digest = mapping.get("sha256")
    if not isinstance(path_value, str) or not path_value.strip():
        errors.append(f"{label}.path must be a non-empty path")
        path_value = None
    if not isinstance(digest, str) or not HEX_DIGEST.fullmatch(digest):
        errors.append(f"{label}.sha256 must be a lowercase SHA256 digest")
        digest = None
    if path_value:
        path = Path(path_value)
        if not path.is_file():
            errors.append(f"{label}.path does not exist: {path}")
        elif digest and _sha256(path) != digest:
            errors.append(f"{label}.sha256 does not match {path}")
    return path_value, digest


def _expected_hardware(path: Path) -> dict[str, str]:
    payload = _load_mapping(path, "hardware config")
    return {
        "soc": str(payload.get("soc", "")),
        "target_hardware": str(payload.get("target_hardware", "")),
        "cann_version": str(payload.get("cann_version", "")),
    }


def validate_execution_identity(
    payload: dict[str, Any],
    expected_hardware: dict[str, str] | None = None,
    *,
    expected_workflow_sha256: str | None = None,
    max_age_seconds: float | None = None,
    now: dt.datetime | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    checks = {
        "schema": payload.get("schema_version") == 1,
        "provenance_chain": False,
        "hardware": False,
        "runtime": False,
        "artifacts": False,
        "freshness": False,
    }
    if not checks["schema"]:
        errors.append("schema_version must be 1")
    for field in ("operator", "backend", "commit", "workflow_sha256"):
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            errors.append(f"{field} must be a non-empty string")
    if not isinstance(payload.get("workflow_sha256"), str) or not HEX_DIGEST.fullmatch(
        payload["workflow_sha256"]
    ):
        errors.append("workflow_sha256 must be a lowercase SHA256 digest")
    elif expected_workflow_sha256 and payload["workflow_sha256"] != expected_workflow_sha256:
        errors.append("workflow_sha256 does not match the current workflow")

    source_path, source_digest = _artifact(payload.get("source"), "source", errors)
    build_path, build_digest = _artifact(payload.get("build"), "build", errors)
    loaded_path, loaded_digest = _artifact(payload.get("loaded"), "loaded", errors)
    build = payload.get("build") if isinstance(payload.get("build"), dict) else {}
    loaded = payload.get("loaded") if isinstance(payload.get("loaded"), dict) else {}
    if build.get("source_sha256") != source_digest:
        errors.append("build.source_sha256 must match source.sha256")
    if loaded.get("build_sha256") != build_digest:
        errors.append("loaded.build_sha256 must match build.sha256")
    runtime = payload.get("runtime")
    if not isinstance(runtime, dict):
        errors.append("runtime must be a mapping")
        runtime = {}
    if runtime.get("loaded_sha256") != loaded_digest:
        errors.append("runtime.loaded_sha256 must match loaded.sha256")
    if (
        source_path
        and build_path
        and loaded_path
        and source_digest
        and build_digest
        and loaded_digest
    ):
        if not any(error.startswith(("source", "build", "loaded", "runtime")) for error in errors):
            checks["provenance_chain"] = True

    hardware = payload.get("hardware")
    if not isinstance(hardware, dict):
        errors.append("hardware must be a mapping")
        hardware = {}
    for field in ("soc", "target_hardware", "cann_version"):
        if not isinstance(hardware.get(field), str) or not hardware[field].strip():
            errors.append(f"hardware.{field} must be a non-empty string")
    if not isinstance(hardware.get("device"), str) or DEVICE.fullmatch(hardware["device"]) is None:
        errors.append("hardware.device must match npu:<index>")
    if expected_hardware:
        for field, expected in expected_hardware.items():
            if expected and hardware.get(field) != expected:
                errors.append(
                    f"hardware.{field} mismatch: expected {expected!r}, "
                    f"got {hardware.get(field)!r}"
                )
    if not any(error.startswith("hardware") for error in errors):
        checks["hardware"] = True

    for field in ("loader", "entry", "timing_basis"):
        if not isinstance(runtime.get(field), str) or not runtime[field].strip():
            errors.append(f"runtime.{field} must be a non-empty string")
    if runtime.get("timing_basis") != "device":
        errors.append("runtime.timing_basis must be 'device'")
    if not any(error.startswith("runtime") for error in errors):
        checks["runtime"] = True

    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, dict):
        errors.append("artifacts must be a mapping")
        artifacts = {}
    for field in ("baseline", "precision"):
        value = artifacts.get(field)
        if not isinstance(value, str) or not value.strip() or not Path(value).is_file():
            errors.append(f"artifacts.{field} must reference an existing file")
    if not any(error.startswith("artifacts") for error in errors):
        checks["artifacts"] = True

    captured = _parse_timestamp(payload.get("captured_at"))
    if captured is None:
        errors.append("captured_at must be an ISO-8601 timestamp")
    else:
        reference_now = now or dt.datetime.now(dt.timezone.utc)
        age = (reference_now - captured).total_seconds()
        if age < -60:
            errors.append("captured_at is in the future")
        elif max_age_seconds is not None and age > max_age_seconds:
            errors.append(
                f"execution identity is stale: age={age:.1f}s limit={max_age_seconds:.1f}s"
            )
        else:
            checks["freshness"] = True

    return {
        "schema_version": 1,
        "status": "pass" if not errors else "fail",
        "operator": payload.get("operator"),
        "backend": payload.get("backend"),
        "commit": payload.get("commit"),
        "checks": checks,
        "identity": {
            "source_path": source_path,
            "source_sha256": source_digest,
            "build_path": build_path,
            "build_sha256": build_digest,
            "loaded_path": loaded_path,
            "loaded_sha256": loaded_digest,
        },
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--hardware-config", default=str(ROOT / "config/hardware_910c.yaml"), type=Path
    )
    parser.add_argument("--workflow-config", type=Path)
    parser.add_argument("--max-age-seconds", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        expected_workflow = None
        if args.workflow_config:
            expected_workflow = hashlib.sha256(args.workflow_config.read_bytes()).hexdigest()
        report = validate_execution_identity(
            _load_mapping(args.input, "execution identity"),
            _expected_hardware(args.hardware_config),
            expected_workflow_sha256=expected_workflow,
            max_age_seconds=args.max_age_seconds,
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        report = {"schema_version": 1, "status": "fail", "errors": [str(error)]}
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

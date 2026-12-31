"""Validate a source-to-profile evidence manifest for an Ascend run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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


def _check_file(
    mapping: Any, label: str, errors: list[str], *, non_empty: bool = True
) -> str | None:
    if not isinstance(mapping, dict):
        errors.append(f"{label} must be a mapping")
        return None
    path_value = mapping.get("path")
    digest = mapping.get("sha256")
    if not isinstance(path_value, str) or not path_value.strip():
        errors.append(f"{label}.path must be a non-empty path")
        return None
    if not isinstance(digest, str) or not HEX_DIGEST.fullmatch(digest):
        errors.append(f"{label}.sha256 must be a lowercase SHA256 digest")
    path = Path(path_value)
    if not path.is_file():
        errors.append(f"{label}.path does not exist: {path}")
    elif non_empty and path.stat().st_size == 0:
        errors.append(f"{label}.path must not be empty: {path}")
    elif isinstance(digest, str) and HEX_DIGEST.fullmatch(digest) and _sha256(path) != digest:
        errors.append(f"{label}.sha256 does not match {path}")
    return path_value


def _expected_hardware(path: Path) -> dict[str, str]:
    payload = _load_mapping(path, "hardware config")
    return {
        "soc": str(payload.get("soc", "")),
        "target_hardware": str(payload.get("target_hardware", "")),
        "cann_version": str(payload.get("cann_version", "")),
    }


def validate_profile_evidence(
    payload: dict[str, Any],
    expected_hardware: dict[str, str] | None = None,
    *,
    expected_identity_path: Path | None = None,
    min_samples: int = 3,
) -> dict[str, Any]:
    errors: list[str] = []
    checks = {
        "schema": payload.get("schema_version") == 1,
        "identity": False,
        "hardware": False,
        "workload": False,
        "timing": False,
        "raw_profile": False,
    }
    if not checks["schema"]:
        errors.append("schema_version must be 1")
    for field in ("run_id", "operator", "backend", "commit"):
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            errors.append(f"{field} must be a non-empty string")
    case_id = payload.get("case_id")
    if isinstance(case_id, bool) or not isinstance(case_id, int) or case_id <= 0:
        errors.append("case_id must be a positive integer")

    source = payload.get("source")
    binary = payload.get("binary")
    _check_file(source, "source", errors)
    _check_file(binary, "binary", errors)
    loaded = payload.get("loaded")
    _check_file(loaded, "loaded", errors)
    if (
        isinstance(binary, dict)
        and isinstance(loaded, dict)
        and binary.get("sha256") != loaded.get("sha256")
    ):
        errors.append("binary.sha256 must match loaded.sha256")
    if not any(error.startswith(("source", "binary", "loaded")) for error in errors):
        checks["identity"] = True

    hardware = payload.get("hardware")
    if not isinstance(hardware, dict):
        errors.append("hardware must be a mapping")
        hardware = {}
    for field in ("soc", "target_hardware", "cann_version"):
        if not isinstance(hardware.get(field), str) or not hardware[field].strip():
            errors.append(f"hardware.{field} must be a non-empty string")
    if not isinstance(hardware.get("device"), str) or DEVICE.fullmatch(hardware["device"]) is None:
        errors.append("hardware.device must match npu:<index>")
    frequency = hardware.get("frequency_mhz")
    if (
        isinstance(frequency, bool)
        or not isinstance(frequency, (int, float))
        or not math.isfinite(frequency)
        or frequency <= 0
    ):
        errors.append("hardware.frequency_mhz must be a positive finite number")
    if expected_hardware:
        for field, expected in expected_hardware.items():
            if expected and hardware.get(field) != expected:
                errors.append(
                    f"hardware.{field} mismatch: expected {expected!r}, "
                    f"got {hardware.get(field)!r}"
                )
    if not any(error.startswith("hardware") for error in errors):
        checks["hardware"] = True

    workload = payload.get("workload")
    if not isinstance(workload, dict):
        errors.append("workload must be a mapping")
        workload = {}
    shape = workload.get("shape")
    if not isinstance(shape, list) or not shape or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0 for value in shape
    ):
        errors.append("workload.shape must be a non-empty list of positive integers")
    if not isinstance(workload.get("dtype"), str) or not workload["dtype"].strip():
        errors.append("workload.dtype must be a non-empty string")
    if not any(error.startswith("workload") for error in errors):
        checks["workload"] = True

    timing = payload.get("timing")
    if not isinstance(timing, dict):
        errors.append("timing must be a mapping")
        timing = {}
    if timing.get("basis") != "device":
        errors.append("timing.basis must be 'device'")
    if timing.get("boundary") != "complete_call":
        errors.append("timing.boundary must be 'complete_call'")
    if timing.get("unit") != "us":
        errors.append("timing.unit must be 'us'")
    if timing.get("synchronization") not in {"device_event", "stream_synchronize"}:
        errors.append("timing.synchronization must be device_event or stream_synchronize")
    warmup = timing.get("warmup")
    iterations = timing.get("iterations")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        errors.append("timing.warmup must be a non-negative integer")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations <= 0:
        errors.append("timing.iterations must be a positive integer")
    samples = timing.get("samples_us")
    if not isinstance(samples, list) or len(samples) < min_samples:
        errors.append(f"timing.samples_us must contain at least {min_samples} samples")
    elif any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in samples
    ):
        errors.append("timing.samples_us must contain finite positive numbers")
    if not any(error.startswith("timing") for error in errors):
        checks["timing"] = True

    profile = payload.get("profile")
    if not isinstance(profile, dict):
        errors.append("profile must be a mapping")
        profile = {}
    if not isinstance(profile.get("tool"), str) or not profile["tool"].strip():
        errors.append("profile.tool must be a non-empty string")
    raw_files = profile.get("raw_files")
    if not isinstance(raw_files, list) or not raw_files:
        errors.append("profile.raw_files must be a non-empty list")
        raw_files = []
    else:
        for index, value in enumerate(raw_files, start=1):
            if not isinstance(value, str) or not value.strip():
                errors.append(f"profile.raw_files[{index}] must be a non-empty path")
                continue
            path = Path(value)
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"profile.raw_files[{index}] must reference a non-empty file: {path}")
    summary_file = profile.get("summary_file")
    if summary_file is not None and (
        not isinstance(summary_file, str) or not Path(summary_file).is_file()
    ):
        errors.append("profile.summary_file must reference an existing file")
    identity_artifact = payload.get("execution_identity_artifact")
    if not isinstance(identity_artifact, str) or not Path(identity_artifact).is_file():
        errors.append("execution_identity_artifact must reference an existing report")
    else:
        identity = _load_mapping(Path(identity_artifact), "execution identity artifact")
        if identity.get("status") != "pass":
            errors.append("execution identity artifact must have status pass")
        if identity.get("commit") and identity.get("commit") != payload.get("commit"):
            errors.append("execution identity commit does not match profile commit")
        if expected_identity_path and (
            Path(identity_artifact).resolve() != expected_identity_path.resolve()
        ):
            errors.append("execution identity artifact does not match the expected path")
    if not any(error.startswith(("profile", "execution_identity")) for error in errors):
        checks["raw_profile"] = True

    return {
        "schema_version": 1,
        "status": "pass" if not errors else "fail",
        "run_id": payload.get("run_id"),
        "operator": payload.get("operator"),
        "case_id": payload.get("case_id"),
        "checks": checks,
        "errors": errors,
        "warnings": [],
        "evidence": {
            "source": source.get("path") if isinstance(source, dict) else None,
            "binary": binary.get("path") if isinstance(binary, dict) else None,
            "loaded": loaded.get("path") if isinstance(loaded, dict) else None,
            "raw_files": raw_files,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--hardware-config", default=str(ROOT / "config/hardware_910c.yaml"), type=Path
    )
    parser.add_argument("--execution-identity", type=Path)
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = validate_profile_evidence(
            _load_mapping(args.input, "profile evidence"),
            _expected_hardware(args.hardware_config),
            expected_identity_path=args.execution_identity,
            min_samples=args.min_samples,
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

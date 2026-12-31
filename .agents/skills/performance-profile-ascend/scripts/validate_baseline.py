"""Validate baseline provenance and timing integrity before reuse.

The validator is dependency-light and never executes candidate code.  A
baseline is reusable only when its task contract, source, hardware, timing
basis, precision result, and samples are all explicit and match the current
campaign metadata.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
HEX_DIGEST = re.compile(r"^[0-9a-f]{64}$")
VALID_KINDS = {"reference", "architecture"}
VALID_TIMING_BASES = {"device", "e2e"}
HOST_BOUND_LIMIT = 0.20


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


def _digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def validate_baseline(
    baseline: dict[str, Any],
    expected: dict[str, Any] | None = None,
    *,
    max_age_seconds: float | None = None,
    now: dt.datetime | None = None,
    host_bound_limit: float = HOST_BOUND_LIMIT,
) -> dict[str, Any]:
    """Return a machine-readable integrity report for one baseline mapping."""

    errors: list[str] = []
    warnings: list[str] = []
    expected = expected or {}
    if baseline.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    kind = baseline.get("kind", baseline.get("baseline_kind"))
    if kind not in VALID_KINDS:
        errors.append("kind must be 'reference' or 'architecture'")
    operator = baseline.get("operator")
    if not isinstance(operator, str) or not operator.strip():
        errors.append("operator must be a non-empty string")
    for field in ("contract_sha256", "source_digest", "workflow_sha256"):
        value = baseline.get(field)
        if not isinstance(value, str) or not HEX_DIGEST.fullmatch(value):
            errors.append(f"{field} must be a lowercase SHA256 digest")

    hardware = baseline.get("hardware")
    if not isinstance(hardware, dict):
        errors.append("hardware must be a mapping")
        hardware = {}
    for field in ("soc", "target_hardware", "cann_version"):
        if not isinstance(hardware.get(field), str) or not hardware[field].strip():
            errors.append(f"hardware.{field} must be a non-empty string")

    timing = baseline.get("timing")
    if not isinstance(timing, dict):
        errors.append("timing must be a mapping")
        timing = {}
    basis = timing.get("basis")
    if basis not in VALID_TIMING_BASES:
        errors.append("timing.basis must be 'device' or 'e2e'")
    median = timing.get("median_us")
    if (
        isinstance(median, bool)
        or not isinstance(median, (int, float))
        or not math.isfinite(median)
        or median <= 0
    ):
        errors.append("timing.median_us must be a finite positive number")
    samples = timing.get("samples_us")
    if not isinstance(samples, list) or len(samples) < 3:
        errors.append("timing.samples_us must contain at least three samples")
    elif any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
        for value in samples
    ):
        errors.append("timing.samples_us must contain finite positive numbers")
    host_ratio = timing.get("host_bound_ratio")
    if (
        isinstance(host_ratio, bool)
        or not isinstance(host_ratio, (int, float))
        or not math.isfinite(host_ratio)
        or not 0 <= host_ratio <= 1
    ):
        errors.append("timing.host_bound_ratio must be between 0 and 1")
    host_status = timing.get("host_bound_status")
    if host_status not in {"device_bound", "host_bound", "mixed"}:
        errors.append("timing.host_bound_status must be device_bound, host_bound, or mixed")
    if isinstance(host_ratio, (int, float)) and host_ratio > host_bound_limit:
        errors.append(
            f"timing.host_bound_ratio {host_ratio:.4f} exceeds limit {host_bound_limit:.4f}"
        )
    if host_status != "device_bound":
        errors.append("timing.host_bound_status must be device_bound for baseline reuse")

    precision = baseline.get("precision")
    if not isinstance(precision, dict):
        errors.append("precision must be a mapping")
        precision = {}
    if precision.get("pass") is not True:
        errors.append("precision.pass must be true")
    if precision.get("all_cases_passed") is not True:
        errors.append("precision.all_cases_passed must be true")
    if not isinstance(precision.get("artifact"), str) or not precision["artifact"].strip():
        errors.append("precision.artifact must identify the precision gate artifact")

    captured = _parse_timestamp(baseline.get("captured_at"))
    if captured is None:
        errors.append("captured_at must be an ISO-8601 timestamp")
    elif max_age_seconds is not None:
        reference_now = now or dt.datetime.now(dt.timezone.utc)
        age = (reference_now - captured).total_seconds()
        if age < -60:
            errors.append("captured_at is in the future")
        elif age > max_age_seconds:
            errors.append(f"baseline is stale: age={age:.1f}s limit={max_age_seconds:.1f}s")

    comparisons = {
        "operator": operator,
        "contract_sha256": baseline.get("contract_sha256"),
        "source_digest": baseline.get("source_digest"),
        "workflow_sha256": baseline.get("workflow_sha256"),
        "timing_basis": basis,
        "soc": hardware.get("soc"),
        "target_hardware": hardware.get("target_hardware"),
        "cann_version": hardware.get("cann_version"),
    }
    expected_keys = {
        "operator",
        "contract_sha256",
        "source_digest",
        "workflow_sha256",
        "timing_basis",
        "soc",
        "target_hardware",
        "cann_version",
    }
    for key in expected_keys:
        if key in expected and expected[key] is not None and comparisons[key] != expected[key]:
            errors.append(
                f"baseline {key} mismatch: expected {expected[key]!r}, got {comparisons[key]!r}"
            )

    return {
        "schema_version": 1,
        "status": "pass" if not errors else "fail",
        "kind": kind,
        "operator": operator,
        "checks": {
            "provenance": not any("digest" in error or "operator" in error for error in errors),
            "hardware": not any(
                error.startswith("hardware") or "hardware" in error for error in errors
            ),
            "timing": not any(error.startswith("timing") or "stale" in error for error in errors),
            "precision": not any(error.startswith("precision") for error in errors),
            "freshness": not any("stale" in error or "future" in error for error in errors),
        },
        "errors": errors,
        "warnings": warnings,
    }


def expected_from_files(
    *,
    task_card: Path | None = None,
    hardware_config: Path | None = None,
    workflow_config: Path | None = None,
    source: Path | None = None,
    timing_basis: str | None = None,
) -> dict[str, Any]:
    """Build expected identity fields from repository-owned metadata."""

    expected: dict[str, Any] = {}
    if task_card:
        card = _load_mapping(task_card, "task card")
        expected["operator"] = card.get("operator")
        contract = card.get("contract") if isinstance(card.get("contract"), dict) else {}
        expected["contract_sha256"] = contract.get("content_sha256")
    if hardware_config:
        hardware = _load_mapping(hardware_config, "hardware config")
        expected.update(
            {
                "soc": hardware.get("soc"),
                "target_hardware": hardware.get("target_hardware"),
                "cann_version": hardware.get("cann_version"),
            }
        )
    if workflow_config:
        expected["workflow_sha256"] = _digest_file(workflow_config)
    if source:
        expected["source_digest"] = _digest_file(source)
    if timing_basis:
        expected["timing_basis"] = timing_basis
    return expected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--task-card", type=Path)
    parser.add_argument("--hardware-config", type=Path)
    parser.add_argument("--workflow-config", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--timing-basis", choices=sorted(VALID_TIMING_BASES))
    parser.add_argument("--max-age-seconds", type=float)
    parser.add_argument("--host-bound-limit", type=float, default=HOST_BOUND_LIMIT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        baseline = _load_mapping(args.baseline, "baseline")
        expected = expected_from_files(
            task_card=args.task_card,
            hardware_config=args.hardware_config,
            workflow_config=args.workflow_config,
            source=args.source,
            timing_basis=args.timing_basis,
        )
        report = validate_baseline(
            baseline,
            expected,
            max_age_seconds=args.max_age_seconds,
            host_bound_limit=args.host_bound_limit,
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        report = {"schema_version": 1, "status": "fail", "errors": [str(error)]}
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report.get("status") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

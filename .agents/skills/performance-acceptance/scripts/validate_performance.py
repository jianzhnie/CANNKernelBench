"""Validate per-case performance acceptance for an Ascend benchmark comparison."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[4]
VALID_TIMING_BASES = {"device", "e2e"}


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


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    number = float(value)
    if positive and number <= 0:
        raise ValueError(f"{label} must be positive")
    return number


def _samples(value: Any, label: str, minimum: int) -> list[float]:
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError(f"{label} must contain at least {minimum} samples")
    return [_number(item, f"{label}[{index}]", positive=True) for index, item in enumerate(value)]


def _stats(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    mean = statistics.fmean(samples)
    std = statistics.stdev(samples) if len(samples) > 1 else 0.0
    return {
        "median_us": float(statistics.median(samples)),
        "mean_us": float(mean),
        "std_us": float(std),
        "cv": float(std / mean) if mean else 0.0,
        "p10_us": float(ordered[max(0, math.ceil(len(samples) * 0.1) - 1)]),
        "p90_us": float(ordered[max(0, math.ceil(len(samples) * 0.9) - 1)]),
    }


def _expected_hardware(path: Path) -> dict[str, str]:
    payload = _load_mapping(path, "hardware config")
    return {
        "soc": str(payload.get("soc", "")),
        "target_hardware": str(payload.get("target_hardware", "")),
        "cann_version": str(payload.get("cann_version", "")),
    }


def validate_performance(
    payload: dict[str, Any],
    expected_hardware: dict[str, str] | None = None,
    *,
    min_samples: int = 3,
    timing_basis: str = "device",
    max_coefficient_of_variation: float = 0.05,
    min_geomean_speedup: float = 1.0,
    no_regression_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Return a machine-readable performance acceptance report."""

    errors: list[str] = []
    warnings: list[str] = []
    checks = {
        "schema": False,
        "hardware": False,
        "timing": False,
        "samples": False,
        "precision": False,
        "per_case_no_regression": False,
        "aggregation": False,
        "noise_floor": True,
    }
    if payload.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    else:
        checks["schema"] = True
    operator = payload.get("operator")
    if not isinstance(operator, str) or not operator.strip():
        errors.append("operator must be a non-empty string")
    backend = payload.get("backend")
    if not isinstance(backend, str) or not backend.strip():
        errors.append("backend must be a non-empty string")

    hardware = payload.get("hardware")
    if not isinstance(hardware, dict):
        errors.append("hardware must be a mapping")
        hardware = {}
    for field in ("soc", "target_hardware", "cann_version"):
        if not isinstance(hardware.get(field), str) or not hardware[field].strip():
            errors.append(f"hardware.{field} must be a non-empty string")
    if expected_hardware:
        for field, expected in expected_hardware.items():
            if expected and hardware.get(field) != expected:
                errors.append(
                    f"hardware.{field} mismatch: expected {expected!r}, got {hardware.get(field)!r}"
                )
    if not any(error.startswith("hardware") for error in errors):
        checks["hardware"] = True

    timing = payload.get("timing")
    if not isinstance(timing, dict):
        errors.append("timing must be a mapping")
        timing = {}
    if timing.get("basis") != timing_basis or timing_basis not in VALID_TIMING_BASES:
        errors.append(f"timing.basis must be {timing_basis!r}")
    if timing.get("boundary") != "complete_call":
        errors.append("timing.boundary must be 'complete_call'")
    if timing.get("unit") != "us":
        errors.append("timing.unit must be 'us'")
    warmup = timing.get("warmup")
    iterations = timing.get("iterations")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        errors.append("timing.warmup must be a non-negative integer")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations <= 0:
        errors.append("timing.iterations must be a positive integer")
    if timing.get("synchronization") not in {"device_event", "stream_synchronize"}:
        errors.append("timing.synchronization must be device_event or stream_synchronize")
    if not any(error.startswith("timing") for error in errors):
        checks["timing"] = True

    if payload.get("precision_pass") is not True:
        errors.append("precision_pass must be true")
    else:
        checks["precision"] = True

    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        errors.append("cases must be a non-empty list")
        cases = []
    case_results: list[dict[str, Any]] = []
    speedups: list[float] = []
    case_regressions: list[str] = []
    sample_errors: list[str] = []
    cv_errors: list[str] = []
    for index, case in enumerate(cases, start=1):
        label = f"cases[{index}]"
        if not isinstance(case, dict):
            sample_errors.append(f"{label} must be a mapping")
            continue
        case_id = case.get("case_id")
        if isinstance(case_id, bool) or not isinstance(case_id, int) or case_id <= 0:
            sample_errors.append(f"{label}.case_id must be a positive integer")
            continue
        baseline = case.get("baseline")
        candidate = case.get("candidate")
        if not isinstance(baseline, dict) or not isinstance(candidate, dict):
            sample_errors.append(f"{label} must contain baseline and candidate mappings")
            continue
        try:
            baseline_stats = _stats(
                _samples(baseline.get("samples_us"), f"{label}.baseline.samples_us", min_samples)
            )
            candidate_stats = _stats(
                _samples(candidate.get("samples_us"), f"{label}.candidate.samples_us", min_samples)
            )
        except ValueError as error:
            sample_errors.append(str(error))
            continue
        if baseline_stats["cv"] > max_coefficient_of_variation:
            cv_errors.append(
                f"case {case_id} baseline CV {baseline_stats['cv']:.6f} exceeds "
                f"{max_coefficient_of_variation:.6f}"
            )
        if candidate_stats["cv"] > max_coefficient_of_variation:
            cv_errors.append(
                f"case {case_id} candidate CV {candidate_stats['cv']:.6f} exceeds "
                f"{max_coefficient_of_variation:.6f}"
            )
        speedup = baseline_stats["median_us"] / candidate_stats["median_us"]
        speedups.append(speedup)
        regression = candidate_stats["median_us"] > baseline_stats["median_us"] * (
            1.0 + no_regression_tolerance
        )
        if regression:
            case_regressions.append(
                f"case {case_id} regressed from {baseline_stats['median_us']:.6f}us "
                f"to {candidate_stats['median_us']:.6f}us"
            )
        case_results.append(
            {
                "case_id": case_id,
                "baseline": baseline_stats,
                "candidate": candidate_stats,
                "speedup": speedup,
                "regression": regression,
            }
        )

    if sample_errors:
        errors.extend(sample_errors)
    else:
        checks["samples"] = True
    if cv_errors:
        errors.extend(cv_errors)
    if case_regressions:
        errors.extend(case_regressions)
    else:
        checks["per_case_no_regression"] = bool(case_results)

    geomean = None
    if speedups:
        geomean = math.exp(sum(math.log(value) for value in speedups) / len(speedups))
        if geomean < min_geomean_speedup:
            errors.append(
                f"geometric mean speedup {geomean:.6f} is below minimum {min_geomean_speedup:.6f}"
            )
        else:
            checks["aggregation"] = True
        acceptance = payload.get("acceptance")
        noise_floor = acceptance.get("noise_floor_ratio") if isinstance(acceptance, dict) else None
        if noise_floor is not None:
            try:
                noise_floor_value = _number(noise_floor, "acceptance.noise_floor_ratio")
                if geomean - 1.0 < noise_floor_value:
                    checks["noise_floor"] = False
                    warnings.append(
                        "measured gain is below the noise floor; record a stop decision"
                    )
            except ValueError as error:
                errors.append(str(error))
    else:
        errors.append("at least one valid case is required for aggregation")

    accepted = not errors
    promotion_eligible = accepted and checks["noise_floor"]
    if accepted and not promotion_eligible:
        warnings.append("performance acceptance passed without a promotion-eligible net gain")
    return {
        "schema_version": 1,
        "status": "pass" if accepted else "fail",
        "promotion_eligible": promotion_eligible,
        "operator": operator,
        "backend": backend,
        "checks": checks,
        "summary": {
            "case_count": len(case_results),
            "geometric_mean_speedup": geomean,
            "min_speedup": min(speedups) if speedups else None,
            "max_speedup": max(speedups) if speedups else None,
            "max_cv": max((row["candidate"]["cv"] for row in case_results), default=None),
        },
        "cases": case_results,
        "errors": errors,
        "warnings": warnings,
        "validated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument(
        "--hardware-config", default=str(ROOT / "config" / "hardware_910c.yaml"), type=Path
    )
    parser.add_argument("--timing-basis", choices=sorted(VALID_TIMING_BASES), default="device")
    parser.add_argument("--min-samples", type=int, default=3)
    parser.add_argument("--max-coefficient-of-variation", type=float, default=0.05)
    parser.add_argument("--min-geomean-speedup", type=float, default=1.0)
    parser.add_argument("--no-regression-tolerance", type=float, default=0.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = validate_performance(
            _load_mapping(args.input, "performance comparison"),
            _expected_hardware(args.hardware_config),
            min_samples=args.min_samples,
            timing_basis=args.timing_basis,
            max_coefficient_of_variation=args.max_coefficient_of_variation,
            min_geomean_speedup=args.min_geomean_speedup,
            no_regression_tolerance=args.no_regression_tolerance,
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

"""Compute a local CANNBench Eq.4 score from platform-aligned measurements.

The input is a tab-separated table with one row per case. The score follows
the CANNBot evaluator and is intended for local estimates only. Official
results still require a CANNBench Job report with its pinned metadata.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import yaml

from .cannbench_scoring import (
    OPERATOR_SCORE_CAP,
    PER_CASE_SCORE_CAP,
    PERF_METRIC_ENV,
    SCORE_WEIGHTS_ENV,
    CaseMeasurement,
    compute_perf_score,
    resolve_perf_metric,
    resolve_score_weights,
    score_operator,
)

GOAL_CONFIG = Path(__file__).parents[2] / "config" / "execution_goal.yaml"


def parse_boolean(value: str | None, *, default: bool | None = None) -> bool:
    """Parse a strict boolean cell."""

    if value is None or not value.strip():
        if default is not None:
            return default
        raise ValueError("boolean value is empty")
    normalized = value.strip().lower()
    if normalized in {"1", "true", "pass", "yes"}:
        return True
    if normalized in {"0", "false", "fail", "no"}:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def parse_timing(value: str | None) -> float | None:
    """Parse a timing cell, preserving an empty cell as an unknown metric."""

    if value is None or not value.strip():
        return None
    return float(value)


def read_measurements(path: Path) -> list[CaseMeasurement]:
    """Read platform-aligned measurements and validate required columns."""

    required_fields = {
        "operator",
        "candidate_us",
        "baseline_us",
        "hardware_us",
        "precision_pass",
        "compile_pass",
        "runtime_pass",
    }
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        fields = set(reader.fieldnames or ())
        missing_fields = required_fields - fields
        if missing_fields:
            raise ValueError(f"missing measurement fields: {sorted(missing_fields)}")
        measurements = []
        for row in reader:
            measurements.append(
                CaseMeasurement(
                    operator=row["operator"],
                    candidate_microseconds=parse_timing(row.get("candidate_us")),
                    baseline_microseconds=parse_timing(row.get("baseline_us")),
                    hardware_microseconds=parse_timing(row.get("hardware_us")),
                    precision_pass=parse_boolean(row.get("precision_pass")),
                    compile_pass=parse_boolean(row.get("compile_pass")),
                    runtime_pass=parse_boolean(row.get("runtime_pass")),
                    npu_kernel_detected=parse_boolean(
                        row.get("npu_kernel_detected"), default=True
                    ),
                    perf_collection_failed=parse_boolean(
                        row.get("perf_collection_failed"), default=False
                    ),
                    reference_valid=parse_boolean(
                        row.get("reference_valid"), default=True
                    ),
                )
            )
    if not measurements:
        raise ValueError("measurement table is empty")
    return measurements


def hap_score(
    candidate_microseconds: float,
    baseline_microseconds: float,
    hardware_microseconds: float,
    per_case_cap: float = PER_CASE_SCORE_CAP,
    metric: str | None = None,
) -> float | None:
    """Compatibility wrapper for CANNBench's single-case HAP score."""

    return compute_perf_score(
        candidate_microseconds,
        baseline_microseconds,
        hardware_microseconds,
        metric=metric,
        per_case_cap=per_case_cap,
    )


def operator_score(
    measurements: list[CaseMeasurement],
    compile_weight: float | None = None,
    precision_weight: float | None = None,
    performance_weight: float | None = None,
    per_case_cap: float = PER_CASE_SCORE_CAP,
    *,
    bonus_weight: float | None = None,
    weights: str | None = None,
    default_weights: str | None = None,
    metric: str | None = None,
    operator_cap: float = OPERATOR_SCORE_CAP,
) -> float | None:
    """Return Eq.4 while retaining the historical helper signature."""

    explicit_values = (
        compile_weight,
        precision_weight,
        performance_weight,
        bonus_weight,
    )
    if all(value is None for value in explicit_values):
        return score_operator(
            measurements,
            weights=weights,
            default_weights=default_weights,
            metric=metric,
            per_case_cap=per_case_cap,
            operator_cap=operator_cap,
        ).total_score

    profile = resolve_score_weights(weights, default=default_weights)
    values = (
        profile.wc if compile_weight is None else compile_weight,
        profile.wf if precision_weight is None else precision_weight,
        profile.wp if performance_weight is None else performance_weight,
        profile.wb if bonus_weight is None else bonus_weight,
    )
    return _score_with_explicit_weights(
        measurements,
        values,
        metric=metric,
        per_case_cap=per_case_cap,
        operator_cap=operator_cap,
    )


def _score_with_explicit_weights(
    measurements: list[CaseMeasurement],
    values: tuple[float, float, float, float],
    *,
    metric: str | None,
    per_case_cap: float,
    operator_cap: float,
) -> float | None:
    """Evaluate explicit weights without mutating the shared profile table."""

    cases = tuple(measurements)
    if not cases:
        return 0.0
    total = len(cases)
    if any(not case.reference_valid for case in cases):
        return None
    if any(not case.compile_pass for case in cases):
        return 0.0
    compile_failures = sum(not case.runtime_pass for case in cases)
    passed = sum(case.runtime_pass and case.precision_pass for case in cases)
    performance_sum = 0.0
    for case in cases:
        if not case.runtime_pass or not case.precision_pass:
            continue
        if not case.npu_kernel_detected and not case.perf_collection_failed:
            return 0.0
        score = compute_perf_score(
            case.candidate_microseconds,
            case.baseline_microseconds,
            case.hardware_microseconds,
            metric=metric,
            per_case_cap=per_case_cap,
        )
        if score is not None:
            performance_sum += score
    wc, wf, wp, wb = values
    total_score = (
        (total - compile_failures) * wc / total * 100.0
        + passed * wf / total * 100.0
        + wb * float(passed == total) * 100.0
        + performance_sum * wp / total * 100.0
    )
    return min(total_score, operator_cap)


def load_goal(path: Path = GOAL_CONFIG) -> tuple[float, float, str, str, float, float]:
    """Read thresholds and local copies of active scoring metadata."""

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"goal config must be a mapping: {path}")
    return (
        float(payload["local_score_target_exclusive"]),
        float(payload["platform_score_target_exclusive"]),
        str(payload.get("score_weight_profile", "2")),
        str(payload.get("perf_metric", "eq3")),
        float(payload.get("per_case_score_cap", PER_CASE_SCORE_CAP)),
        float(payload.get("operator_score_cap", OPERATOR_SCORE_CAP)),
    )


def main() -> None:
    """Print per-operator Eq.4 estimates and target status."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--weights", choices=("1", "2"))
    parser.add_argument("--perf-metric", choices=("eq3", "eq3_log"))
    parser.add_argument("--compile-weight", type=float)
    parser.add_argument("--precision-weight", type=float)
    parser.add_argument("--performance-weight", type=float)
    parser.add_argument("--bonus-weight", type=float)
    parser.add_argument("--per-case-cap", type=float)
    parser.add_argument("--operator-cap", type=float)
    arguments = parser.parse_args()

    (
        local_target,
        platform_target,
        configured_weights,
        configured_metric,
        configured_case_cap,
        configured_operator_cap,
    ) = load_goal()
    weight_profile = arguments.weights or os.environ.get(
        SCORE_WEIGHTS_ENV, configured_weights
    )
    metric = arguments.perf_metric or os.environ.get(PERF_METRIC_ENV, configured_metric)
    metric = resolve_perf_metric(metric)
    case_cap = configured_case_cap if arguments.per_case_cap is None else arguments.per_case_cap
    operator_cap = (
        configured_operator_cap if arguments.operator_cap is None else arguments.operator_cap
    )

    measurements = read_measurements(arguments.measurements)
    grouped: dict[str, list[CaseMeasurement]] = {}
    for measurement in measurements:
        grouped.setdefault(measurement.operator, []).append(measurement)

    explicit_weights = any(
        value is not None
        for value in (
            arguments.compile_weight,
            arguments.precision_weight,
            arguments.performance_weight,
            arguments.bonus_weight,
        )
    )
    print("operator\tcases\tscore\tprecision\tstatus")
    total = 0.0
    total_known = True
    for operator in sorted(grouped):
        cases = grouped[operator]
        if explicit_weights:
            score = operator_score(
                cases,
                arguments.compile_weight,
                arguments.precision_weight,
                arguments.performance_weight,
                case_cap,
                bonus_weight=arguments.bonus_weight,
                weights=weight_profile,
                metric=metric,
                operator_cap=operator_cap,
            )
        else:
            score = score_operator(
                cases,
                weights=weight_profile,
                metric=metric,
                per_case_cap=case_cap,
                operator_cap=operator_cap,
            ).total_score
        passed = sum(case.precision_pass and case.runtime_pass for case in cases)
        if score is None:
            total_known = False
            formatted_score = "UNDETERMINED"
            status = "REFERENCE_INVALID"
        else:
            total += score
            formatted_score = f"{score:.6f}"
            status = "PASS" if passed == len(cases) else "PARTIAL"
        print(f"{operator}\t{len(cases)}\t{formatted_score}\t{passed}/{len(cases)}\t{status}")

    print(f"weight_profile={weight_profile}")
    print(f"perf_metric={metric}")
    if total_known:
        print(f"local_hap_score={total:.6f}")
        print(
            f"local_target={local_target:.0f} "
            f"target_reached={'true' if total > local_target else 'false'}"
        )
    else:
        print("local_hap_score=UNDETERMINED")
        print("local_target_reached=false reason=reference_invalid")
    print(f"platform_target={platform_target:.0f}")


if __name__ == "__main__":
    main()

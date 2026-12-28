"""Compute a local CANNBench HAP estimate from platform-aligned measurements."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

GOAL_CONFIG = Path(__file__).parents[2] / "config" / "execution_goal.yaml"
DEFAULT_PER_CASE_CAP = 3.0


@dataclass(frozen=True)
class CaseMeasurement:
    """One measured case with the anchors required by HAP."""

    operator: str
    candidate_microseconds: float
    baseline_microseconds: float
    hardware_microseconds: float
    precision_pass: bool
    compile_pass: bool
    runtime_pass: bool


def parse_boolean(value: str) -> bool:
    """Parse a strict boolean field from a measurement table."""
    normalized = value.strip().lower()
    if normalized in {"1", "true", "pass", "yes"}:
        return True
    if normalized in {"0", "false", "fail", "no"}:
        return False
    raise ValueError(f"invalid boolean value: {value!r}")


def read_measurements(path: Path) -> list[CaseMeasurement]:
    """Read tab-separated platform-aligned measurements."""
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
                    candidate_microseconds=float(row["candidate_us"]),
                    baseline_microseconds=float(row["baseline_us"]),
                    hardware_microseconds=float(row["hardware_us"]),
                    precision_pass=parse_boolean(row["precision_pass"]),
                    compile_pass=parse_boolean(row["compile_pass"]),
                    runtime_pass=parse_boolean(row["runtime_pass"]),
                )
            )
    if not measurements:
        raise ValueError("measurement table is empty")
    return measurements


def hap_score(
    candidate_microseconds: float,
    baseline_microseconds: float,
    hardware_microseconds: float,
    per_case_cap: float,
) -> float | None:
    """Return the current HAP score for one valid timing triple."""
    if not all(
        math.isfinite(value) and value > 0
        for value in (
            candidate_microseconds,
            baseline_microseconds,
            hardware_microseconds,
        )
    ):
        return None
    if candidate_microseconds < hardware_microseconds:
        return min(hardware_microseconds / candidate_microseconds, per_case_cap)
    denominator = (candidate_microseconds - hardware_microseconds) + (
        baseline_microseconds - hardware_microseconds
    )
    if denominator <= 0:
        return None
    return (baseline_microseconds - hardware_microseconds) / denominator


def operator_score(
    measurements: list[CaseMeasurement],
    compile_weight: float,
    precision_weight: float,
    performance_weight: float,
    per_case_cap: float,
) -> float:
    """Return one operator score under the selected platform weight profile."""
    if not measurements:
        return 0.0
    compile_runtime_gate = float(
        all(
            measurement.compile_pass and measurement.runtime_pass
            for measurement in measurements
        )
    )
    precision_and_performance = 0.0
    for measurement in measurements:
        if not measurement.precision_pass or not measurement.runtime_pass:
            continue
        performance_score = hap_score(
            measurement.candidate_microseconds,
            measurement.baseline_microseconds,
            measurement.hardware_microseconds,
            per_case_cap,
        )
        if performance_score is None:
            continue
        precision_and_performance += (
            precision_weight + performance_weight * performance_score
        )
    precision_and_performance /= len(measurements)
    return 100.0 * (compile_weight * compile_runtime_gate + precision_and_performance)


def load_goal() -> tuple[float, float]:
    """Read the active local and platform score thresholds."""
    payload = yaml.safe_load(GOAL_CONFIG.read_text(encoding="utf-8"))
    return (
        float(payload["local_score_target_exclusive"]),
        float(payload["platform_score_target_exclusive"]),
    )


def main() -> None:
    """Print per-operator HAP estimates and the active target status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("--compile-weight", type=float, default=0.2)
    parser.add_argument("--precision-weight", type=float, default=0.3)
    parser.add_argument("--performance-weight", type=float, default=0.5)
    parser.add_argument("--per-case-cap", type=float, default=DEFAULT_PER_CASE_CAP)
    arguments = parser.parse_args()
    local_target, platform_target = load_goal()
    grouped: dict[str, list[CaseMeasurement]] = defaultdict(list)
    for measurement in read_measurements(arguments.measurements):
        grouped[measurement.operator].append(measurement)
    total = 0.0
    print("operator\tcases\tscore")
    for operator in sorted(grouped):
        score = operator_score(
            grouped[operator],
            arguments.compile_weight,
            arguments.precision_weight,
            arguments.performance_weight,
            arguments.per_case_cap,
        )
        total += score
        print(f"{operator}\t{len(grouped[operator])}\t{score:.6f}")
    print(f"local_hap_score={total:.6f}")
    target_reached = "true" if total > local_target else "false"
    print(f"local_target={local_target:.0f} target_reached={target_reached}")
    print(f"platform_target={platform_target:.0f}")


if __name__ == "__main__":
    main()

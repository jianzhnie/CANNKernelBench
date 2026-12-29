"""Score standalone Exp reports with the CANNBench Eq.3/Eq.4 semantics.

The campaign remains a local experiment with synthetic anchors. This command
uses the same formula as CANNBot, but its result is not a platform score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .cannbench_scoring import (
    OPERATOR_SCORE_CAP,
    PER_CASE_SCORE_CAP,
    CaseMeasurement,
    score_operator,
)


def official_score(
    elapsed_microseconds: dict[str, float | None],
    anchors: dict[str, tuple[float | None, float | None]],
    *,
    precision_pass: dict[str, bool] | None = None,
    compile_pass: dict[str, bool] | None = None,
    runtime_pass: dict[str, bool] | None = None,
    weights: str = "2",
    metric: str = "eq3",
    per_case_cap: float = PER_CASE_SCORE_CAP,
    operator_cap: float = OPERATOR_SCORE_CAP,
) -> float | None:
    """Return a CANNBench Eq.4 score for one standalone operator report."""

    if not elapsed_microseconds:
        raise ValueError("the report contains no measured cases")
    precision_pass = precision_pass or {}
    compile_pass = compile_pass or {}
    runtime_pass = runtime_pass or {}
    measurements = []
    for case_id, elapsed in elapsed_microseconds.items():
        if case_id not in anchors:
            raise ValueError(f"missing anchors for {case_id}")
        baseline, hardware = anchors[case_id]
        measurements.append(
            CaseMeasurement(
                operator="exp",
                candidate_microseconds=elapsed,
                baseline_microseconds=baseline,
                hardware_microseconds=hardware,
                precision_pass=precision_pass.get(case_id, True),
                compile_pass=compile_pass.get(case_id, True),
                runtime_pass=runtime_pass.get(case_id, True),
            )
        )
    return score_operator(
        measurements,
        weights=weights,
        metric=metric,
        per_case_cap=per_case_cap,
        operator_cap=operator_cap,
    ).total_score


def _read_bool(row: dict[str, Any], key: str, default: bool = True) -> bool:
    value = row.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "pass", "yes"}:
            return True
        if normalized in {"0", "false", "fail", "no"}:
            return False
    raise ValueError(f"invalid boolean field {key!r}: {value!r}")


def _read_timing(row: dict[str, Any]) -> float | None:
    value = row.get("elapsed_us")
    if value is None or value == "":
        return None
    return float(value)


def main() -> None:
    """Print one Eq.4 score per report matching the selected campaign."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--weights", choices=("1", "2"))
    parser.add_argument("--perf-metric", choices=("eq3", "eq3_log"))
    arguments = parser.parse_args()

    campaign = json.loads(arguments.campaign.read_text(encoding="utf-8"))
    anchors = {
        case["case_id"]: (case.get("baseline_us"), case.get("target_us"))
        for case in campaign["cases"]
    }
    weights = arguments.weights or str(campaign.get("score_weight_profile", "2"))
    metric = arguments.perf_metric or str(campaign.get("perf_metric", "eq3"))
    for report_path in arguments.reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rows = report.get("cases", [])
        elapsed = {row["case_id"]: _read_timing(row) for row in rows}
        precision = {row["case_id"]: _read_bool(row, "passed") for row in rows}
        compile_pass = {
            row["case_id"]: _read_bool(row, "compile_pass") for row in rows
        }
        runtime_pass = {
            row["case_id"]: _read_bool(row, "runtime_pass") for row in rows
        }
        score = official_score(
            elapsed,
            anchors,
            precision_pass=precision,
            compile_pass=compile_pass,
            runtime_pass=runtime_pass,
            weights=weights,
            metric=metric,
        )
        passed = sum(precision.values())
        total = len(rows)
        formatted = "UNDETERMINED" if score is None else f"{score:.6f}"
        print(
            f"{report_path.name}\tscore={formatted}\tprecision={passed}/{total}"
            f"\tweights={weights}\tperf_metric={metric}"
        )


if __name__ == "__main__":
    main()

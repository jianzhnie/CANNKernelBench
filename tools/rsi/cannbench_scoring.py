"""CANNBench Eq.3 and Eq.4 scoring primitives.

The implementation mirrors ``CANNBot/project/cann-bench``'s
``base.perf_metric``, ``base.score_weights`` and ``benches.cann_scoring``.
Keeping the formula here prevents the local RSI tools from drifting apart.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field

PERF_METRIC_ENV = "CANN_BENCH_PERF_METRIC"
SCORE_WEIGHTS_ENV = "CANN_BENCH_SCORE_WEIGHTS"
VALID_PERF_METRICS = ("eq3", "eq3_log")
PER_CASE_SCORE_CAP = 3.0
OPERATOR_SCORE_CAP = 120.0


@dataclass(frozen=True)
class ScoreWeights:
    """One CANNBench Eq.4 weight profile."""

    wc: float
    wf: float
    wp: float
    wb: float


WEIGHT_PROFILES = {
    "1": ScoreWeights(wc=0.20, wf=0.30, wp=0.50, wb=0.0),
    "2": ScoreWeights(wc=0.05, wf=0.20, wp=0.70, wb=0.05),
}


@dataclass(frozen=True)
class CaseMeasurement:
    """One case in a platform-aligned measurement table."""

    operator: str
    candidate_microseconds: float | None
    baseline_microseconds: float | None
    hardware_microseconds: float | None
    precision_pass: bool
    compile_pass: bool
    runtime_pass: bool
    npu_kernel_detected: bool = True
    perf_collection_failed: bool = False
    reference_valid: bool = True


@dataclass(frozen=True)
class OperatorScore:
    """Eq.4 breakdown for one operator."""

    compilation_score: float | None
    function_score: float | None
    bonus_score: float | None
    performance_score: float | None
    total_score: float | None
    total_score_uncapped: float | None
    per_case_scores: tuple[float | None, ...] = field(default_factory=tuple)
    passed_cases: int = 0
    compile_runtime_fail_cases: int = 0
    score_error: str | None = None


def resolve_perf_metric(metric: str | None = None, *, default: str = "eq3") -> str:
    """Resolve the metric using explicit value, environment, then local default."""

    selected = metric
    if selected is None:
        selected = os.environ.get(PERF_METRIC_ENV, default)
    selected = str(selected).strip().lower()
    if selected not in VALID_PERF_METRICS:
        raise ValueError(
            f"unknown perf metric {selected!r}; expected one of {VALID_PERF_METRICS}"
        )
    return selected


def resolve_score_weights(
    profile: str | None = None, *, default: str | None = None
) -> ScoreWeights:
    """Resolve a CANNBench weight profile.

    Explicit profile and ``CANN_BENCH_SCORE_WEIGHTS`` take precedence over the
    local project default. The default is supplied by ``execution_goal.yaml``
    because this standalone checkout does not contain CANNBench's metadata/VERSION.
    """

    selected = profile
    if selected is None:
        selected = os.environ.get(SCORE_WEIGHTS_ENV, default)
    if selected is None:
        raise ValueError(
            f"score weight profile is required: pass weights, set {SCORE_WEIGHTS_ENV}, "
            "or configure score_weight_profile"
        )
    selected = str(selected).strip()
    try:
        return WEIGHT_PROFILES[selected]
    except KeyError as error:
        raise ValueError(
            f"unknown score weight profile {selected!r}; "
            f"expected one of {tuple(WEIGHT_PROFILES)}"
        ) from error


def _valid_positive(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value > 0


def compute_perf_score(
    candidate_microseconds: float | None,
    baseline_microseconds: float | None,
    hardware_microseconds: float | None,
    *,
    metric: str | None = None,
    per_case_cap: float = PER_CASE_SCORE_CAP,
) -> float | None:
    """Compute one hardware-anchored performance score.

    This follows CANNBot's fallback for a missing baseline and its monotonic
    HAP reward when the candidate beats the hardware anchor.
    """

    if not _valid_positive(candidate_microseconds) or not _valid_positive(hardware_microseconds):
        return None
    assert candidate_microseconds is not None
    assert hardware_microseconds is not None

    if not _valid_positive(baseline_microseconds):
        baseline_microseconds = max(hardware_microseconds * 10.0, 10.0)
    assert baseline_microseconds is not None

    if candidate_microseconds < hardware_microseconds:
        return min(hardware_microseconds / candidate_microseconds, per_case_cap)

    selected_metric = resolve_perf_metric(metric)
    if selected_metric == "eq3_log":
        if baseline_microseconds <= hardware_microseconds:
            return None
        numerator = math.log10(baseline_microseconds / hardware_microseconds)
        denominator = math.log10(candidate_microseconds / hardware_microseconds) + numerator
    else:
        numerator = baseline_microseconds - hardware_microseconds
        denominator = (candidate_microseconds - hardware_microseconds) + numerator
    if denominator <= 0:
        return None
    return numerator / denominator


def score_operator(
    measurements: Sequence[CaseMeasurement],
    *,
    weights: str | None = None,
    default_weights: str | None = None,
    weight_values: ScoreWeights | None = None,
    metric: str | None = None,
    per_case_cap: float = PER_CASE_SCORE_CAP,
    operator_cap: float = OPERATOR_SCORE_CAP,
) -> OperatorScore:
    """Apply CANNBench Eq.4 to a sequence of measured cases."""

    cases = tuple(measurements)
    if not cases:
        return OperatorScore(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    profile = weight_values or resolve_score_weights(weights, default=default_weights)
    total_cases = len(cases)

    if any(not case.reference_valid for case in cases):
        return OperatorScore(
            None,
            None,
            None,
            None,
            None,
            None,
            tuple(None for _ in cases),
            score_error="reference_invalid",
        )

    # CANNBench treats a compile failure as an operator-wide failure. Runtime
    # failures after a successful compile are charged per case.
    if any(not case.compile_pass for case in cases):
        return OperatorScore(
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            tuple(None for _ in cases),
            compile_runtime_fail_cases=total_cases,
            score_error="compile_failed",
        )

    compile_runtime_fail_cases = sum(not case.runtime_pass for case in cases)
    passed_cases = sum(case.runtime_pass and case.precision_pass for case in cases)
    per_case_scores: list[float | None] = []
    performance_sum = 0.0
    missing_performance = False

    for case in cases:
        if not case.runtime_pass or not case.precision_pass:
            per_case_scores.append(None)
            continue
        if not case.npu_kernel_detected and not case.perf_collection_failed:
            return OperatorScore(
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                tuple(per_case_scores + [None] * (total_cases - len(per_case_scores))),
                passed_cases=passed_cases,
                compile_runtime_fail_cases=compile_runtime_fail_cases,
                score_error="no_npu_kernel_detected",
            )
        score = compute_perf_score(
            case.candidate_microseconds,
            case.baseline_microseconds,
            case.hardware_microseconds,
            metric=metric,
            per_case_cap=per_case_cap,
        )
        per_case_scores.append(score)
        if score is None:
            missing_performance = True
        else:
            performance_sum += score

    compilation_score = (
        (total_cases - compile_runtime_fail_cases) * profile.wc / total_cases * 100.0
    )
    function_score = passed_cases * profile.wf / total_cases * 100.0
    bonus_score = profile.wb * float(passed_cases == total_cases) * 100.0
    performance_score = performance_sum * profile.wp / total_cases * 100.0
    total_score_uncapped = (
        compilation_score + function_score + bonus_score + performance_score
    )
    total_score = min(total_score_uncapped, operator_cap)
    return OperatorScore(
        compilation_score,
        function_score,
        bonus_score,
        performance_score,
        total_score,
        total_score_uncapped,
        tuple(per_case_scores),
        passed_cases=passed_cases,
        compile_runtime_fail_cases=compile_runtime_fail_cases,
        score_error="missing_performance" if missing_performance else None,
    )

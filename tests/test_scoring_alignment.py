"""Regression tests for the local CANNBench scoring mirror."""

from __future__ import annotations

import pytest

from tools.rsi.cannbench_scoring import CaseMeasurement, score_operator
from tools.rsi.score_cannbench_local import hap_score
from tools.rsi.score_exp_reports import official_score


def _case(
    *,
    candidate: float | None = 50.0,
    precision: bool = True,
    runtime: bool = True,
    compile_pass: bool = True,
    reference_valid: bool = True,
) -> CaseMeasurement:
    return CaseMeasurement(
        operator="exp",
        candidate_microseconds=candidate,
        baseline_microseconds=100.0,
        hardware_microseconds=50.0,
        precision_pass=precision,
        compile_pass=compile_pass,
        runtime_pass=runtime,
        reference_valid=reference_valid,
    )


def test_eq3_and_hap_reward_match_cannbench() -> None:
    assert hap_score(45.0, 90.0, 30.0) == pytest.approx(0.8)
    assert hap_score(5.0, 90.0, 30.0) == pytest.approx(3.0)


def test_tasks_2_profile_includes_all_pass_bonus() -> None:
    result = score_operator([_case()], weights="2")
    assert result.total_score == pytest.approx(100.0)
    assert result.bonus_score == pytest.approx(5.0)


def test_precision_failure_drops_function_performance_and_bonus() -> None:
    result = score_operator([_case(precision=False)], weights="2")
    assert result.function_score == pytest.approx(0.0)
    assert result.performance_score == pytest.approx(0.0)
    assert result.bonus_score == pytest.approx(0.0)
    assert result.total_score == pytest.approx(5.0)


def test_runtime_failure_is_charged_per_case() -> None:
    result = score_operator([_case(), _case(runtime=False)], weights="2")
    assert result.compilation_score == pytest.approx(2.5)
    assert result.total_score == pytest.approx(47.5)


def test_compile_failure_zeroes_operator() -> None:
    result = score_operator([_case(compile_pass=False)], weights="2")
    assert result.total_score == pytest.approx(0.0)


def test_reference_invalid_is_undetermined() -> None:
    result = score_operator([_case(reference_valid=False)], weights="2")
    assert result.total_score is None


def test_exp_report_uses_eq4_weights() -> None:
    score = official_score(
        {"case-1": 50.0},
        {"case-1": (100.0, 50.0)},
        weights="2",
    )
    assert score == pytest.approx(100.0)

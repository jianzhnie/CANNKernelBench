"""Score Exp RSI reports with the CANNBench official score formula."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def official_score(
    elapsed_microseconds: dict[str, float],
    anchors: dict[str, tuple[float, float]],
) -> float:
    """Return the official score for one report and its pinned anchors."""
    scores = []
    for case_id, elapsed in elapsed_microseconds.items():
        baseline, hardware = anchors[case_id]
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"invalid elapsed time for {case_id}: {elapsed}")
        denominator = elapsed + baseline - 2.0 * hardware
        if denominator <= 0:
            raise ValueError(f"invalid score denominator for {case_id}")
        scores.append((baseline - hardware) / denominator)
    if not scores:
        raise ValueError("the report contains no measured cases")
    return 50.0 + 50.0 * math.fsum(scores) / len(scores)


def main() -> None:
    """Print scores for all reports matching the selected campaign."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("reports", nargs="+", type=Path)
    arguments = parser.parse_args()
    campaign = json.loads(arguments.campaign.read_text(encoding="utf-8"))
    anchors = {
        case["case_id"]: (0.7 * case["baseline_us"], case["target_us"])
        for case in campaign["cases"]
    }
    for report_path in arguments.reports:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        elapsed_microseconds = {
            case["case_id"]: case["elapsed_us"] for case in report["cases"]
        }
        score = official_score(elapsed_microseconds, anchors)
        passed = sum(bool(case["passed"]) for case in report["cases"])
        total = len(report["cases"])
        print(f"{report_path.name}\tscore={score:.6f}\tprecision={passed}/{total}")


if __name__ == "__main__":
    main()

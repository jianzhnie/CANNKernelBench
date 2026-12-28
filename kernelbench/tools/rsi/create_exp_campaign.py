"""Create the pinned standalone Exp campaign used by kernel-target-driven-rsi."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "official-tasks" / "level1" / "exp" / "cases.yaml"
ADAPTER = Path(__file__).resolve().parent / "exp_adapter.py"
OUTPUT = ROOT / ".artifacts" / "rsi" / "exp_campaign.json"


def main() -> None:
    records = yaml.safe_load(CASES.read_text(encoding="utf-8"))["cases"]
    cases = []
    for record in records:
        shape = record["input_shape"][0]
        dtype = record["dtype"][0]
        elements = 1
        for value in shape:
            elements *= value
        # Anchors are measured in the adapter's synchronized NPU scope.  The
        # conservative size model only seeds CRC's score anchors.  Each full
        # candidate is still judged by the adapter's measured elapsed_us.
        baseline_us = max(100.0, elements * 0.00006)
        value_range = []
        for endpoint in record["value_range"]:
            if isinstance(endpoint, float) and endpoint != endpoint:
                value_range.append("nan")
            elif isinstance(endpoint, float) and endpoint == float("inf"):
                value_range.append("inf")
            elif isinstance(endpoint, float) and endpoint == float("-inf"):
                value_range.append("-inf")
            else:
                value_range.append(endpoint)
        cases.append(
            {
                "case_id": f"exp-{record['case_id']}",
                "input_shape": record["input_shape"],
                "dtype": record["dtype"],
                "attrs": record["attrs"],
                "value_range": value_range,
                "baseline_us": baseline_us,
                "target_us": max(10.0, baseline_us * 0.20),
            }
        )
    campaign = {
        "evaluation_backend": "standalone",
        "campaign_id": "kernelbench-exp-rsi",
        "operator": "Exp",
        "description": "Optimize the standalone CANNBench Exp entry point while preserving all official cases and numerical semantics.",
        "soc": "Ascend910B4",
        "cann_version": "9.1.0",
        "device": "0",
        "dsl": "triton",
        "adapter": ADAPTER.name,
        "adapter_sha256": hashlib.sha256(ADAPTER.read_bytes()).hexdigest(),
        "cases": cases,
        "target_score": 85,
        "max_candidates": 4,
        "max_cycles": 6,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(campaign, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()

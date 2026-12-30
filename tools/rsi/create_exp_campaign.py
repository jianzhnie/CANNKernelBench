"""Create the pinned standalone Exp campaign used by kernel-target-driven-rsi."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from tools.workflow_config import load_hardware_config, load_workflow_config  # noqa: E402

CASES = ROOT / "tasks" / "level1" / "exp" / "cases.yaml"
ADAPTER = Path(__file__).resolve().parent / "exp_adapter.py"
OUTPUT = ROOT / ".artifacts" / "rsi" / "exp_campaign.json"
HARDWARE_CONFIG = ROOT / "config" / "hardware_910c.yaml"
WORKFLOW_CONFIG = ROOT / "config" / "agent_workflow.yaml"


def main() -> None:
    hardware = load_hardware_config(HARDWARE_CONFIG)
    workflow = load_workflow_config(WORKFLOW_CONFIG)
    execution = workflow["execution"]
    trial_loop = execution["trial_loop"]
    npu_policy = execution["npu"]
    records = yaml.safe_load(CASES.read_text(encoding="utf-8"))["cases"]
    cases = []
    for record in records:
        shape = record["input_shape"][0]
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
        "campaign_id": "cannbench-exp-rsi",
        "operator": "exp",
        "description": (
            "Optimize the standalone CANNBench Exp entry point while preserving "
            "all official cases and numerical semantics."
        ),
        "soc": hardware["soc"],
        "target_hardware": hardware["target_hardware"],
        "architecture": hardware["architecture"],
        "cann_version": hardware["cann_version"],
        "hardware_config": str(HARDWARE_CONFIG.relative_to(ROOT)),
        "device": "auto",
        "device_pool": npu_policy["devices"],
        "device_lock": npu_policy["device_lock"],
        "dsl": "triton",
        "adapter": ADAPTER.name,
        "adapter_sha256": hashlib.sha256(ADAPTER.read_bytes()).hexdigest(),
        "score_weight_profile": "2",
        "perf_metric": "eq3",
        "cases": cases,
        "target_score": 85,
        "max_candidates": 4,
        "max_cycles": 6,
        "max_trials": trial_loop["max_trials"],
        "profile_after_trial": trial_loop["profile_after_trial"],
        "final_rebenchmark": trial_loop["final_rebenchmark"],
        "early_stop": trial_loop["early_stop"],
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(campaign, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()

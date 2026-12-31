"""Regression tests for the two-plane RSI architecture."""

from pathlib import Path

from tools.workflow_config import load_workflow_config


ROOT = Path(__file__).parents[1]


def test_architecture_document_describes_control_and_data_planes() -> None:
    document = (ROOT / "docs/planning/rsi_architecture.md").read_text(encoding="utf-8")
    assert "Campaign control plane" in document
    assert "Candidate data plane" in document
    assert "Independent judge" in document
    assert "digest-and-gate replay" in document


def test_gate_order_keeps_correctness_before_performance_evidence() -> None:
    architecture = load_workflow_config()["execution"]["rsi_architecture"]
    order = architecture["gate_order"]
    assert order.index("static_precheck") < order.index("npu_precision")
    assert order.index("independent_judge") < order.index("benchmark")
    assert order.index("benchmark") < order.index("profiling")
    assert order.index("profiling") < order.index("promotion")

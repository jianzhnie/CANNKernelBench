"""Tests for stable npu-smi parsing helpers."""

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / ".agents/skills/environment-ascend-910c/scripts"))

from check_910c_env import observed_chip_names  # noqa: E402
from query_device import parse_key_values, parse_model_output  # noqa: E402


def test_parse_model_output_uses_stable_rows() -> None:
    rows = parse_model_output(
        """
        NPU ID Chip Name
        0 Ascend910C
        1 Ascend910C
        """
    )
    assert [item["id"] for item in rows] == ["0", "1"]
    assert rows[0]["chip_name"] == "Ascend910C"


def test_parse_key_values_keeps_health_fields() -> None:
    values = parse_key_values("Health Status: OK\nTemperature: 42 C\n")
    assert values == {"Health Status": "OK", "Temperature": "42 C"}


def test_environment_check_uses_model_query_rows() -> None:
    assert observed_chip_names("NPU ID Chip Name\n0 Ascend910C\n") == ["Ascend910C"]

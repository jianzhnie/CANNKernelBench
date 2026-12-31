"""Tests for stable npu-smi parsing helpers."""

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / ".agents/skills/environment-ascend-910c/scripts"))

from check_910c_env import observed_chip_names, version_matches  # noqa: E402
from query_device import parse_key_values, parse_model_output  # noqa: E402
from tools.workflow_config import load_hardware_config  # noqa: E402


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


def test_environment_check_accepts_local_build_version_suffix() -> None:
    assert version_matches("2.14.0+cpu", "2.14")
    assert version_matches("3.13.13", "3.13")
    assert version_matches("0.1.4+ubuntu.24.3.cann910", "0.1.4")
    assert version_matches("3.6.0.post4", "3.6")
    assert version_matches("3.8.0", "auto")
    assert version_matches(None, "optional")
    assert not version_matches("2.13.1", "2.14")


def test_repository_environment_entrypoint_matches_hardware_config() -> None:
    hardware = load_hardware_config()
    script = ROOT / hardware["environment"]["setup_script"]
    text = script.read_text(encoding="utf-8")

    assert script == ROOT / "set_env.sh"
    assert "CANNKB_HARDWARE_CONFIG" in text
    assert "read_hardware_value install_root" in text
    assert "read_hardware_value conda_root" in text
    assert "read_hardware_value conda_env" in text
    assert "expected_cann" in text
    assert "cannkernelbench_install_tilelang_ascend" in text
    assert "build_wheel_ascend.sh" in text

"""Regression tests for measured lever pricing."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.rsi.price_levers import price_study

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "tools" / "rsi" / "price_levers.py"


def study() -> dict:
    return {
        "schema_version": 1,
        "campaign_id": "exp-910c-001",
        "operator": "exp",
        "baseline_us": 100.0,
        "all_on_us": 70.0,
        "levers": [
            {
                "id": "tile",
                "expected_mechanism": "reduce tail work",
                "add_one_us": 90.0,
                "remove_one_us": 78.0,
                "variants": [{"id": "tile-64", "timing_us": 75.0}],
            },
            {
                "id": "vector",
                "expected_mechanism": "increase vector occupancy",
                "add_one_us": 95.0,
                "remove_one_us": 73.0,
            },
        ],
    }


def test_price_study_ranks_measured_marginal_evidence() -> None:
    result = price_study(study())

    assert result["status"] == "priced"
    assert result["all_on_speedup"] == 100.0 / 70.0
    assert [item["id"] for item in result["levers"]] == ["tile", "vector"]
    tile = result["levers"][0]
    assert tile["add_one_delta_us"] == 10.0
    assert tile["remove_penalty_us"] == 8.0
    assert tile["best_variant"]["id"] == "tile-64"
    assert result["measurement_policy"]["one_device_lock"] is True


def test_price_study_rejects_duplicate_or_invalid_timings() -> None:
    invalid = study()
    invalid["levers"][1]["id"] = "tile"
    try:
        price_study(invalid)
    except ValueError as error:
        assert "duplicate lever id" in str(error)
    else:
        raise AssertionError("duplicate lever id should fail")

    invalid = study()
    invalid["baseline_us"] = 0
    try:
        price_study(invalid)
    except ValueError as error:
        assert "baseline_us" in str(error)
    else:
        raise AssertionError("non-positive baseline should fail")


def test_price_levers_cli_writes_json(tmp_path: Path) -> None:
    source = tmp_path / "levers.yaml"
    output = tmp_path / "priced.json"
    source.write_text(
        """
schema_version: 1
campaign_id: exp-910c-001
operator: exp
baseline_us: 100
all_on_us: 80
levers:
  - id: tile
    add_one_us: 90
    remove_one_us: 85
""",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(source), "--output", str(output)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["status"] == "priced"
    assert payload["levers"][0]["id"] == "tile"

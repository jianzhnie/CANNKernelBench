"""Price isolated optimization levers from measured NPU timings.

The input is a small YAML or JSON study file. It records a reference timing,
an all-on timing, and one add-one and remove-one timing for every lever. The
tool only computes evidence from supplied measurements. It never runs a
benchmark and never changes candidate source.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import yaml


def _positive_timing(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a positive number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{field} must be a positive finite number")
    return number


def _load_mapping(path: Path) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"cannot read lever study: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError("lever study must be a mapping")
    return payload


def price_study(study: dict[str, Any]) -> dict[str, Any]:
    """Validate and price a measured lever study."""

    if study.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    campaign_id = study.get("campaign_id")
    operator = study.get("operator")
    if not isinstance(campaign_id, str) or not campaign_id.strip():
        raise ValueError("campaign_id must be a non-empty string")
    if not isinstance(operator, str) or not operator.strip():
        raise ValueError("operator must be a non-empty string")
    baseline_us = _positive_timing(study.get("baseline_us"), "baseline_us")
    all_on_us = _positive_timing(study.get("all_on_us"), "all_on_us")
    raw_levers = study.get("levers")
    if not isinstance(raw_levers, list) or not raw_levers:
        raise ValueError("levers must be a non-empty list")

    priced: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_levers):
        if not isinstance(raw, dict):
            raise ValueError(f"levers[{index}] must be a mapping")
        lever_id = raw.get("id")
        if not isinstance(lever_id, str) or not lever_id.strip():
            raise ValueError(f"levers[{index}].id must be a non-empty string")
        if lever_id in seen:
            raise ValueError(f"duplicate lever id: {lever_id}")
        seen.add(lever_id)
        add_one_us = _positive_timing(raw.get("add_one_us"), f"{lever_id}.add_one_us")
        remove_one_us = _positive_timing(
            raw.get("remove_one_us"), f"{lever_id}.remove_one_us"
        )
        variants = raw.get("variants", [])
        if not isinstance(variants, list):
            raise ValueError(f"{lever_id}.variants must be a list")
        priced_variants: list[dict[str, Any]] = []
        variant_ids: set[str] = set()
        for variant_index, variant in enumerate(variants):
            if not isinstance(variant, dict):
                raise ValueError(f"{lever_id}.variants[{variant_index}] must be a mapping")
            variant_id = variant.get("id")
            if not isinstance(variant_id, str) or not variant_id.strip():
                raise ValueError(
                    f"{lever_id}.variants[{variant_index}].id must be a non-empty string"
                )
            if variant_id in variant_ids:
                raise ValueError(f"duplicate variant id for {lever_id}: {variant_id}")
            variant_ids.add(variant_id)
            timing_us = _positive_timing(
                variant.get("timing_us"), f"{lever_id}.{variant_id}.timing_us"
            )
            priced_variants.append(
                {
                    "id": variant_id,
                    "timing_us": timing_us,
                    "speedup_vs_baseline": baseline_us / timing_us,
                }
            )
        best_variant = min(priced_variants, key=lambda item: item["timing_us"], default=None)
        add_one_delta_us = baseline_us - add_one_us
        remove_penalty_us = remove_one_us - all_on_us
        priced.append(
            {
                "id": lever_id,
                "expected_mechanism": raw.get("expected_mechanism"),
                "in_stack": raw.get("in_stack", True),
                "add_one_us": add_one_us,
                "remove_one_us": remove_one_us,
                "add_one_delta_us": add_one_delta_us,
                "add_one_speedup": baseline_us / add_one_us,
                "remove_penalty_us": remove_penalty_us,
                "remove_penalty_ratio": remove_one_us / all_on_us,
                "variants": priced_variants,
                "best_variant": best_variant,
                "rank_score_us": add_one_delta_us + remove_penalty_us,
            }
        )
    priced.sort(key=lambda item: item["rank_score_us"], reverse=True)
    return {
        "schema_version": 1,
        "status": "priced",
        "campaign_id": campaign_id,
        "operator": operator,
        "baseline_us": baseline_us,
        "all_on_us": all_on_us,
        "all_on_speedup": baseline_us / all_on_us,
        "levers": priced,
        "measurement_policy": {
            "requires_precision_pass": True,
            "one_device_lock": True,
            "one_lever_per_trial": True,
            "source_is_measurement": True,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        result = price_study(_load_mapping(args.input))
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(json.dumps({"status": "error", "error": str(error)}, ensure_ascii=False))
        return 2
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

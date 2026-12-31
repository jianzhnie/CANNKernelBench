#!/usr/bin/env python3
"""Query stable npu-smi fields without treating the device table as identity proof."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from typing import Any


def parse_model_output(text: str) -> list[dict[str, str]]:
    """Parse the stable ``npu-smi info -m`` rows used by the environment gate."""

    devices: list[dict[str, str]] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("+") or stripped.lower().startswith("npu id"):
            continue
        match = re.match(r"^(\d+)\s+(.+?)\s*$", stripped)
        if match:
            devices.append(
                {"id": match.group(1), "chip_name": match.group(2), "source": "npu-smi info -m"}
            )
    return devices


def parse_key_values(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        match = re.match(r"^\s*([^:]+?)\s*:\s*(.*?)\s*$", line)
        if match:
            values[match.group(1).strip()] = match.group(2).strip()
    return values


def _run(command: list[str]) -> tuple[int, str, str]:
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    return completed.returncode, completed.stdout, completed.stderr


def query() -> dict[str, Any]:
    executable = shutil.which("npu-smi")
    report: dict[str, Any] = {
        "status": "unavailable",
        "identity_confidence": "diagnostic_only",
        "commands": [],
        "devices": [],
        "environment": {
            key: os.environ.get(key)
            for key in ("ASCEND_HOME_PATH", "ASCEND_OPP_PATH", "LD_LIBRARY_PATH")
        },
        "warnings": ["Chip Name from npu-smi is not proof of exact SoC identity"],
    }
    if not executable:
        report["warnings"].append("npu-smi was not found")
        return report
    code, stdout, stderr = _run([executable, "info", "-m"])
    report["commands"].append(
        {"command": "npu-smi info -m", "returncode": code, "stderr": stderr.strip()}
    )
    report["devices"] = parse_model_output(stdout)
    report["status"] = "pass" if code == 0 and report["devices"] else "unknown"
    for device in report["devices"]:
        device_id = device["id"]
        health_code, health_out, health_err = _run(
            [executable, "info", "-t", "health", "-i", device_id]
        )
        report["commands"].append({
            "command": f"npu-smi info -t health -i {device_id}",
            "returncode": health_code,
            "stderr": health_err.strip(),
        })
        device["health"] = parse_key_values(health_out)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args()
    report = query()
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else report["status"])
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

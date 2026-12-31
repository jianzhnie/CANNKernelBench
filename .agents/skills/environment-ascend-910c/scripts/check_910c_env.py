"""Validate the declared Ascend 910C environment and report missing runtime pieces."""

from __future__ import annotations

import argparse
import importlib.util
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
SCRIPT_ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))


def command_status(command: str) -> dict[str, Any]:
    """Return availability for a command without executing it."""

    path = shutil.which(command)
    return {"command": command, "available": path is not None, "path": path}


def installed_version(distributions: tuple[str, ...]) -> str | None:
    """Return the first installed distribution version without importing it."""

    for distribution in distributions:
        try:
            return importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def version_matches(actual: str | None, expected: str) -> bool:
    """Accept a public-version prefix or an explicitly unmanaged version."""

    if not expected:
        return False
    if expected.strip().lower() in {"auto", "optional", "any", "*"}:
        return True
    if not actual:
        return False
    public_actual = actual.split("+", 1)[0]
    return public_actual == expected or public_actual.startswith(f"{expected}.")


def observed_chip_names(output: str | None) -> list[str]:
    """Extract product names from ``npu-smi info -m`` rows."""

    if not output:
        return []
    from query_device import parse_model_output

    return sorted({item["chip_name"] for item in parse_model_output(output)})


def collect_status(config_path: str, probe_device: bool = False) -> dict[str, Any]:
    from tools.workflow_config import load_hardware_config

    config = load_hardware_config(config_path)
    runtime = config["runtime"]
    environment = config["environment"]
    commands = [runtime["compiler"], *runtime.get("required_commands", [])]
    optional_commands = runtime.get("optional_commands", [])
    command_checks = [command_status(command) for command in dict.fromkeys(commands)]
    optional_checks = [command_status(command) for command in dict.fromkeys(optional_commands)]
    ascend_home = runtime.get("ascend_home_env", "ASCEND_HOME_PATH")
    modules = {
        name: importlib.util.find_spec(name) is not None
        for name in ("torch", "torch_npu", "tilelang", "triton", "yaml")
    }
    versions = {
        "python": {
            "expected": str(config.get("python_version", "")),
            "actual": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        },
        "torch": {
            "expected": str(config.get("torch_version", "")),
            "actual": installed_version(("torch",)),
        },
        "torch_npu": {
            "expected": str(config.get("torch_npu_version", "")),
            "actual": installed_version(("torch-npu", "torch_npu")),
        },
        "tilelang": {
            "expected": str(config.get("tilelang_version", "")),
            "actual": installed_version(("tilelang",)),
        },
        "triton": {
            "expected": str(config.get("triton_version", "")),
            "actual": installed_version(("triton",)),
        },
        "triton_ascend": {
            "expected": str(config.get("triton_ascend_version", "")),
            "actual": installed_version(("triton-ascend",)),
        },
    }
    for item in versions.values():
        item["match"] = version_matches(item["actual"], item["expected"])
    npu_smi = shutil.which("npu-smi")
    device_probe: dict[str, Any] = {"available": False, "output": None}
    if npu_smi and probe_device:
        try:
            result = subprocess.run(
                [npu_smi, "info", "-m"],
                check=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            device_probe = {
                "available": result.returncode == 0,
                "returncode": result.returncode,
                "output": result.stdout[-4000:] or result.stderr[-4000:],
                "query": "npu-smi info -m",
            }
        except (OSError, subprocess.SubprocessError) as error:
            device_probe["error"] = str(error)
    observed = observed_chip_names(device_probe.get("output"))
    expected = config.get("device", {}).get("expected_chip_names", [config["soc"]])
    device_probe["observed_chip_names"] = observed
    device_probe["expected_chip_names"] = expected
    device_probe["model_match"] = bool(observed) and any(name in expected for name in observed)
    missing_commands = [item["command"] for item in command_checks if not item["available"]]
    return {
        "config": {
            "soc": config["soc"],
            "target_hardware": config["target_hardware"],
            "cann_version": config["cann_version"],
        },
        "environment_setup": {
            "script": environment["setup_script"],
            "script_exists": (
                Path(__file__).resolve().parents[4] / environment["setup_script"]
            ).is_file(),
            "install_root": environment["install_root"],
            "conda_root": environment["conda_root"],
            "conda_env": environment["conda_env"],
        },
        "ascend_home": {
            "variable": ascend_home,
            "set": bool(os.environ.get(ascend_home)),
            "path": os.environ.get(ascend_home),
        },
        "environment": {
            key: os.environ.get(key)
            for key in ("ASCEND_HOME_PATH", "ASCEND_OPP_PATH", "LD_LIBRARY_PATH")
        },
        "commands": command_checks,
        "optional_commands": optional_checks,
        "modules": modules,
        "versions": versions,
        "device_probe": device_probe,
        "configuration_valid": True,
        "missing_commands": missing_commands,
        "missing_optional_commands": [
            item["command"] for item in optional_checks if not item["available"]
        ],
        "version_mismatches": [
            name for name, item in versions.items() if not item["match"]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/hardware_910c.yaml")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--probe-device", action="store_true")
    parser.add_argument(
        "--strict", action="store_true", help="fail when runtime prerequisites are absent"
    )
    args = parser.parse_args(argv)
    try:
        status = collect_status(args.config, probe_device=args.probe_device or args.strict)
    except (OSError, ValueError, ModuleNotFoundError) as error:
        print(f"environment configuration failed: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(status, ensure_ascii=False, indent=2))
    else:
        config = status["config"]
        print(f"hardware: {config['soc']} ({config['target_hardware']})")
        print(f"CANN: {config['cann_version']}")
        print(f"ASCEND_HOME_PATH set: {'yes' if status['ascend_home']['set'] else 'no'}")
        for item in status["commands"]:
            print(f"{item['command']}: {'available' if item['available'] else 'missing'}")
        print(
            f"npu-smi probe: {'pass' if status['device_probe'].get('available') else 'unavailable'}"
        )
    if args.strict:
        if status["missing_commands"] or not status["ascend_home"]["set"]:
            return 1
        if not status["device_probe"].get("available"):
            return 1
        if not status["device_probe"].get("model_match"):
            return 1
        if not status["modules"].get("torch_npu"):
            return 1
        if not status["modules"].get("tilelang"):
            return 1
        if not status["modules"].get("triton"):
            return 1
        if status["version_mismatches"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run or preview the CPU contract gate using the repository validator."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.workflow_config import operator_level


def build_command(levels: list[str], max_elements: int) -> list[str]:
    return [
        sys.executable,
        "-m",
        "tools.benchmarks.validate_all_cpu",
        "--levels",
        *levels,
        "--max-elements",
        str(max_elements),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", action="append", help="restrict to levels containing these operators")
    parser.add_argument("--levels", nargs="+", default=None)
    parser.add_argument("--max-elements", type=int, default=5_000_000)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.operator and args.levels:
        parser.error("use --operator or --levels, not both")
    if args.operator:
        levels = sorted({operator_level(name) for name in args.operator})
    else:
        levels = args.levels or [f"level{index}" for index in range(1, 6)]
    command = build_command(levels, args.max_elements)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gate": "cpu_contract",
        "levels": levels,
        "command": command,
        "status": "planned" if args.dry_run else "running",
    }
    if not args.dry_run:
        completed = subprocess.run(
            command, cwd=ROOT, check=False, text=True, capture_output=True
        )
        totals_match = re.search(r"totals\s+(\{.*\})", completed.stdout)
        totals = ast.literal_eval(totals_match.group(1)) if totals_match else None
        payload["returncode"] = completed.returncode
        payload["observed_totals"] = totals
        payload["output_tail"] = completed.stdout[-4000:]
        failed_cases = totals and (totals.get("fail", 0) or totals.get("error", 0))
        payload["status"] = "pass" if completed.returncode == 0 and not failed_cases else "fail"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] in {"planned", "pass"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Run dependency-light static checks for Ascend C 910C source review.

This is a triage tool. It reports source patterns that require review and never
claims that compilation, precision, or device execution passed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".asc"}


def _source_files(paths: Iterable[Path]) -> list[Path]:
    files: set[Path] = set()
    for raw_path in paths:
        path = raw_path.resolve()
        if path.is_file() and path.suffix.lower() in SOURCE_SUFFIXES:
            files.add(path)
        elif path.is_dir():
            files.update(
                child.resolve()
                for child in path.rglob("*")
                if child.is_file() and child.suffix.lower() in SOURCE_SUFFIXES
            )
    return sorted(files)


def _finding(
    path: Path,
    line_number: int,
    rule_id: str,
    severity: str,
    message: str,
    line: str,
) -> dict[str, Any]:
    if any(part in {"kernel", "device", "op_kernel"} for part in path.parts):
        side = "KERNEL"
    elif any(part in {"host", "op_host", "op_graph", "op_api"} for part in path.parts):
        side = "HOST"
    else:
        side = "MIXED"
    return {
        "path": str(path),
        "line": line_number,
        "rule_id": rule_id,
        "severity": severity,
        "message": message,
        "source": line.strip(),
        "status": "SUSPICIOUS",
        "confidence": "MEDIUM",
        "side": side,
        "evidence": ["source pattern", "task contract", "target CANN API reference"],
        "impact": message,
        "fix": "核对调用链、任务契约和目标 CANN API 后修复或记录例外证据",
        "verification": "重新运行静态审查并完成编译、精度和设备门禁",
    }


def review_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    findings: list[dict[str, Any]] = []
    is_kernel = any(part in {"kernel", "device", "op_kernel"} for part in path.parts)
    is_host = any(part in {"host", "op_host"} for part in path.parts)
    device_line = is_kernel or "__aicore__" in text or "__global__" in text

    patterns: list[tuple[str, str, str, re.Pattern[str]]] = [
        (
            "KERNEL-11",
            "P0",
            "PIPE_ALL 会停住整条流水，必须由设计证据说明用途",
            re.compile(r"PipeBarrier\s*<\s*PIPE_ALL\s*>")
        ),
        (
            "KERNEL-12",
            "P1",
            "__VEC_SCOPE__ 需要按当前 910C 规范复核，不能直接作为生产 VF 路径",
            re.compile(r"\b__VEC_SCOPE__\b"),
        ),
        (
            "KERNEL-7",
            "P1",
            "Kernel 中使用 TILING_KEY_IS，需确认入口、Host 选择和 binary 注册链完整",
            re.compile(r"\bTILING_KEY_IS\s*\("),
        ),
        (
            "API-STD-MATH",
            "P1",
            "Device 代码使用标准库数学函数，必须核对 Ascend C API 替代路径",
            re.compile(r"\bstd::(?:abs|min|max|sqrt|pow|exp|log|log2|log10|sin|cos|tan|floor|ceil|round)\s*\("),
        ),
        (
            "API-DYNAMIC-MEMORY",
            "P1",
            "Device 代码使用动态内存，AI Core 路径必须改为受控的静态/UB 规划",
            re.compile(r"\b(?:new|malloc|calloc|realloc)\s*(?:<|\(|\[)"),
        ),
        (
            "API-GLOBAL-SCALAR",
            "P1",
            "GlobalTensor 单元素 GetValue/SetValue 属于生产反模式",
            re.compile(r"\b(?:GetValue|SetValue)\s*\([^)]*\)"),
        ),
    ]

    for index, line in enumerate(lines, start=1):
        for rule_id, severity, message, pattern in patterns:
            if not pattern.search(line):
                continue
            if rule_id == "API-GLOBAL-SCALAR":
                if (
                    "Gm" not in line
                    and "GM" not in line
                    and "GlobalTensor" not in line
                    and "global" not in line.lower()
                ):
                    continue
            if (
                rule_id in {"API-STD-MATH", "API-DYNAMIC-MEMORY", "API-GLOBAL-SCALAR"}
                and not device_line
            ):
                continue
            findings.append(_finding(path, index, rule_id, severity, message, line))

        if is_host and re.search(r'#include\s*[<"]kernel_operator\.h[>"]', line):
            findings.append(
                _finding(
                    path,
                    index,
                    "HOST-HEADER-BOUNDARY",
                    "P1",
                    "Host 文件不应包含 kernel_operator.h",
                    line,
                )
            )

    if is_kernel:
        set_count = len(re.findall(r"\b(?:CrossCore)?SetFlag\b", text))
        wait_count = len(re.findall(r"\b(?:CrossCore)?WaitFlag\b", text))
        if set_count and not wait_count:
            findings.append(
                _finding(
                    path,
                    1,
                    "KERNEL-SYNC-PAIR",
                    "P0",
                    "发现 SetFlag 但没有 WaitFlag，需逐路径核对事件配对和尾轮 drain",
                    "SetFlag/WaitFlag pair check",
                )
            )
        if wait_count and not set_count:
            findings.append(
                _finding(
                    path,
                    1,
                    "KERNEL-SYNC-PAIR",
                    "P0",
                    "发现 WaitFlag 但没有 SetFlag，需逐路径核对事件配对和首轮行为",
                    "SetFlag/WaitFlag pair check",
                )
            )
    return findings


def review(paths: Iterable[Path]) -> dict[str, Any]:
    files = _source_files(paths)
    findings = [finding for path in files for finding in review_file(path)]
    severity_counts = {
        severity: sum(item["severity"] == severity for item in findings)
        for severity in ("P0", "P1", "P2", "P3")
    }
    return {
        "valid": not any(item["severity"] in {"P0", "P1"} for item in findings),
        "files": [str(path) for path in files],
        "finding_count": len(findings),
        "severity_counts": severity_counts,
        "findings": findings,
        "evidence_boundary": (
            "static triage only; compile, precision, and device profile remain required"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--strict", action="store_true", help="return non-zero for P0/P1 findings")
    parser.add_argument("--json", action="store_true", help="emit machine-readable output")
    parser.add_argument("--output", type=Path, help="write the JSON result to this path")
    args = parser.parse_args()
    try:
        payload = review(args.paths)
    except OSError as error:
        print(f"review failed: {error}", file=sys.stderr)
        return 2
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if args.json:
        print(rendered)
    else:
        print(
            f"files={len(payload['files'])} findings={payload['finding_count']} "
            f"valid={payload['valid']}"
        )
        for finding in payload["findings"]:
            print(
                f"{finding['severity']} {finding['rule_id']} "
                f"{finding['path']}:{finding['line']} {finding['message']}"
            )
    if args.strict and not payload["valid"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

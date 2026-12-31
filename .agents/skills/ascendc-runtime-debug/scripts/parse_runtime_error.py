#!/usr/bin/env python3
"""Parse Ascend runtime error codes from a text log into JSON evidence."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

KNOWN: dict[str, tuple[str, str, str]] = {
    "161001": ("parameter", "parameter_nullptr", "检查输入输出指针和 tensor 生命周期"),
    "161002": ("parameter", "parameter_invalid", "核对 dtype、shape、属性和任务契约"),
    "361001": ("runtime", "runtime_error", "获取 aclGetRecentErrMsg 并检查设备状态和同步点"),
    "507035": (
        "vector_core_exception",
        "vector_core_exception",
        "检查 UB 对齐、DataCopyPad、UB 边界和 kernel dump",
    ),
    "561002": ("tiling", "tiling_error", "检查 TilingKey、分支覆盖、除零、越界和 shape 上限"),
    "561003": (
        "kernel_lookup",
        "kernel_not_found",
        "检查 SEL、TilingKey、SoC、vendor、安装包和 OPP 路径",
    ),
    "561107": ("environment", "opp_path_missing", "检查 ASCEND_OPP_PATH 和动态库路径"),
    "561112": ("kernel_package", "kernel_package_missing", "检查算子二进制包和 LD_LIBRARY_PATH"),
    "EE1016": ("external_constraint", "capture_constraint", "检查 capture 状态和被禁止的同步操作"),
    "107030": (
        "external_constraint",
        "capture_constraint",
        "检查 capture 状态、同步操作和执行方归属",
    ),
    "E89999": ("tiling", "vector_tiling_check", "按规格对账 Tiling 参数和容量边界"),
    "E69999": ("device_internal", "cube_internal", "收集 kernel dump、设备状态和二进制身份"),
    "EZ9999": ("parameter", "ops_nullptr", "检查属性指针和调用参数"),
}
CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\d{6}|E\d{5}|EZ\d{4}|EE\d{4})(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def _classify(code: str) -> tuple[str, str, str]:
    normalized = code.upper()
    if normalized in KNOWN:
        return KNOWN[normalized]
    if normalized.startswith("161"):
        return "parameter", "unknown_code_in_family", "按参数错误流程核对 dtype、shape 和属性"
    if normalized.startswith("361"):
        return "runtime", "unknown_code_in_family", "保留 aclGetRecentErrMsg 和设备状态后人工复核"
    if normalized.startswith("561"):
        return "internal", "unknown_code_in_family", "保留 plog、二进制和环境证据后人工复核"
    return "unknown", "unknown_code", "查询官方错误码并保留原始日志上下文"


def parse_text(text: str, source: str = "<memory>") -> dict[str, Any]:
    errors: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), 1):
        for match in CODE_RE.finditer(line):
            code = match.group(0).upper()
            category, reason, next_step = _classify(code)
            errors.append({
                "line": line_number,
                "code": code,
                "category": category,
                "reason": reason,
                "next_step": next_step,
                "content": line.strip(),
            })
    return {
        "status": "diagnostic_required" if errors else "ok",
        "source": source,
        "error_count": len(errors),
        "errors": errors,
        "unknown_codes": sorted(
            {item["code"] for item in errors if item["reason"] == "unknown_code"}
        ),
        "fail_closed": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="plog or runtime error text")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    path = Path(args.input)
    if not path.is_file():
        parser.error(f"input does not exist: {path}")
    result = parse_text(path.read_text(encoding="utf-8", errors="replace"), str(path))
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

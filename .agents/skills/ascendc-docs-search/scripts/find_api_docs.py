#!/usr/bin/env python3
"""Search local Ascend C devkit documentation, examples, and implementation files."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def _resource_roots(
    devkit: Path, include_examples: bool, include_impl: bool
) -> list[tuple[str, Path]]:
    roots = [("api", devkit / "docs" / "zh" / "api")]
    if include_examples:
        roots.append(("example", devkit / "examples"))
    if include_impl:
        roots.append(("impl", devkit / "impl"))
    return roots


def _line_hits(path: Path, keyword: str, limit: int = 8) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    needle = keyword.casefold()
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for number, line in enumerate(lines, 1):
            if needle in line.casefold():
                hits.append({"line": number, "text": line.strip()[:240]})
                if len(hits) >= limit:
                    break
    except OSError:
        return []
    return hits


def search(
    devkit: Path,
    api_names: Iterable[str],
    keyword: str | None,
    include_examples: bool,
    include_impl: bool,
    max_results: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    api_needles = [name.casefold() for name in api_names]
    for kind, root in _resource_roots(devkit, include_examples, include_impl):
        if not root.is_dir():
            continue
        suffixes = {".md"} if kind == "api" else {".md", ".c", ".cc", ".cpp", ".h", ".hpp", ".asc"}
        paths = sorted(
            (
                item
                for item in root.rglob("*")
                if item.is_file() and item.suffix.casefold() in suffixes
            ),
            key=lambda item: (
                0 if item.stem.casefold() in api_needles else 1,
                str(item).casefold(),
            ),
        )
        for path in paths:
            name = path.name.casefold()
            filename_match = bool(api_needles) and any(
                name.startswith(f"{needle}") for needle in api_needles
            )
            content_hits = _line_hits(path, keyword) if keyword else []
            if not filename_match and not content_hits:
                continue
            records.append(
                {
                    "path": str(path.relative_to(devkit)),
                    "kind": kind,
                    "filename_match": filename_match,
                    "content_hits": content_hits,
                    "variant": path.stem,
                }
            )
            if len(records) >= max_results:
                return records
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devkit-root", type=Path, default=Path(os.environ.get("ASC_DEVKIT_DIR", ""))
    )
    parser.add_argument(
        "--api", action="append", default=[], help="API name prefix, repeat for variants"
    )
    parser.add_argument("--keyword", help="case-insensitive content search")
    parser.add_argument("--include-examples", action="store_true")
    parser.add_argument("--include-impl", action="store_true")
    parser.add_argument("--max-results", type=int, default=50)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not args.devkit_root or not str(args.devkit_root):
        print("ASC_DEVKIT_DIR or --devkit-root is required", file=sys.stderr)
        return 2
    if not args.api and not args.keyword:
        print("--api or --keyword is required", file=sys.stderr)
        return 2
    if args.max_results < 1 or args.max_results > 500:
        print("--max-results must be between 1 and 500", file=sys.stderr)
        return 2
    devkit = args.devkit_root.expanduser().resolve()
    api_root = devkit / "docs" / "zh" / "api"
    if not api_root.is_dir():
        print(f"API documentation directory is missing: {api_root}", file=sys.stderr)
        return 2
    records = search(
        devkit,
        args.api,
        args.keyword,
        args.include_examples,
        args.include_impl,
        args.max_results,
    )
    payload = {
        "status": "found" if records else "not_found",
        "devkit_root": str(devkit),
        "results": records,
        "online_fallback": "manual_approval_required",
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered if args.json else "\n".join(item["path"] for item in records))
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())

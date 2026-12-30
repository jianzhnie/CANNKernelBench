"""Auditable helpers for candidate lineage, failure policy, and campaign resume.

The functions in this module are deliberately filesystem-only.  They do not run
candidate code or infer a performance result.  A campaign driver can use them to
freeze its inputs, validate a resume, and require an explicit decision when a
bundle fails repeatedly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
PATCH_STATES = {"PENDING", "KEEP_PATCH", "REVERT_PATCH", "HOLD_PATCH"}
OPEN_PLACEHOLDER_STATES = {"OPEN", "PENDING"}
RESTORED_PLACEHOLDER_STATES = {"RESTORED", "CLOSED"}


def _relative_label(path: Path, root: Path) -> str:
    """Return a stable path label, rejecting paths outside ``root``."""

    resolved = path.resolve()
    root_resolved = root.resolve()
    try:
        relative = resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"path is outside snapshot root: {path}") from exc
    return relative.as_posix()


def _iter_snapshot_files(path: Path) -> Iterable[Path]:
    if path.is_symlink():
        raise ValueError(f"snapshot does not accept symlinks: {path}")
    if path.is_file():
        yield path
        return
    if not path.is_dir():
        raise ValueError(f"snapshot path does not exist: {path}")
    for child in sorted(path.rglob("*")):
        if any(part in {".git", "__pycache__"} for part in child.parts):
            continue
        if child.is_symlink():
            raise ValueError(f"snapshot does not accept symlinks: {child}")
        if child.is_file() and child.suffix not in {".pyc", ".pyo"}:
            yield child


def snapshot_digest(paths: Sequence[str | os.PathLike[str]], *, root: Path | None = None) -> str:
    """Hash a deterministic source/config snapshot.

    File names and contents are included.  Empty directories do not affect the
    digest because they cannot change a candidate's executable inputs.
    """

    root_path = (root or Path.cwd()).resolve()
    entries: list[tuple[str, Path]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = root_path / path
        path = path.resolve()
        for file_path in _iter_snapshot_files(path):
            entries.append((_relative_label(file_path, root_path), file_path))
    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    for label, file_path in entries:
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def write_resume_snapshot(
    output: Path,
    paths: Sequence[str | os.PathLike[str]],
    *,
    root: Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a resume manifest containing the immutable input digest."""

    root_path = (root or Path.cwd()).resolve()
    normalized_paths = [
        _relative_label(
            (root_path / Path(path)) if not Path(path).is_absolute() else Path(path),
            root_path,
        )
        for path in paths
    ]
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "root": str(root_path),
        "frozen_inputs": sorted(normalized_paths),
        "snapshot_digest": snapshot_digest(paths, root=root_path),
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def validate_resume_snapshot(
    snapshot: Mapping[str, Any],
    *,
    root: Path | None = None,
    expected_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Recompute a resume digest and report every mismatch."""

    errors: list[str] = []
    frozen_inputs = snapshot.get("frozen_inputs")
    recorded_digest = snapshot.get("snapshot_digest")
    if not isinstance(frozen_inputs, list) or not frozen_inputs or not all(
        isinstance(item, str) and item.strip() for item in frozen_inputs
    ):
        errors.append("frozen_inputs must be a non-empty list of paths")
        frozen_inputs = []
    if not isinstance(recorded_digest, str) or len(recorded_digest) != 64:
        errors.append("snapshot_digest must be a SHA256 hex digest")
        recorded_digest = ""
    actual_digest = ""
    if frozen_inputs and recorded_digest:
        try:
            actual_digest = snapshot_digest(frozen_inputs, root=(root or Path.cwd()))
        except (OSError, ValueError) as exc:
            errors.append(f"snapshot cannot be recomputed: {exc}")
        if actual_digest and actual_digest != recorded_digest:
            errors.append("frozen input digest changed since campaign creation")
    if expected_metadata:
        metadata = snapshot.get("metadata")
        if not isinstance(metadata, Mapping):
            errors.append("resume snapshot is missing metadata")
        else:
            for key, expected in expected_metadata.items():
                if metadata.get(key) != expected:
                    errors.append(f"resume metadata mismatch: {key}")
    return {
        "valid": not errors,
        "recorded_digest": recorded_digest,
        "actual_digest": actual_digest,
        "errors": errors,
    }


def validate_decision_lineage(record: Mapping[str, Any]) -> list[str]:
    """Validate one structured candidate decision record."""

    errors: list[str] = []
    for field in ("decision_id", "lever_id", "state"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            errors.append(f"{field} must be a non-empty string")
    state = record.get("state")
    if state not in PATCH_STATES:
        errors.append(f"state must be one of {sorted(PATCH_STATES)}")
    depends_on = record.get("depends_on", [])
    if not isinstance(depends_on, list) or not all(
        isinstance(item, str) and item.strip() for item in depends_on
    ):
        errors.append("depends_on must be a list of decision IDs")
    elif record.get("decision_id") in depends_on:
        errors.append("decision cannot depend on itself")
    if state == "REVERT_PATCH" and not (
        isinstance(record.get("rollback_reason"), str) and record["rollback_reason"].strip()
    ):
        errors.append("REVERT_PATCH requires rollback_reason")
    if state == "KEEP_PATCH" and not (
        isinstance(record.get("outcome"), str) and record["outcome"].strip()
    ):
        errors.append("KEEP_PATCH requires outcome")
    return errors


def validate_lineage(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Validate IDs and dependency references across a decision DAG."""

    errors: list[str] = []
    ids: set[str] = set()
    for index, record in enumerate(records):
        row_errors = validate_decision_lineage(record)
        errors.extend(f"record {index}: {error}" for error in row_errors)
        decision_id = record.get("decision_id")
        if isinstance(decision_id, str):
            if decision_id in ids:
                errors.append(f"duplicate decision_id: {decision_id}")
            ids.add(decision_id)
    for index, record in enumerate(records):
        dependencies = record.get("depends_on", [])
        for dependency in dependencies if isinstance(dependencies, list) else []:
            if dependency not in ids:
                errors.append(f"record {index}: unknown dependency: {dependency}")
    graph = {
        record.get("decision_id"): record.get("depends_on", [])
        for record in records
        if isinstance(record.get("decision_id"), str)
    }
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(decision_id: str) -> None:
        if decision_id in visiting:
            errors.append(f"decision lineage contains a cycle at {decision_id}")
            return
        if decision_id in visited:
            return
        visiting.add(decision_id)
        for dependency in graph.get(decision_id, []):
            if dependency in graph:
                visit(dependency)
        visiting.remove(decision_id)
        visited.add(decision_id)

    for decision_id in graph:
        visit(decision_id)
    return errors


def consecutive_bundle_failures(
    history: Sequence[Mapping[str, Any]], bundle_id: str
) -> int:
    """Count failures at the tail for one unchanged bundle."""

    count = 0
    for event in reversed(history):
        if event.get("bundle_id") != bundle_id:
            break
        if str(event.get("status", "")).upper() not in {
            "FAILED",
            "COMPILE_FAILED",
            "RUNTIME_FAILED",
        }:
            break
        count += 1
    return count


def failure_policy(
    history: Sequence[Mapping[str, Any]], *, bundle_id: str, threshold: int = 2
) -> dict[str, Any]:
    """Return the retry decision for an unchanged high-risk bundle."""

    if threshold < 1:
        raise ValueError("failure threshold must be positive")
    failures = consecutive_bundle_failures(history, bundle_id)
    requires_unbundle = failures >= threshold
    return {
        "bundle_id": bundle_id,
        "consecutive_failures": failures,
        "threshold": threshold,
        "retry_allowed": not requires_unbundle,
        "requires_unbundle": requires_unbundle,
        "placeholder_required": requires_unbundle,
        "reason": (
            "split the bundle and probe one mechanism before retrying"
            if requires_unbundle
            else "unchanged bundle retry remains within the failure budget"
        ),
    }


def validate_placeholder_ledger(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Validate placeholder entries and determine whether promotion is blocked."""

    errors: list[str] = []
    open_entries = 0
    for index, entry in enumerate(entries):
        if not isinstance(entry.get("placeholder_id"), str) or not entry["placeholder_id"].strip():
            errors.append(f"entry {index}: placeholder_id is required")
        state = entry.get("state")
        if state in OPEN_PLACEHOLDER_STATES:
            open_entries += 1
            if not isinstance(entry.get("decision"), str) or not entry["decision"].strip():
                errors.append(f"entry {index}: open placeholder requires decision")
        elif state in RESTORED_PLACEHOLDER_STATES:
            if not isinstance(entry.get("restored_at"), str) or not entry["restored_at"].strip():
                errors.append(f"entry {index}: restored placeholder requires restored_at")
        else:
            errors.append(f"entry {index}: invalid placeholder state {state!r}")
    return {
        "valid": not errors,
        "promotion_blocked": open_entries > 0 or bool(errors),
        "open": open_entries,
        "errors": errors,
    }


def price_lever(lever: Mapping[str, Any]) -> dict[str, Any]:
    """Compute simple latency deltas from a measured lever pricing row."""

    required = ("lever_id", "baseline_us", "add_one_us", "remove_one_us", "all_on_us")
    missing = [field for field in required if field not in lever]
    if missing:
        raise ValueError(f"lever pricing row is missing fields: {missing}")
    values = {field: float(lever[field]) for field in required[1:]}
    if any(value <= 0 for value in values.values()):
        raise ValueError("lever pricing timings must be positive")
    return {
        "lever_id": str(lever["lever_id"]),
        "baseline_us": values["baseline_us"],
        "add_one_us": values["add_one_us"],
        "remove_one_us": values["remove_one_us"],
        "all_on_us": values["all_on_us"],
        "add_one_speedup": values["baseline_us"] / values["add_one_us"],
        "remove_one_penalty": values["remove_one_us"] / values["baseline_us"],
        "all_on_speedup": values["baseline_us"] / values["all_on_us"],
    }


def validate_lever_pricing(payload: Mapping[str, Any], *, max_trials: int) -> list[str]:
    """Validate a bounded, single-device lever pricing campaign."""

    errors: list[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version must be 1")
    if payload.get("device_lock") is not True:
        errors.append("lever pricing requires device_lock=true")
    if not isinstance(payload.get("device"), str) or not payload["device"].startswith("npu:"):
        errors.append("lever pricing requires one NPU device")
    rows = payload.get("levers")
    if not isinstance(rows, list) or not rows:
        errors.append("levers must be a non-empty list")
        rows = []
    trial_count = payload.get("trial_count")
    if isinstance(trial_count, bool) or not isinstance(trial_count, int) or trial_count < 1:
        errors.append("trial_count must be a positive integer")
    elif trial_count > max_trials:
        errors.append("trial_count exceeds configured max_trials")
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            errors.append(f"lever {index} must be a mapping")
            continue
        try:
            price_lever(row)
        except (TypeError, ValueError) as exc:
            errors.append(f"lever {index}: {exc}")
    return errors


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON document must be an object: {path}")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    snapshot_parser = subparsers.add_parser("snapshot")
    snapshot_parser.add_argument("--root", type=Path, default=Path.cwd())
    snapshot_parser.add_argument("--output", type=Path, required=True)
    snapshot_parser.add_argument("--metadata", type=Path)
    snapshot_parser.add_argument("paths", nargs="+", type=Path)

    resume_parser = subparsers.add_parser("resume-check")
    resume_parser.add_argument("--snapshot", type=Path, required=True)
    resume_parser.add_argument("--root", type=Path, default=Path.cwd())

    price_parser = subparsers.add_parser("price-levers")
    price_parser.add_argument("--input", type=Path, required=True)
    price_parser.add_argument("--max-trials", type=int, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            metadata = _load_json(args.metadata) if args.metadata else None
            print(
                json.dumps(
                    write_resume_snapshot(
                        args.output, args.paths, root=args.root, metadata=metadata
                    ),
                    indent=2,
                )
            )
            return 0
        if args.command == "resume-check":
            result = validate_resume_snapshot(_load_json(args.snapshot), root=args.root)
            print(json.dumps(result, indent=2))
            return 0 if result["valid"] else 2
        payload = _load_json(args.input)
        errors = validate_lever_pricing(payload, max_trials=args.max_trials)
        result = {
            "valid": not errors,
            "errors": errors,
            "levers": (
                [price_lever(row) for row in payload.get("levers", [])]
                if not errors
                else []
            ),
        }
        print(json.dumps(result, indent=2))
        return 0 if not errors else 2
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"candidate evolution command failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

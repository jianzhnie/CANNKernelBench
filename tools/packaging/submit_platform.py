"""Validate, submit, and optionally monitor a CANNBench ZIP archive."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

TERMINAL_STATUSES = frozenset(
    {
        "succeeded",
        "validation_failed",
        "prepare_failed",
        "compile_failed",
        "correctness_failed",
        "performance_failed",
        "archive_failed",
        "timed_out",
        "infra_error",
        "canceled",
        "cancelled",
        "failed",
        "invalidated",
    }
)
FORBIDDEN_PARTS = frozenset({"build", "dist", "__pycache__"})
FORBIDDEN_SUFFIXES = frozenset({".pyc", ".pyo", ".json", ".csv", ".log", ".toml"})


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _token_from_environment(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"environment variable {name} is unset")
    return value


def _archive_root(entries: list[str]) -> str:
    normalized = [entry.strip("/").replace("\\", "/") for entry in entries if entry.strip("/")]
    for prefix in ("",):
        if f"{prefix}build.sh" in normalized and f"{prefix}setup.py" in normalized:
            return prefix
    top_levels = {entry.split("/", 1)[0] for entry in normalized}
    if len(top_levels) == 1:
        prefix = next(iter(top_levels)) + "/"
        if f"{prefix}build.sh" in normalized and f"{prefix}setup.py" in normalized:
            return prefix
    raise ValueError(
        "ZIP must contain build.sh and setup.py at its root or under one outer directory"
    )


def validate_archive(path: Path) -> None:
    """Validate the local ZIP structure before any network request."""

    if not path.is_file():
        raise SystemExit(f"submission archive not found: {path}")
    try:
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            if len(names) != len(set(names)):
                raise ValueError("ZIP contains duplicate file names")
            root = _archive_root(names)
            required = (
                f"{root}build.sh",
                f"{root}setup.py",
                f"{root}cann_bench/__init__.py",
            )
            missing = [name for name in required if name not in names]
            if missing:
                raise ValueError(f"ZIP is missing required files: {', '.join(missing)}")
            for info in infos:
                relative = (
                    info.filename[len(root) :]
                    if info.filename.startswith(root)
                    else info.filename
                )
                normalized_relative = relative.replace("\\", "/")
                parts = PurePosixPath(normalized_relative).parts
                if ".." in parts or normalized_relative.startswith("/"):
                    raise ValueError(f"ZIP contains an unsafe path: {info.filename}")
                if any(part in FORBIDDEN_PARTS for part in parts) or (
                    PurePosixPath(normalized_relative).suffix in FORBIDDEN_SUFFIXES
                ):
                    raise ValueError(f"ZIP contains a build or run artifact: {info.filename}")
                if info.is_dir():
                    continue
                file_mode = (info.external_attr >> 16) & 0o170000
                if file_mode == 0o120000:
                    raise ValueError(f"ZIP contains a symbolic link: {info.filename}")
    except (OSError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"invalid submission archive {path}: {exc}") from exc


def _task_parameter_names(task_root: Path, operator: str) -> list[str] | None:
    """Read positional parameter names from a local official task schema."""

    for proto_path in sorted(task_root.glob(f"level*/{operator}/proto.yaml")):
        text = proto_path.read_text(encoding="utf-8")
        match = re.search(
            rf"^schema:\s*{re.escape(operator)}\(([^)]*)\)",
            text,
            re.MULTILINE,
        )
        if not match:
            continue
        names = []
        for parameter in match.group(1).split(","):
            parameter = parameter.strip()
            if not parameter or parameter == "*":
                continue
            names.append(parameter.split("=")[0].split()[-1])
        return names
    return None


def validate_operator_signatures(
    archive_path: Path,
    selected_operators: list[str],
    task_root: Path,
) -> None:
    """Catch schema keyword mismatches before spending platform credits."""

    if not task_root.is_dir():
        return
    with zipfile.ZipFile(archive_path) as archive:
        names = [name for name in archive.namelist() if name.endswith(".py")]
        for operator in selected_operators:
            expected = _task_parameter_names(task_root, operator)
            if not expected:
                continue
            source_candidates = []
            for name in names:
                normalized_parts = tuple(Path(name.lstrip("./")).parts)
                exact_suffixes = (
                    ("cann_bench", f"{operator}.py"),
                    ("cann_bench", f"{operator}_impl.py"),
                ) + tuple(
                    ("cann_bench", backend, f"{operator}.py")
                    for backend in ("ascendc", "tilelang", "triton")
                )
                if any(
                    normalized_parts[-len(suffix) :] == suffix
                    for suffix in exact_suffixes
                ):
                    source_candidates.append(name)
            actual: list[str] | None = None
            source_name = None
            for source_name in source_candidates:
                try:
                    tree = ast.parse(archive.read(source_name).decode("utf-8"))
                except (SyntaxError, UnicodeDecodeError):
                    continue
                function = next(
                    (
                        node
                        for node in ast.walk(tree)
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and node.name == operator
                    ),
                    None,
                )
                if function is None:
                    continue
                positional = function.args.posonlyargs + function.args.args
                if function.args.vararg or function.args.kwarg:
                    continue
                # The task schema uses ``*`` to mark keyword-only arguments.
                # Include those names after positional arguments so schemas
                # such as ``quant_matmul(..., *, offset=None)`` are checked
                # against the actual public signature.
                actual = [arg.arg for arg in positional] + [
                    arg.arg for arg in function.args.kwonlyargs
                ]
                break
            if actual is None:
                continue
            if actual != expected:
                raise SystemExit(
                    f"{operator} signature mismatch in {source_name}: "
                    f"expected parameters {expected}, found {actual}. "
                    "Rename parameters to the official proto.yaml names before submitting."
                )


def _curl_config(
    *,
    url: str,
    token: str,
    method: str | None = None,
    forms: dict[str, str] | None = None,
    upload: Path | None = None,
) -> tuple[Path, Path]:
    directory = Path(tempfile.mkdtemp(prefix="cannbench-http-"))
    token_path = directory / "token"
    token_path.write_text(token, encoding="utf-8")
    token_path.chmod(0o600)
    config_path = directory / "curl.conf"
    body_path = directory / "response"
    lines = [
        f'url = {json.dumps(url)}',
        f'header = {json.dumps(f"Authorization: Bearer {token}")}',
        "silent",
        "show-error",
        f'output = {json.dumps(str(body_path))}',
    ]
    if method:
        lines.append(f'request = {json.dumps(method)}')
    for key, value in (forms or {}).items():
        lines.append(f'form = {json.dumps(f"{key}={value}")}')
    if upload is not None:
        lines.append(f'form = {json.dumps(f"file=@{upload}")}')
    config_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    config_path.chmod(0o600)
    return config_path, body_path


def _request(
    url: str,
    token: str,
    *,
    method: str | None = None,
    forms: dict[str, str] | None = None,
    upload: Path | None = None,
) -> tuple[int, Any]:
    config_path, body_path = _curl_config(
        url=url,
        token=token,
        method=method,
        forms=forms,
        upload=upload,
    )
    try:
        result = subprocess.run(
            ["curl", "--config", str(config_path), "--write-out", "%{http_code}"],
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
        status_text = result.stdout.strip()[-3:]
        status = int(status_text) if status_text.isdigit() else 0
        raw = body_path.read_text(encoding="utf-8", errors="replace") if body_path.exists() else ""
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"raw": raw}
        if status < 200 or status >= 300:
            detail = payload.get("detail", payload) if isinstance(payload, dict) else payload
            raise RuntimeError(f"HTTP {status} from {url}: {detail}")
        return status, payload
    finally:
        for path in (config_path, config_path.parent / "token", config_path.parent / "response"):
            path.unlink(missing_ok=True)
        config_path.parent.rmdir()


def _benchmark_metadata(base_url: str, benchmark_slug: str) -> dict[str, Any]:
    _, payload = _request(f"{base_url}/api/benchmarks", "")
    for benchmark in payload.get("benchmarks", []):
        if benchmark.get("slug") == benchmark_slug:
            return benchmark
    raise SystemExit(f"benchmark not found: {benchmark_slug}")


def _validate_dynamic_metadata(
    *,
    base_url: str,
    token: str,
    benchmark_slug: str,
    benchmark_version: str | None,
    target_hardware: str,
    selected_operators: list[str],
) -> str:
    benchmark = _benchmark_metadata(base_url, benchmark_slug)
    accepted_versions = benchmark.get("accepted_submission_versions") or []
    resolved_version = (
        benchmark_version
        or benchmark.get("submission_version")
        or benchmark.get("latest_version")
    )
    if resolved_version not in accepted_versions:
        raise SystemExit(
            f"benchmark version {resolved_version!r} is not accepted for {benchmark_slug}: "
            f"{accepted_versions}"
        )
    operators = {
        item.get("function_name") or item.get("operator")
        for item in benchmark.get("multi_operators", [])
    }
    unknown = sorted(set(selected_operators) - operators)
    if unknown:
        raise SystemExit(f"operators are not in {benchmark_slug}: {', '.join(unknown)}")
    _, runners = _request(f"{base_url}/api/meta/runners", token)
    device = next(
        (
            item
            for item in runners.get("devices", [])
            if item.get("hardware") == target_hardware
        ),
        None,
    )
    if device is None:
        raise SystemExit(f"target hardware is not listed by CANNBench: {target_hardware}")
    if not device.get("online"):
        raise SystemExit(f"target hardware has no online runner: {target_hardware}")
    _, credits = _request(f"{base_url}/api/submissions/credits", token)
    remaining = int(credits.get("credits", {}).get("remaining", 0))
    if remaining < len(selected_operators):
        raise SystemExit(
            "insufficient submission credits: "
            f"need {len(selected_operators)}, remaining {remaining}"
        )
    return resolved_version


def submit(args: argparse.Namespace) -> int:
    archive = Path(args.archive).resolve(strict=True)
    validate_archive(archive)
    token = _token_from_environment(args.token_env)
    selected = [item.strip() for item in args.operators.split(",") if item.strip()]
    if not selected:
        raise SystemExit("--operators must contain at least one operator")
    if len(selected) != len(set(selected)):
        raise SystemExit("--operators contains duplicate operator names")
    validate_operator_signatures(archive, selected, Path(args.task_root))
    version = _validate_dynamic_metadata(
        base_url=args.base_url.rstrip("/"),
        token=token,
        benchmark_slug=args.benchmark_slug,
        benchmark_version=args.benchmark_version,
        target_hardware=args.target_hardware,
        selected_operators=selected,
    )
    run_dir = Path(
        args.run_dir
        or f"/tmp/cannbench-runs/{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "package.sha256").write_text(
        subprocess.check_output(["sha256sum", str(archive)], text=True), encoding="utf-8"
    )
    aggregation_token = args.aggregation_token or os.environ.get(
        args.aggregation_token_env, ""
    ).strip()
    if not aggregation_token:
        raise SystemExit(
            "aggregation token is missing, pass --aggregation-token or set "
            f"{args.aggregation_token_env}"
        )
    forms = {
        "source": "cli",
        "benchmark_slug": args.benchmark_slug,
        "benchmark_version": version,
        "target_hardware": args.target_hardware,
        "implementation_language": args.implementation_language,
        "selected_operators": json.dumps(selected, ensure_ascii=False),
        "job_tag": args.job_tag,
        "aggregation_token": aggregation_token,
        "is_private": "true" if args.is_private else "false",
    }
    _, response = _request(
        f"{args.base_url.rstrip('/')}/api/submissions",
        token,
        method="POST",
        forms=forms,
        upload=archive,
    )
    _json_dump(run_dir / "submission.json", response)
    job_id = response.get("job", {}).get("id")
    if not job_id:
        raise SystemExit("submission response did not include job.id")
    print(f"submission_id={response.get('submission', {}).get('id', '')}")
    print(f"job_id={job_id}")
    print(f"run_dir={run_dir}")
    if not args.wait:
        return 0
    deadline = time.monotonic() + args.timeout
    while True:
        _, job = _request(
            f"{args.base_url.rstrip('/')}/api/jobs/{job_id}?detail=summary",
            token,
        )
        _json_dump(run_dir / "job.json", job)
        status = job.get("job", job).get("status", "unknown")
        print(f"status={status}")
        if status in TERMINAL_STATUSES:
            break
        if time.monotonic() >= deadline:
            raise SystemExit(f"timed out waiting for {job_id}, latest status={status}")
        time.sleep(args.poll_interval)
    for suffix in ("logs", "results", "artifacts"):
        try:
            _, payload = _request(
                f"{args.base_url.rstrip('/')}/api/jobs/{job_id}/{suffix}",
                token,
            )
        except RuntimeError as exc:
            payload = {"error": str(exc)}
        _json_dump(run_dir / f"{suffix}.json", payload)
    return 0 if status == "succeeded" else 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument(
        "--operators", required=True, help="comma-separated benchmark function names"
    )
    parser.add_argument("--aggregation-token")
    parser.add_argument("--aggregation-token-env", default="CANN_BENCH_AGGREGATION_TOKEN")
    parser.add_argument("--job-tag", default="CANNKernelBench-CLI")
    parser.add_argument("--benchmark-slug", default="official-tasks")
    parser.add_argument("--benchmark-version")
    parser.add_argument("--target-hardware", default="910c")
    parser.add_argument("--implementation-language", default="triton_ascend")
    parser.add_argument("--token-env", default="CANN_BENCH_TOKEN")
    parser.add_argument("--base-url", default="https://cannbench.com")
    parser.add_argument("--task-root", default="tasks")
    parser.add_argument("--run-dir")
    parser.add_argument("--is-private", action="store_true")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-interval", type=float, default=10.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    raise SystemExit(submit(parser.parse_args()))


if __name__ == "__main__":
    main()

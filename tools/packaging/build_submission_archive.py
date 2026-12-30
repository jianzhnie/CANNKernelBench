"""Create a clean CANNBench ZIP from the repository or an RSI snapshot."""

from __future__ import annotations

import argparse
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

from kernel._operator_catalog import ALL_OPERATORS

SUBMISSION_PACKAGE = "cann_bench"
LOCAL_PACKAGE = "kernel"
SUPPORTED_BACKENDS = ("ascendc", "tilelang", "triton")

_IGNORE = shutil.ignore_patterns(
    "build",
    "dist",
    "*.egg-info",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    "*.log",
    "*.json",
    "*.csv",
)


def _write_archive(stage_root: Path, output_path: Path, archive_root: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(stage_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(archive_root))
    return output_path


def _copy_submission_files(source_path: Path, stage_root: Path) -> None:
    """Copy the files that are valid inputs to a platform submission."""

    # The platform accepts the legacy setup.py build inputs.  pyproject.toml is
    # rejected by the submission gateway as an undocumented source extension.
    for entry_name in ("setup.py", "build.sh", "README.md"):
        source_entry = source_path / entry_name
        target_entry = stage_root / entry_name
        shutil.copy2(source_entry, target_entry)
    source_package = source_path / LOCAL_PACKAGE
    if not source_package.is_dir():
        raise FileNotFoundError(f"missing local package directory: {source_package}")
    shutil.copytree(source_package, stage_root / SUBMISSION_PACKAGE, ignore=_IGNORE)
    _normalize_submission_metadata(stage_root)


def _normalize_submission_metadata(stage_root: Path) -> None:
    """Rewrite local package metadata to the platform's canonical name."""

    setup_path = stage_root / "setup.py"
    setup_source = setup_path.read_text(encoding="utf-8")
    setup_source = re.sub(
        r'(\bname\s*=\s*["\'])kernel(["\'])',
        rf"\g<1>{SUBMISSION_PACKAGE}\g<2>",
        setup_source,
        count=1,
    )
    setup_source = re.sub(
        r"(packages\s*=\s*find_packages\(include=\[)\s*['\"]kernel['\"]\s*,\s*['\"]kernel\.\*['\"](\]\))",
        rf'\g<1>"{SUBMISSION_PACKAGE}", "{SUBMISSION_PACKAGE}.*"\g<2>',
        setup_source,
        count=1,
    )
    setup_path.write_text(setup_source, encoding="utf-8")

    pyproject_path = stage_root / "pyproject.toml"
    if pyproject_path.exists():
        pyproject_source = pyproject_path.read_text(encoding="utf-8")
        pyproject_source = re.sub(
            r'(^name\s*=\s*["\'])kernel(["\'])',
            rf"\g<1>{SUBMISSION_PACKAGE}\g<2>",
            pyproject_source,
            count=1,
            flags=re.MULTILINE,
        )
        pyproject_path.write_text(pyproject_source, encoding="utf-8")

    build_path = stage_root / "build.sh"
    build_source = build_path.read_text(encoding="utf-8")
    build_source = build_source.replace("kernel*.whl", f"{SUBMISSION_PACKAGE}*.whl")
    build_path.write_text(build_source, encoding="utf-8")


def _normalize_submission_layout(stage_root: Path) -> None:
    """Ensure a snapshot uses the canonical package directory and metadata."""

    local_package = stage_root / LOCAL_PACKAGE
    submission_package = stage_root / SUBMISSION_PACKAGE
    if local_package.is_dir() and submission_package.exists():
        raise ValueError(
            f"snapshot contains both {LOCAL_PACKAGE}/ and {SUBMISSION_PACKAGE}/ packages"
        )
    if local_package.is_dir():
        local_package.rename(submission_package)
    if not submission_package.is_dir():
        raise FileNotFoundError(f"missing submission package directory: {submission_package}")
    _normalize_submission_metadata(stage_root)


def _write_backend_entrypoint(path: Path, backend: str) -> None:
    """Export every operator from one backend at the platform entrypoint."""

    lines = [
        f'"""Public {backend} CANNBench submission operators."""',
        "",
        f"from .{backend} import (",
        *(f"    {operator_name}," for operator_name in ALL_OPERATORS),
        ")",
        "",
        "__all__ = [",
        *(f'    "{operator_name}",' for operator_name in ALL_OPERATORS),
        "]",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _set_package_version(stage_root: Path, package_version: str | None) -> None:
    """Set the wheel version in both supported build metadata files."""

    if package_version is None:
        return
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:\+[0-9A-Za-z.-]+)?", package_version):
        raise ValueError(f"invalid package version: {package_version}")
    setup_path = stage_root / "setup.py"
    setup_source = setup_path.read_text(encoding="utf-8")
    setup_source, setup_count = re.subn(
        r'version\s*=\s*["\'][^"\']+["\']',
        f'version="{package_version}"',
        setup_source,
        count=1,
    )
    if setup_count != 1:
        raise ValueError("setup.py does not contain a version field")
    setup_path.write_text(setup_source, encoding="utf-8")
    pyproject_path = stage_root / "pyproject.toml"
    if pyproject_path.exists():
        pyproject_source = pyproject_path.read_text(encoding="utf-8")
        pyproject_source, pyproject_count = re.subn(
            r'^version\s*=\s*["\'][^"\']+["\']',
            f'version = "{package_version}"',
            pyproject_source,
            count=1,
            flags=re.MULTILINE,
        )
        if pyproject_count != 1:
            raise ValueError("pyproject.toml does not contain a version field")
        pyproject_path.write_text(pyproject_source, encoding="utf-8")


def create_submission_archive(output_path: Path, package_version: str | None = None) -> Path:
    """Copy the repository submission template with one outer directory."""
    if output_path.exists():
        raise FileExistsError(f"submission archive already exists: {output_path}")
    repository_root = Path(__file__).resolve().parents[2]
    source_path = repository_root
    outer_name = "cannbench-all-levels"
    with tempfile.TemporaryDirectory(
        prefix="cannbench-all-levels-"
    ) as temporary_directory:
        stage_root = Path(temporary_directory) / outer_name
        stage_root.mkdir(parents=True)
        _copy_submission_files(source_path, stage_root)
        _set_package_version(stage_root, package_version)
        return _write_archive(stage_root, output_path, stage_root.parent)


def create_backend_archive(
    output_path: Path,
    backend: str,
    package_version: str | None = None,
) -> Path:
    """Create a clean archive that exposes only one backend route."""

    if backend not in SUPPORTED_BACKENDS:
        choices = ", ".join(SUPPORTED_BACKENDS)
        raise ValueError(f"unsupported backend {backend!r}, expected one of: {choices}")
    if output_path.exists():
        raise FileExistsError(f"submission archive already exists: {output_path}")
    repository_root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory(prefix=f"cannbench-{backend}-") as temporary_directory:
        stage_root = Path(temporary_directory) / f"cannbench-{backend}"
        stage_root.mkdir(parents=True)
        _copy_submission_files(repository_root, stage_root)
        for candidate in SUPPORTED_BACKENDS:
            if candidate != backend:
                # ``_copy_submission_files`` normalizes the local ``kernel``
                # package to ``cann_bench`` before backend pruning.  Prune
                # from the canonical submission package so a backend archive
                # cannot accidentally include unrelated implementations.
                shutil.rmtree(
                    stage_root / SUBMISSION_PACKAGE / candidate,
                    ignore_errors=True,
                )
        _write_backend_entrypoint(stage_root / SUBMISSION_PACKAGE / "__init__.py", backend)
        _set_package_version(stage_root, package_version)
        return _write_archive(stage_root, output_path, stage_root.parent)


def create_snapshot_archive(
    source_path: Path,
    output_path: Path,
    package_version: str | None = None,
) -> Path:
    """Create a direct-root archive from a completed RSI snapshot."""

    source_path = source_path.resolve(strict=True)
    if output_path.exists():
        raise FileExistsError(f"submission archive already exists: {output_path}")
    with tempfile.TemporaryDirectory(prefix="cannbench-snapshot-") as temporary_directory:
        stage_root = Path(temporary_directory) / "submission"
        shutil.copytree(source_path, stage_root, ignore=_IGNORE)
        for path in stage_root.rglob("IMPLEMENTATION.md"):
            path.unlink()
        _normalize_submission_layout(stage_root)
        _set_package_version(stage_root, package_version)
        return _write_archive(stage_root, output_path, stage_root)


def main() -> None:
    """Parse the output path and create the submission archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source",
        type=Path,
        help="build from an RSI snapshot instead of the repository submission template",
    )
    parser.add_argument(
        "--backend",
        choices=("all", "ascendc", "tilelang", "triton"),
        default="all",
        help="submission route to package, default is all repository backends",
    )
    parser.add_argument(
        "--package-version",
        help="override the wheel version, for example 1.0.2+triton.a3d0ff3",
    )
    arguments = parser.parse_args()
    if arguments.source is not None and arguments.backend != "all":
        parser.error("--source cannot be combined with --backend")
    if arguments.source is None and arguments.backend != "all":
        archive = create_backend_archive(
            arguments.output,
            arguments.backend,
            arguments.package_version,
        )
    elif arguments.source is None:
        archive = create_submission_archive(arguments.output, arguments.package_version)
    else:
        archive = create_snapshot_archive(
            arguments.source,
            arguments.output,
            arguments.package_version,
        )
    print(archive)


if __name__ == "__main__":
    main()

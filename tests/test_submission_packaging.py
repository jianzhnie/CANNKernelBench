"""Regression tests for the local-to-platform submission package conversion."""

from __future__ import annotations

import warnings
import zipfile
from pathlib import Path

import pytest

from tools.packaging.build_submission_archive import create_backend_archive
from tools.packaging.submit_platform import (
    validate_archive,
    validate_operator_signatures,
)


def test_backend_archive_uses_cann_bench_platform_package(tmp_path: Path) -> None:
    """Keep the local ``kernel`` package separate from the platform package."""

    archive_path = create_backend_archive(
        tmp_path / "triton.zip",
        "triton",
        "1.0.2+test",
    )
    validate_archive(archive_path)

    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        setup_path = next(name for name in names if name.endswith("/setup.py"))
        build_path = next(name for name in names if name.endswith("/build.sh"))
        setup = archive.read(setup_path).decode("utf-8")
        build = archive.read(build_path).decode("utf-8")

    assert any(name.endswith("/cann_bench/__init__.py") for name in names)
    assert not any("/kernel/" in name for name in names)
    assert not any(name.endswith("/pyproject.toml") for name in names)
    assert not any("/cann_bench/ascendc/" in name for name in names)
    assert not any("/cann_bench/tilelang/" in name for name in names)
    assert 'name="cann_bench"' in setup
    assert 'version="1.0.2+test"' in setup
    assert "cann_bench*.whl" in build


def test_signature_preflight_accepts_keyword_only_schema_arguments(tmp_path: Path) -> None:
    """Match the ``*`` marker and keyword-only parameters in proto schemas."""

    archive_path = create_backend_archive(
        tmp_path / "triton-quant-matmul.zip",
        "triton",
        "1.0.2+test",
    )
    validate_operator_signatures(
        archive_path,
        ["quant_matmul"],
        Path(__file__).parents[1] / "tasks",
    )


def test_archive_validation_rejects_backslash_traversal(tmp_path: Path) -> None:
    """Treat Windows separators as path separators during ZIP validation."""

    archive_path = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("build.sh", "#!/bin/sh\n")
        archive.writestr("setup.py", "")
        archive.writestr("cann_bench/__init__.py", "")
        archive.writestr("..\\escape.py", "")

    with pytest.raises(ValueError, match="unsafe path"):
        validate_archive(archive_path)


def test_archive_validation_rejects_duplicate_names(tmp_path: Path) -> None:
    """Do not allow duplicate ZIP entries that could overwrite each other."""

    archive_path = tmp_path / "duplicate.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("build.sh", "#!/bin/sh\n")
        archive.writestr("setup.py", "")
        archive.writestr("cann_bench/__init__.py", "")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            archive.writestr("build.sh", "different\n")

    with pytest.raises(ValueError, match="duplicate file names"):
        validate_archive(archive_path)

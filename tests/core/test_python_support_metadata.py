from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytestmark = [pytest.mark.ci, pytest.mark.core]

ROOT = Path(__file__).resolve().parents[2]


def test_package_metadata_matches_the_supported_interpreter_matrix() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]

    assert metadata["requires-python"] == ">=3.11"
    classifiers = set(metadata["classifiers"])
    for minor in ("3.11", "3.12", "3.13", "3.14"):
        assert f"Programming Language :: Python :: {minor}" in classifiers


def test_source_release_version_matches_release_notes() -> None:
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    source_version = metadata["version"]
    release_notes = (ROOT / "docs" / f"release_{source_version}.md").read_text(
        encoding="utf-8"
    )
    assert f"# Kogwistar {source_version}" in release_notes


def test_runtime_support_documents_latest_published_release() -> None:
    support_doc = (ROOT / "docs" / "python-runtime-support.md").read_text(
        encoding="utf-8"
    )
    latest_published_version = "0.7.2"
    assert f"PyPI `kogwistar=={latest_published_version}`" in support_doc
    assert f"Kogwistar {latest_published_version} was published" in support_doc

    worklist = (
        ROOT
        / "kogwistar"
        / "docs"
        / "ADR-022-dual-language-capability-worklist.md"
    ).read_text(encoding="utf-8")
    item_ids = (
        "FW-17-03B",
        "FW-17-04B-DOCS",
        "FW-17-02B-METADATA",
        "FW-17-02B-DOCS",
    )
    for item_id in item_ids:
        row = next(
            line for line in worklist.splitlines() if line.startswith(f"| {item_id} |")
        )
        assert latest_published_version in row, (
            f"{item_id} must reference latest published version "
            f"{latest_published_version}"
        )

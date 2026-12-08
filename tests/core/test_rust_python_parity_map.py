from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


pytestmark = [pytest.mark.ci, pytest.mark.core]
ROOT = Path(__file__).resolve().parents[2]


def _mapper():
    sys.path.insert(0, str(ROOT / "scripts"))
    return importlib.import_module("rust_python_parity_map")


def test_unique_same_domain_symbol_is_mapped() -> None:
    mapper = _mapper()
    rust = mapper.RustSymbol(
        "rust/crates/kogwistar-agent/src/context.rs",
        "stable_fingerprint",
        "function",
        0,
        "ContextSnapshot",
    )
    python = {
        "stable_fingerprint": [
            mapper.PythonSymbol(
                "kogwistar/agent/context.py",
                "ContextSnapshot.stable_fingerprint",
                "method",
            )
        ]
    }

    mapper.map_symbols([rust], python)

    assert rust.python_target == (
        "kogwistar/agent/context.py#ContextSnapshot.stable_fingerprint"
    )


def test_ambiguous_or_cross_domain_symbols_are_not_mapped() -> None:
    mapper = _mapper()
    rust = mapper.RustSymbol(
        "rust/crates/kogwistar-store-pglite/src/auth.rs",
        "ensure_schema",
        "function",
        0,
        "PgliteAuthStore",
    )
    python = {
        "ensure_schema": [
            mapper.PythonSymbol(
                "kogwistar/engine_core/postgres_backend.py",
                "PgVectorBackend.ensure_schema",
                "method",
            )
        ]
    }

    mapper.map_symbols([rust], python)

    assert rust.python_target is None


def test_annotation_preserves_indentation_and_uses_includable_file_comment() -> None:
    mapper = _mapper()
    symbol = mapper.RustSymbol(
        "rust/crates/kogwistar-agent/src/context.rs",
        "stable_fingerprint",
        "function",
        1,
        "ContextSnapshot",
        python_path="kogwistar/agent/context.py",
        python_symbol="ContextSnapshot.stable_fingerprint",
    )

    result = mapper.annotated_lines(
        ["impl ContextSnapshot {", "    pub fn stable_fingerprint(&self) {", "}"],
        [symbol],
    )

    assert result[0].startswith("// PYTHON_PARITY_NOTE_V1:")
    assert result[2].startswith("    /// PYTHON_PARITY_NOTE_V1:")
    assert result[3] == "    pub fn stable_fingerprint(&self) {"

"""ADR-022 conformance: portable where-DSL and the scoped-where backend hook.

The portable denominator grammar is chromadb's strict clause form: every
clause carries exactly one top-level key, and logical operators hold lists of
such clauses. Multi-key caller filters are a convenience form that
``compose_namespace_where`` wraps before any backend sees them, and each
backend's ``normalize_scoped_where`` hook produces the shape its real
validator accepts:

- Chroma: ``chromadb.api.types.validate_where`` (single-operator grammar).
- In-memory: ``_matches_where_python`` round-trip.
- PostgreSQL: ``where_jsonb`` SQLAlchemy translation (compile smoke).

Rust stores scope natively (``graph_scope_pairs`` and ``query_where(namespace,
filter)`` take namespace as a first-class parameter), so they need no hook;
the existing Rust store tests are the Rust-side evidence (ADR-022 decision 4).
"""

from __future__ import annotations

from typing import cast

import pytest

from kogwistar.engine_core.chroma_backend import AsyncChromaBackend, ChromaBackend
from kogwistar.engine_core.in_memory_backend import (
    InMemoryBackend,
    _matches_where_python,
)
from kogwistar.engine_core.postgres_backend import (
    Json,
    PgVectorBackend,
    where_jsonb,
)
from kogwistar.engine_core.subsystems.read import ReadSubsystem
from kogwistar.engine_core.where_filter import (
    WhereFilterBackend,
    require_where_filter_protocol,
)

pytestmark = pytest.mark.core


def test_where_filter_protocol_is_runtime_checkable() -> None:
    class _Compliant:
        def normalize_scoped_where(self, where, namespace):
            return where

    class _Hookless:
        pass

    assert isinstance(_Compliant(), WhereFilterBackend)
    assert not isinstance(_Hookless(), WhereFilterBackend)


def test_core_backends_implement_where_filter_protocol() -> None:
    for backend_class in (
        ChromaBackend,
        AsyncChromaBackend,
        InMemoryBackend,
        PgVectorBackend,
    ):
        assert isinstance(backend_class, WhereFilterBackend)
        require_where_filter_protocol(backend_class)


def test_require_where_filter_protocol_fails_closed_without_hook() -> None:
    class _Hookless:
        pass

    with pytest.raises(TypeError, match="normalize_scoped_where"):
        require_where_filter_protocol(_Hookless())


def test_chroma_normalize_scoped_where_passes_chroma_validation() -> None:
    types_module = pytest.importorskip("chromadb.api.types")
    validate_where = types_module.validate_where

    class _Collection:
        pass

    backend = ChromaBackend(
        node_index_collection=_Collection(),  # type: ignore[arg-type]
        node_collection=_Collection(),  # type: ignore[arg-type]
        edge_collection=_Collection(),  # type: ignore[arg-type]
        edge_endpoints_collection=_Collection(),  # type: ignore[arg-type]
        document_collection=_Collection(),  # type: ignore[arg-type]
        domain_collection=_Collection(),  # type: ignore[arg-type]
        node_docs_collection=_Collection(),  # type: ignore[arg-type]
        node_refs_collection=_Collection(),  # type: ignore[arg-type]
        edge_refs_collection=_Collection(),  # type: ignore[arg-type]
    )
    scoped = backend.normalize_scoped_where(
        {
            "workspace_id": "rmp-python",
            "conversation_lane": "background",
            "artifact_kind": "candidate_link",
        },
        "ws:conv:bg",
    )

    # The 0.8.12 regression shape: a multi-key caller filter inside the
    # namespace-scope wrapper must reach chromadb as single-key clauses.
    assert scoped == {
        "$and": [
            {"workspace_id": "rmp-python"},
            {"conversation_lane": "background"},
            {"artifact_kind": "candidate_link"},
            {"namespace": "ws:conv:bg"},
        ]
    }
    validate_where(scoped)

    assert backend.normalize_scoped_where(None, "default") is None


def test_in_memory_normalize_scoped_where_round_trips() -> None:
    backend = InMemoryBackend(engine=None)  # type: ignore[arg-type]
    scoped = backend.normalize_scoped_where(
        {"graph_space": "curated_kg"}, "ws:demo:g:curated_kg"
    )

    assert scoped == {
        "$and": [{"graph_space": "curated_kg"}, {"namespace": "ws:demo:g:curated_kg"}]
    }
    assert (
        _matches_where_python(
            {"graph_space": "curated_kg", "namespace": "ws:demo:g:curated_kg"}, scoped
        )
        is True
    )
    assert (
        _matches_where_python(
            {"graph_space": "curated_kg", "namespace": "ws:other:g:source"}, scoped
        )
        is False
    )


def test_postgres_composed_where_compiles_through_sqlalchemy() -> None:
    sa = pytest.importorskip("sqlalchemy")
    from sqlalchemy.dialects import postgresql

    # The PostgreSQL hook is pure composition (identity beyond namespace
    # scoping), so it conforms without a database connection.
    backend = PgVectorBackend.__new__(PgVectorBackend)
    scoped = backend.normalize_scoped_where(
        {"graph_space": "curated_kg"}, "ws:demo:g:curated_kg"
    )
    assert scoped == {
        "$and": [{"graph_space": "curated_kg"}, {"namespace": "ws:demo:g:curated_kg"}]
    }

    expression = where_jsonb(sa.column("metadata"), cast(Json, scoped))
    compiled = str(
        expression.compile(
            dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    assert "namespace" in compiled
    assert "graph_space" in compiled


def test_read_subsystem_delegates_scoped_where_to_backend_hook() -> None:
    calls: list[tuple[object, object]] = []

    class _HookBackend:
        def normalize_scoped_where(self, where, namespace):
            calls.append((where, namespace))
            return {"$and": [{"hooked": True}, {"namespace": namespace}]}

    reader = ReadSubsystem.__new__(ReadSubsystem)
    reader._e = type(
        "_Engine", (), {"namespace": "ws:demo:g:curated_kg", "backend": _HookBackend()}
    )()  # type: ignore[attr-defined]

    result = reader._scoped_where({"graph_space": "curated_kg"})

    assert result == {
        "$and": [{"hooked": True}, {"namespace": "ws:demo:g:curated_kg"}]
    }
    assert calls == [({"graph_space": "curated_kg"}, "ws:demo:g:curated_kg")]


def test_read_subsystem_falls_back_to_composition_without_hook() -> None:
    class _HooklessBackend:
        pass

    reader = ReadSubsystem.__new__(ReadSubsystem)
    reader._e = type(
        "_Engine",
        (),
        {"namespace": "ws:demo:g:curated_kg", "backend": _HooklessBackend()},
    )()  # type: ignore[attr-defined]
    assert reader._scoped_where({"graph_space": "curated_kg"}) == {
        "$and": [{"graph_space": "curated_kg"}, {"namespace": "ws:demo:g:curated_kg"}]
    }

    # Legacy fakes may not expose a backend attribute at all.
    reader._e = type(
        "_Engine", (), {"namespace": "ws:demo:g:curated_kg"}
    )()  # type: ignore[attr-defined]
    assert reader._scoped_where(None) == {"namespace": "ws:demo:g:curated_kg"}

"""Portable where-DSL contract for storage backends (ADR-022).

The portable denominator grammar is chromadb's strict clause form: every
clause carries exactly one top-level key, and logical operators (``$and`` /
``$or``) hold lists of such clauses. Multi-key input dicts are a convenience
form: :func:`compose_namespace_where` wraps them before any backend sees
them, and each backend's ``normalize_scoped_where`` hook produces the shape
its real validator accepts (Chroma's ``validate_where``, the in-memory
evaluator, or the PostgreSQL JSONB translation).

The contract used to live only in a PostgreSQL module docstring; the 0.8.12
regression (a multi-key caller filter nested inside the namespace-scope
wrapper crashing every Chroma read) proved the cost of an implicit contract.
See ``docs/ADR-022-portable-where-dsl-and-scoped-read-protocol.md``.

Rust stores do not participate: ``graph_scope_pairs`` and the Chroma store's
``query_where(namespace, filter)`` take namespace as a first-class parameter,
so they already exceed this protocol and need no hook.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from ..json_types import JsonValue

# The namespace that keeps the pre-scoping, workspace-global read behaviour.
# ``legacy_default`` in ``graph_filter_sql_with_exclusions``
# (rust/crates/kogwistar-store-sql/src/graph.rs) only widens this one namespace;
# every named namespace is a strict isolation boundary.
_LEGACY_UNSCOPED_NAMESPACE = "default"

WhereFilter = dict[str, JsonValue] | None
"""Caller-supplied metadata filter, or ``None`` for an unfiltered read."""


def compose_namespace_where(where: WhereFilter, namespace: object) -> WhereFilter:
    """Return ``where`` constrained to ``namespace`` for Python-backend reads.

    The Rust-selected projection read always isolates by namespace because
    ``graph_scope_pairs`` / ``graph_scope_identity_predicate`` in
    ``rust/crates/kogwistar-store-sql/src/graph.rs`` emit a namespace equality
    pair for every scan. The Python backends (in-memory, Chroma, PostgreSQL)
    have no namespace column, so the same isolation has to travel as a metadata
    equality filter. ``WriteSubsystem._attach_graph_namespace`` guarantees every
    node/edge projection row carries ``metadata["namespace"]``, which makes that
    filter exact rather than best-effort.

    A caller that already pins ``namespace`` keeps its explicit choice, and the
    legacy ``default`` namespace stays unfiltered so pre-scoping deployments keep
    seeing the rows they see today.
    """

    if not isinstance(namespace, str) or not namespace:
        return where
    if namespace == _LEGACY_UNSCOPED_NAMESPACE:
        return where
    if where is None:
        return {"namespace": namespace}
    if not isinstance(where, dict):
        return where
    clauses = where.get("$and")
    if "$and" in where:
        if not isinstance(clauses, list):
            return where
        if any(
            isinstance(clause, Mapping) and "namespace" in clause for clause in clauses
        ):
            return where
        return {"$and": [*clauses, {"namespace": namespace}]}
    if "namespace" in where:
        return where
    return {"$and": [dict(where), {"namespace": namespace}]}


@runtime_checkable
class WhereFilterBackend(Protocol):
    """Storage-backend contract for namespace-scoped projection reads.

    ``normalize_scoped_where`` is the backend's composition hook: given the
    caller filter and the ambient namespace, it returns the filter shape that
    backend's real validator accepts. Chroma implements it with the promoted
    single-operator normalizer; PostgreSQL and the in-memory backend return the
    portable composition unchanged because their evaluators already accept it.
    Future backends must implement it — the conformance suite in
    ``tests/core/test_where_filter_protocol.py`` type-checks each core backend
    against its real validator, and ``require_where_filter_protocol`` fails
    closed for backend authors wiring their own factories.
    """

    def normalize_scoped_where(
        self, where: WhereFilter, namespace: object
    ) -> WhereFilter: ...


def require_where_filter_protocol(backend: object) -> None:
    """Fail closed if a backend does not implement the scoped-where hook.

    Follows the ``require_acl_protocols`` convention: backend factories and
    conformance cells call this instead of hoping the hook exists.
    """
    if not isinstance(backend, WhereFilterBackend):
        raise TypeError(
            "storage backend does not implement WhereFilterBackend."
            "normalize_scoped_where: " + type(backend).__name__
        )


__all__ = [
    "WhereFilter",
    "WhereFilterBackend",
    "compose_namespace_where",
    "require_where_filter_protocol",
]

"""Volatile in-memory backend used for local demos, tutorials, and tests.

This backend is intentionally small but not simplistic:
- it exposes the same collection verbs as the engine backend contract
- it supports Chroma-style `where` expressions, including:
  - single-field dicts like `{"doc_id": "X"}`
  - logical operators `{"$and": [...]}` and `{"$or": [...]}`
  - comparison operators `{"$in"}`, `{"$ne"}`, `{"$gt"}`, `{"$gte"}`, `{"$lt"}`, `{"$lte"}`
- it returns Chroma-shaped `get()` and `query()` payloads
- it uses an in-memory metastore that mirrors the EngineSQLite contract,
  so engine/runtime code still exercises the same meta-store API without disk I/O

Usage:

```python
from kogwistar.engine_core.in_memory_backend import build_in_memory_backend

engine = GraphKnowledgeEngine(
    persist_directory=str(tmp_path / "conv"),
    kg_graph_type="conversation",
    embedding_function=ConstantEmbeddingFunction(dim=384),
    backend_factory=build_in_memory_backend,
)
```

The same pattern can be parameterized in pytest fixtures so a test can opt into:
- in-memory backend + deterministic embeddings for CI
- real backend + real/provider embeddings for fuller coverage
"""

from __future__ import annotations

import copy
import inspect
import json
import math
from collections.abc import Awaitable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, TypeGuard, cast

from kogwistar.engine_core.embedding_profile import EmbeddingStorageState
from kogwistar.engine_core.canonical_events import canonical_revision_job_payload
from kogwistar.engine_core.where_filter import compose_namespace_where
from kogwistar.engine_core.in_memory_meta import InMemoryMetaStore
from kogwistar.engine_core.models import Edge, Node
from kogwistar.implementation_selection import assert_transaction_entry_allowed
from kogwistar.engine_core.storage_backend import (
    NoopUnitOfWork,
    TwoStageProjectionCapability,
)
from kogwistar.json_types import JsonObject, JsonValue

if TYPE_CHECKING:
    from kogwistar.engine_core.engine import GraphKnowledgeEngine

def _is_operator_dict(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict) and all(isinstance(k, str) for k in value) and any(
        isinstance(k, str) and k.startswith("$") for k in value.keys()
    )


def _safe_cmp(left: object, right: object, op: str) -> bool:
    try:
        if op == "$eq":
            return left == right
        if op == "$ne":
            return left != right
        if op in {"$gt", "$gte", "$lt", "$lte"}:
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                return {
                    "$gt": left > right,
                    "$gte": left >= right,
                    "$lt": left < right,
                    "$lte": left <= right,
                }[op]
            if isinstance(left, str) and isinstance(right, str):
                return {
                    "$gt": left > right,
                    "$gte": left >= right,
                    "$lt": left < right,
                    "$lte": left <= right,
                }[op]
            return False
    except Exception:
        return False
    return False


def _contains_any(left: object, expected: object) -> bool:
    if isinstance(left, (list, tuple, set, frozenset)):
        if isinstance(expected, (list, tuple, set, frozenset)):
            return any(item in expected for item in left)
        return expected in left
    if isinstance(expected, (list, tuple, set, frozenset)):
        return left in expected
    return left == expected


_MISSING = object()


def _where_clauses(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise TypeError("logical where clauses must be a list of mappings")
    return cast(list[dict[str, object]], value)


def _object_int(value: object, *, default: int = 0) -> int:
    if value is None:
        return default
    if isinstance(value, (bool, int, float, str)):
        return int(value)
    raise TypeError("expected an integer-compatible scalar")


def _matches_field(value: object, condition: object) -> bool:
    if value is _MISSING:
        return False
    if _is_operator_dict(condition):
        for op, expected in condition.items():
            if op == "$in":
                if isinstance(expected, (list, tuple, set, frozenset)):
                    if isinstance(value, (list, tuple, set, frozenset)):
                        if not any(item in expected for item in value):
                            return False
                    elif value not in expected:
                        return False
                else:
                    if isinstance(value, (list, tuple, set, frozenset)):
                        if expected not in value:
                            return False
                    elif value != expected:
                        return False
            elif op == "$nin":
                if isinstance(expected, (list, tuple, set, frozenset)):
                    if isinstance(value, (list, tuple, set, frozenset)):
                        if any(item in expected for item in value):
                            return False
                    elif value in expected:
                        return False
                else:
                    if isinstance(value, (list, tuple, set, frozenset)):
                        if expected in value:
                            return False
                    elif value == expected:
                        return False
            elif op == "$contains":
                if isinstance(value, str):
                    if str(expected) not in value:
                        return False
                elif isinstance(value, (list, tuple, set, frozenset)):
                    if expected not in value:
                        return False
                else:
                    return False
            elif op in {"$eq", "$ne", "$gt", "$gte", "$lt", "$lte"}:
                if not _safe_cmp(value, expected, op):
                    return False
            else:
                raise ValueError(f"Unsupported where operator: {op!r}")
        return True

    return value == condition


def _matches_where_python(
    metadata: dict[str, object], where: dict[str, object] | None
) -> bool:
    if not where:
        return True
    if not isinstance(where, dict):
        raise TypeError(f"where must be a dict or None, got {type(where)!r}")

    # Chroma-style logic keys are explicit; plain field keys are combined with AND.
    for key, condition in where.items():
        if key == "$and":
            clauses = _where_clauses(condition or [])
            if not all(_matches_where_python(metadata, clause) for clause in clauses):
                return False
            continue
        if key == "$or":
            clauses = _where_clauses(condition or [])
            if not any(_matches_where_python(metadata, clause) for clause in clauses):
                return False
            continue

        if key not in metadata and _is_operator_dict(condition):
            # still let the operator logic decide against a missing field
            if not _matches_field(_MISSING, condition):
                return False
            continue

        if not _matches_field(metadata.get(key), condition):
            return False
    return True


def _matches_where(
    metadata: dict[str, object], where: dict[str, object] | None
) -> bool:
    """Evaluate `where` through selected contract owner without API change."""
    from kogwistar._rust_bridge import (
        contract_implementation_mode,
        contract_metadata_filter_matches,
        metadata_filter_json_contract_compatible,
    )

    mode = contract_implementation_mode()
    native_compatible = metadata_filter_json_contract_compatible(
        metadata
    ) and metadata_filter_json_contract_compatible(where)
    if mode == "rust" and native_compatible:
        return contract_metadata_filter_matches(
            metadata=cast(JsonObject, metadata), where=cast(JsonValue, where)
        )

    # The native boundary is canonical JSON. Keep legacy support for Python-only
    # values (tuple/set/non-finite float/non-string keys) rather than silently
    # changing their `_matches_where` behavior during contract cutover.
    python_value = _matches_where_python(metadata, where)
    if not native_compatible:
        return python_value
    return contract_metadata_filter_matches(
        metadata=cast(JsonObject, metadata),
        where=cast(JsonValue, where),
        python_value=python_value,
    )


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        return -1.0
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(a) * float(a) for a in left))
    right_norm = math.sqrt(sum(float(b) * float(b) for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return -1.0
    return dot / (left_norm * right_norm)


def _as_list(value: object) -> list[object]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


@dataclass
class _StoredRow:
    id: str
    document: str
    metadata: dict[str, object] = field(default_factory=dict)
    embedding: list[float] | None = None


class _InMemoryCollection:
    def __init__(self, *, name: str, backend: InMemoryBackend) -> None:
        self.name = name
        self._backend = backend
        self._rows: dict[str, _StoredRow] = {}
        self._order: list[str] = []

    def _clone_row(self, row: _StoredRow) -> _StoredRow:
        return _StoredRow(
            id=row.id,
            document=row.document,
            metadata=copy.deepcopy(row.metadata),
            embedding=list(row.embedding) if row.embedding is not None else None,
        )

    def _ensure_order(self, row_id: str) -> None:
        if row_id not in self._order:
            self._order.append(row_id)

    def count(self) -> int:
        return len(self._rows)

    def _store(
        self,
        *,
        ids: Sequence[str],
        documents: Sequence[str] | None = None,
        metadatas: Sequence[dict[str, object]] | None = None,
        embeddings: Sequence[Sequence[float]] | None = None,
        replace: bool = False,
    ) -> None:
        ids_list = [str(i) for i in ids]
        docs_list = list(documents or [])
        metas_list = list(metadatas or [])
        embs_list = list(embeddings or [])

        if docs_list and len(docs_list) != len(ids_list):
            raise ValueError("documents length must match ids length")
        if metas_list and len(metas_list) != len(ids_list):
            raise ValueError("metadatas length must match ids length")
        if embs_list and len(embs_list) != len(ids_list):
            raise ValueError("embeddings length must match ids length")

        for index, row_id in enumerate(ids_list):
            existing = self._rows.get(row_id)
            if existing is None:
                existing = _StoredRow(id=row_id, document="", metadata={})
            if replace and row_id in self._rows:
                existing = _StoredRow(id=row_id, document="", metadata={})

            document = docs_list[index] if index < len(docs_list) else existing.document
            metadata = (
                copy.deepcopy(metas_list[index])
                if index < len(metas_list)
                else copy.deepcopy(existing.metadata)
            )
            embedding = (
                list(embs_list[index])
                if index < len(embs_list) and embs_list[index] is not None
                else existing.embedding
            )

            self._rows[row_id] = _StoredRow(
                id=row_id,
                document=str(document) if document is not None else "",
                metadata=dict(metadata or {}),
                embedding=list(embedding) if embedding is not None else None,
            )
            self._ensure_order(row_id)

    def add(
        self,
        *,
        ids: Sequence[str],
        documents: Sequence[str] | None = None,
        metadatas: Sequence[dict[str, object]] | None = None,
        embeddings: Sequence[Sequence[float]] | None = None,
        **_: object,
    ) -> None:
        assert_transaction_entry_allowed()
        self._store(
            ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings
        )

    def upsert(
        self,
        *,
        ids: Sequence[str],
        documents: Sequence[str] | None = None,
        metadatas: Sequence[dict[str, object]] | None = None,
        embeddings: Sequence[Sequence[float]] | None = None,
        **_: object,
    ) -> None:
        self.add(
            ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings
        )

    def update(
        self,
        *,
        ids: Sequence[str],
        documents: Sequence[str | None] | None = None,
        metadatas: Sequence[dict[str, object]] | None = None,
        embeddings: Sequence[Sequence[float]] | None = None,
        **_: object,
    ) -> None:
        assert_transaction_entry_allowed()
        ids_list = [str(i) for i in ids]
        docs_list = list(documents or [])
        metas_list = list(metadatas or [])
        embs_list = list(embeddings or [])

        for index, row_id in enumerate(ids_list):
            row = self._rows.get(row_id)
            if row is None:
                row = _StoredRow(id=row_id, document="", metadata={})
                self._rows[row_id] = row
                self._ensure_order(row_id)

            if index < len(docs_list) and docs_list[index] is not None:
                row.document = str(docs_list[index])
            if index < len(metas_list) and metas_list[index] is not None:
                row.metadata.update(copy.deepcopy(metas_list[index]))
            if index < len(embs_list) and embs_list[index] is not None:
                row.embedding = list(embs_list[index])

    def clear_embeddings(self, ids: Sequence[str]) -> None:
        """Clear derived vectors for a new staged canonical revision."""
        assert_transaction_entry_allowed()
        for row_id in [str(i) for i in ids]:
            row = self._rows.get(row_id)
            if row is not None:
                row.embedding = None

    def _select_rows(
        self,
        *,
        ids: Sequence[str] | None = None,
        where: dict[str, object] | None = None,
        limit: int | None = None,
    ) -> list[_StoredRow]:
        if ids is not None:
            id_order = [str(i) for i in ids]
            rows = [self._rows[i] for i in id_order if i in self._rows]
        else:
            rows = [self._rows[i] for i in self._order if i in self._rows]
        filtered = [row for row in rows if _matches_where(row.metadata, where)]
        if limit is not None:
            filtered = filtered[: max(int(limit), 0)]
        return [self._clone_row(row) for row in filtered]

    def _format_get(
        self,
        rows: list[_StoredRow],
        *,
        include: Sequence[str] | None = None,
    ) -> dict[str, object]:
        include_set = set(include or ["documents", "metadatas", "embeddings"])
        out: dict[str, object] = {"ids": [row.id for row in rows]}
        out["documents"] = [row.document for row in rows]
        out["metadatas"] = [copy.deepcopy(row.metadata) for row in rows]
        out["embeddings"] = [
            list(row.embedding) if row.embedding is not None else None for row in rows
        ]
        if "distances" in include_set:
            out["distances"] = [0.0 for _ in rows]
        return out

    def get(
        self,
        *,
        ids: Sequence[str] | None = None,
        where: dict[str, object] | None = None,
        include: Sequence[str] | None = None,
        limit: int | None = 200,
        **_: object,
    ) -> dict[str, object]:
        rows = self._select_rows(ids=ids, where=where, limit=limit)
        return self._format_get(rows, include=include)

    def query(
        self,
        *,
        query_embeddings: Sequence[Sequence[float]] | None = None,
        query_texts: Sequence[str] | None = None,
        n_results: int = 10,
        where: dict[str, object] | None = None,
        include: Sequence[str] | None = None,
        **_: object,
    ) -> dict[str, object]:
        include_set = set(include or ["documents", "metadatas", "embeddings"])
        if query_embeddings is None and query_texts is not None:
            query_embeddings = self._backend.embed(query_texts)
        query_embeddings = list(query_embeddings or [])
        rows = self._select_rows(where=where, limit=None)

        if not query_embeddings:
            batch_rows = rows[: max(int(n_results), 0)]
            nested = self._format_get(batch_rows, include=include)
            out = {k: [v] if k in {"ids", "documents", "metadatas", "embeddings"} else v for k, v in nested.items()}
            out["ids"] = [nested["ids"]]
            out["documents"] = [nested["documents"]]
            out["metadatas"] = [nested["metadatas"]]
            out["embeddings"] = [nested["embeddings"]]
            out["distances"] = [[0.0 for _ in batch_rows]]
            return out

        ids_batches: list[list[str]] = []
        docs_batches: list[list[str]] = []
        metas_batches: list[list[dict[str, object]]] = []
        embs_batches: list[list[list[float] | None]] = []
        dist_batches: list[list[float]] = []

        for q_emb in query_embeddings:
            ranked: list[tuple[float, _StoredRow]] = []
            for row in rows:
                if (
                    not bool(_.get("include_tombstoned", False))
                    and str(row.metadata.get("lifecycle_status") or "active")
                    == "tombstoned"
                ):
                    continue
                if row.embedding is None:
                    # Pending staged rows are metadata/ID-visible, never semantic hits.
                    continue
                score = _cosine_similarity(q_emb, row.embedding)
                ranked.append((score, row))
            ranked.sort(key=lambda pair: pair[0], reverse=True)
            picked = [row for _, row in ranked[: max(int(n_results), 0)]]
            ids_batches.append([row.id for row in picked])
            docs_batches.append([row.document for row in picked])
            metas_batches.append([copy.deepcopy(row.metadata) for row in picked])
            embs_batches.append(
                [list(row.embedding) if row.embedding is not None else None for row in picked]
            )
            dist_batches.append(
                [1.0 - max(score, -1.0) for score, _ in ranked[: max(int(n_results), 0)]]
            )

        out: dict[str, object] = {"ids": ids_batches}
        out["documents"] = docs_batches
        out["metadatas"] = metas_batches
        out["embeddings"] = embs_batches
        out["distances"] = dist_batches
        if "documents" not in include_set:
            out["documents"] = docs_batches
        if "metadatas" not in include_set:
            out["metadatas"] = metas_batches
        if "embeddings" not in include_set:
            out["embeddings"] = embs_batches
        return out

    def delete(
        self,
        *,
        ids: Sequence[str] | None = None,
        where: dict[str, object] | None = None,
        **_: object,
    ) -> None:
        assert_transaction_entry_allowed()
        if ids is not None:
            for row_id in [str(i) for i in ids]:
                self._rows.pop(row_id, None)
            self._order = [row_id for row_id in self._order if row_id in self._rows]
            return
        if where:
            doomed = [row.id for row in self._select_rows(where=where, limit=None)]
            for row_id in doomed:
                self._rows.pop(row_id, None)
            self._order = [row_id for row_id in self._order if row_id in self._rows]


class InMemoryBackend:
    backend_kind = "memory"
    supports_historical_tombstone_query = True
    vector_distance_kind = "distance"

    def __init__(self, engine: GraphKnowledgeEngine) -> None:
        self._engine = engine
        self.unit_of_work = NoopUnitOfWork()
        self.node_index = _InMemoryCollection(name="node_index", backend=self)
        self.node = _InMemoryCollection(name="node", backend=self)
        self.edge = _InMemoryCollection(name="edge", backend=self)
        self.edge_endpoints = _InMemoryCollection(name="edge_endpoints", backend=self)
        self.document = _InMemoryCollection(name="document", backend=self)
        self.domain = _InMemoryCollection(name="domain", backend=self)
        self.node_docs = _InMemoryCollection(name="node_docs", backend=self)
        self.node_refs = _InMemoryCollection(name="node_refs", backend=self)
        self.edge_refs = _InMemoryCollection(name="edge_refs", backend=self)
        self.two_stage_projection_capability = TwoStageProjectionCapability(
            supports_two_stage=True,
            canonical_event_replay=True,
            canonical_read=True,
            stage1_strategy="none",
            stage2_semantic_projection=True,
            revision_gated_promotion=True,
            semantic_readiness_gate=True,
            delete_reconciliation=True,
            atomic_promotion="same_store",
            reason="in-memory staged vector row; volatile test arrangement",
        )
        self.two_stage_projection_adapter = _InMemoryTwoStageProjectionAdapter(self)
        self.async_two_stage_projection_adapter = AsyncInMemoryTwoStageProjectionAdapter(self)

    def normalize_scoped_where(
        self, where: dict[str, JsonValue] | None, namespace: object
    ) -> dict[str, JsonValue] | None:
        """ADR-022 hook: identity beyond namespace composition.

        ``_matches_where_python`` already accepts the composed canonical form
        (multi-key AND dicts and ``$and``/``$or`` clauses), so the portable
        composition passes through unchanged.
        """
        return compose_namespace_where(where, namespace)

    def embedding_storage_scope(self) -> str:
        """Identify this volatile backend instance for profile checks."""

        return f"memory:{id(self):x}"

    def inspect_embedding_storage(self) -> EmbeddingStorageState:
        vector_keys = (
            "node_index",
            "node",
            "edge",
            "edge_endpoints",
            "document",
            "domain",
            "node_docs",
        )
        counts = tuple(
            f"{key}={self._c(key).count()}" for key in vector_keys
        )
        return EmbeddingStorageState(
            backend_kind="memory",
            storage_scope=self.embedding_storage_scope(),
            persistent=False,
            vector_count=sum(self._c(key).count() for key in vector_keys),
            details=counts,
        )

    def _c(self, key: str) -> _InMemoryCollection:
        try:
            return getattr(self, key)
        except AttributeError as exc:
            raise KeyError(f"Unknown collection_key={key!r}") from exc

    def call(self, collection_key: str, method: str, **kwargs: object) -> object:
        coll = self._c(collection_key)
        fn = getattr(coll, method)
        return fn(**kwargs)

    def node_index_get(self, **kwargs: object) -> object:
        return self.call("node_index", "get", **kwargs)

    def node_index_query(self, **kwargs: object) -> object:
        return self.call("node_index", "query", **kwargs)

    def node_index_add(self, **kwargs: object) -> object:
        return self.call("node_index", "add", **kwargs)

    def node_index_upsert(self, **kwargs: object) -> object:
        return self.call("node_index", "upsert", **kwargs)

    def node_index_update(self, **kwargs: object) -> object:
        return self.call("node_index", "update", **kwargs)

    def node_index_delete(self, **kwargs: object) -> object:
        return self.call("node_index", "delete", **kwargs)

    def node_get(self, **kwargs: object) -> object:
        return self.call("node", "get", **kwargs)

    def node_query(self, **kwargs: object) -> object:
        return self.call("node", "query", **kwargs)

    def node_add(self, **kwargs: object) -> object:
        return self.call("node", "add", **kwargs)

    def node_upsert(self, **kwargs: object) -> object:
        return self.call("node", "upsert", **kwargs)

    def node_update(self, **kwargs: object) -> object:
        return self.call("node", "update", **kwargs)

    def node_clear_embeddings(self, **kwargs: object) -> object:
        return self.call("node", "clear_embeddings", **kwargs)

    def node_delete(self, **kwargs: object) -> object:
        return self.call("node", "delete", **kwargs)

    def edge_get(self, **kwargs: object) -> object:
        return self.call("edge", "get", **kwargs)

    def edge_query(self, **kwargs: object) -> object:
        return self.call("edge", "query", **kwargs)

    def edge_add(self, **kwargs: object) -> object:
        return self.call("edge", "add", **kwargs)

    def edge_upsert(self, **kwargs: object) -> object:
        return self.call("edge", "upsert", **kwargs)

    def edge_update(self, **kwargs: object) -> object:
        return self.call("edge", "update", **kwargs)

    def edge_clear_embeddings(self, **kwargs: object) -> object:
        return self.call("edge", "clear_embeddings", **kwargs)

    def edge_delete(self, **kwargs: object) -> object:
        return self.call("edge", "delete", **kwargs)

    def edge_endpoints_get(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "get", **kwargs)

    def edge_endpoints_query(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "query", **kwargs)

    def edge_endpoints_add(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "add", **kwargs)

    def edge_endpoints_upsert(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "upsert", **kwargs)

    def edge_endpoints_update(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "update", **kwargs)

    def edge_endpoints_delete(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "delete", **kwargs)

    def document_get(self, **kwargs: object) -> object:
        return self.call("document", "get", **kwargs)

    def document_query(self, **kwargs: object) -> object:
        return self.call("document", "query", **kwargs)

    def document_add(self, **kwargs: object) -> object:
        return self.call("document", "add", **kwargs)

    def document_upsert(self, **kwargs: object) -> object:
        return self.call("document", "upsert", **kwargs)

    def document_update(self, **kwargs: object) -> object:
        return self.call("document", "update", **kwargs)

    def document_delete(self, **kwargs: object) -> object:
        return self.call("document", "delete", **kwargs)

    def domain_get(self, **kwargs: object) -> object:
        return self.call("domain", "get", **kwargs)

    def domain_query(self, **kwargs: object) -> object:
        return self.call("domain", "query", **kwargs)

    def domain_add(self, **kwargs: object) -> object:
        return self.call("domain", "add", **kwargs)

    def domain_upsert(self, **kwargs: object) -> object:
        return self.call("domain", "upsert", **kwargs)

    def domain_update(self, **kwargs: object) -> object:
        return self.call("domain", "update", **kwargs)

    def domain_delete(self, **kwargs: object) -> object:
        return self.call("domain", "delete", **kwargs)

    def node_docs_get(self, **kwargs: object) -> object:
        return self.call("node_docs", "get", **kwargs)

    def node_docs_query(self, **kwargs: object) -> object:
        return self.call("node_docs", "query", **kwargs)

    def node_docs_add(self, **kwargs: object) -> object:
        return self.call("node_docs", "add", **kwargs)

    def node_docs_upsert(self, **kwargs: object) -> object:
        return self.call("node_docs", "upsert", **kwargs)

    def node_docs_update(self, **kwargs: object) -> object:
        return self.call("node_docs", "update", **kwargs)

    def node_docs_delete(self, **kwargs: object) -> object:
        return self.call("node_docs", "delete", **kwargs)

    def node_refs_get(self, **kwargs: object) -> object:
        return self.call("node_refs", "get", **kwargs)

    def node_refs_query(self, **kwargs: object) -> object:
        return self.call("node_refs", "query", **kwargs)

    def node_refs_add(self, **kwargs: object) -> object:
        return self.call("node_refs", "add", **kwargs)

    def node_refs_upsert(self, **kwargs: object) -> object:
        return self.call("node_refs", "upsert", **kwargs)

    def node_refs_update(self, **kwargs: object) -> object:
        return self.call("node_refs", "update", **kwargs)

    def node_refs_delete(self, **kwargs: object) -> object:
        return self.call("node_refs", "delete", **kwargs)

    def edge_refs_get(self, **kwargs: object) -> object:
        return self.call("edge_refs", "get", **kwargs)

    def edge_refs_query(self, **kwargs: object) -> object:
        return self.call("edge_refs", "query", **kwargs)

    def edge_refs_add(self, **kwargs: object) -> object:
        return self.call("edge_refs", "add", **kwargs)

    def edge_refs_upsert(self, **kwargs: object) -> object:
        return self.call("edge_refs", "upsert", **kwargs)

    def edge_refs_update(self, **kwargs: object) -> object:
        return self.call("edge_refs", "update", **kwargs)

    def edge_refs_delete(self, **kwargs: object) -> object:
        return self.call("edge_refs", "delete", **kwargs)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ef = getattr(self._engine, "_ef", None)
        if callable(ef):
            return [list(values) for values in cast(Sequence[Sequence[float]], ef(list(texts)))]
        return [[0.0] for _ in texts]


class _InMemoryTwoStageProjectionCommon:
    """Shared state and queue plumbing for sync and async adapters."""

    def __init__(self, backend: InMemoryBackend) -> None:
        self.backend = backend

    @property
    def engine(self) -> GraphKnowledgeEngine:
        return self.backend._engine

    def _enqueue(self, *, entity_kind: str, entity_id: str, op: str) -> None:
        indexing = getattr(self.engine, "indexing", None)
        if indexing is None:
            raise RuntimeError("in-memory two-stage adapter requires engine indexing")
        indexing.enqueue_index_job(
            entity_kind=entity_kind,
            entity_id=entity_id,
            index_kind="node_embedding",
            op=op,
            payload_json=indexing.canonical_revision_payload(
                entity_kind=entity_kind, entity_id=entity_id
            ),
        )

    def _canonical_revision_is_current(
        self,
        *,
        entity_kind: str,
        entity_id: str,
        expected_fingerprint: str | None = None,
        expected_document: str | None = None,
    ) -> bool:
        revision = self.engine.indexing.canonical_entity_revision(
            entity_kind=entity_kind,
            entity_id=entity_id,
            namespace=self.engine.namespace,
        )
        if revision is None or revision.state != "active":
            return False
        if expected_document is not None:
            if entity_kind == "node":
                entity: Node | Edge = Node.model_validate(revision.payload)
                current_document, _ = self.engine.write.node_doc_and_meta(entity)
            elif entity_kind == "edge":
                entity = Edge.model_validate(revision.payload)
                current_document = entity.model_dump_json(
                    field_mode="backend", exclude=["embedding"]
                )
            else:
                return False
            try:
                documents_match = json.loads(str(current_document)) == json.loads(
                    expected_document
                )
            except (TypeError, ValueError):
                documents_match = False
            if not documents_match:
                return False
        if expected_fingerprint is not None:
            fingerprint = json.loads(canonical_revision_job_payload(revision)).get(
                "source_fingerprint"
            )
            if str(fingerprint or "") != expected_fingerprint:
                return False
        return True

    def restore_stage1_from_canonical_event(
        self, *, entity_kind: str, entity_id: str
    ) -> bool:
        """Restore the volatile vectorless projection from canonical events."""
        with self.engine.metadata.transaction():
            return self._restore_stage1_from_canonical_event_locked(
                entity_kind=entity_kind, entity_id=entity_id
            )

    def _restore_stage1_from_canonical_event_locked(
        self, *, entity_kind: str, entity_id: str
    ) -> bool:
        revision = self.engine.indexing.canonical_entity_revision(
            entity_kind=entity_kind, entity_id=entity_id
        )
        if revision is None or revision.state != "active":
            return False
        if entity_kind == "node":
            entity: Node | Edge = Node.model_validate(revision.payload)
            document, metadata = self.engine.write.node_doc_and_meta(entity)
        elif entity_kind == "edge":
            entity = Edge.model_validate(revision.payload)
            document = entity.model_dump_json(
                field_mode="backend", exclude=["embedding"]
            )
            metadata = self.engine.write.enrich_edge_meta(entity)
        else:
            raise ValueError(f"unsupported two-stage entity kind: {entity_kind!r}")

        revision_payload = self.engine.indexing.canonical_revision_payload(
            entity_kind=entity_kind, entity_id=entity_id
        )
        revision_identity = json.loads(revision_payload)
        if int(revision_identity.get("canonical_revision") or 0) != int(
            revision.revision
        ):
            return False
        source_fingerprint = str(revision_identity.get("source_fingerprint") or "")

        current = getattr(self.backend, f"{entity_kind}_get")(
            ids=[entity_id], include=["documents", "embeddings"]
        )
        documents = current.get("documents") or []
        embeddings = current.get("embeddings") or []
        if (
            documents
            and documents[0] == str(document)
            and embeddings
            and embeddings[0] is not None
        ):
            return True
        getattr(self.backend, f"{entity_kind}_upsert")(
            ids=[entity_id],
            documents=[str(document)],
            metadatas=[dict(metadata or {})],
            embeddings=[None],
        )
        return source_fingerprint == str(
            json.loads(
                self.engine.indexing.canonical_revision_payload(
                    entity_kind=entity_kind, entity_id=entity_id
                )
            ).get("source_fingerprint")
            or ""
        )

    enqueue_embedding_job = _enqueue


class _InMemoryTwoStageProjectionAdapter(_InMemoryTwoStageProjectionCommon):
    """Synchronous volatile arrangement used by deterministic tests."""

    def add_node(self, node: Node, *, doc_id: str | None = None) -> None:
        if doc_id is not None:
            node.doc_id = doc_id
        doc, meta = self.engine.write.node_doc_and_meta(node)
        self.backend.node_clear_embeddings(ids=[node.safe_get_id()])
        self.backend.node_add(
            ids=[node.safe_get_id()],
            documents=[doc],
            metadatas=[meta],
            embeddings=[None],
        )

    def add_edge(self, edge: Edge, *, doc_id: str | None = None) -> None:
        if doc_id is not None:
            edge.doc_id = doc_id
        doc = edge.model_dump_json(field_mode="backend", exclude=["embedding"])
        meta = self.engine.write.enrich_edge_meta(edge)
        self.backend.edge_clear_embeddings(ids=[edge.safe_get_id()])
        self.backend.edge_add(
            ids=[edge.safe_get_id()],
            documents=[str(doc)],
            metadatas=[meta],
            embeddings=[None],
        )

    def apply_embedding_job(
        self,
        *,
        entity_kind: str,
        entity_id: str,
        op: str,
        payload_json: str | None,
    ) -> None:
        if entity_kind not in {"node", "edge"}:
            raise ValueError(f"unsupported two-stage entity kind: {entity_kind!r}")
        if op.upper() == "DELETE":
            with self.engine.metadata.transaction():
                if self._canonical_revision_is_current(
                    entity_kind=entity_kind, entity_id=entity_id
                ):
                    return
                getattr(self.backend, f"{entity_kind}_delete")(ids=[entity_id])
            return
        current = getattr(self.backend, f"{entity_kind}_get")(
            ids=[entity_id], include=["documents", "metadatas"]
        )
        if not current.get("ids"):
            return
        expected = str(json.loads(payload_json or "{}").get("source_fingerprint", ""))
        actual = self.engine.indexing.canonical_revision_payload(
            entity_kind=entity_kind, entity_id=entity_id
        )
        if expected and expected != str(json.loads(actual).get("source_fingerprint", "")):
            return
        document = (current.get("documents") or [""])[0] or ""
        embedding = self.engine.embed.iterative_defensive_emb(str(document))
        with self.engine.metadata.transaction():
            if not self._canonical_revision_is_current(
                entity_kind=entity_kind,
                entity_id=entity_id,
                expected_fingerprint=expected or None,
            ):
                return
            latest = getattr(self.backend, f"{entity_kind}_get")(
                ids=[entity_id], include=["documents"]
            )
            latest_document = (latest.get("documents") or [None])[0]
            if not latest.get("ids") or latest_document != document:
                return
            getattr(self.backend, f"{entity_kind}_update")(
                ids=[entity_id], embeddings=[embedding]
            )


class AsyncInMemoryTwoStageProjectionAdapter(_InMemoryTwoStageProjectionCommon):
    """Non-blocking adapter for the volatile in-memory async test path."""

    async def add_node(self, node: Node, *, doc_id: str | None = None) -> None:
        if doc_id is not None:
            node.doc_id = doc_id
        entity_id = node.safe_get_id()
        doc, meta = self.engine.write.node_doc_and_meta(node)
        with self.engine.metadata.transaction():
            if not self._canonical_revision_is_current(
                entity_kind="node", entity_id=entity_id, expected_document=doc
            ):
                return
            self.backend.node_clear_embeddings(ids=[entity_id])
            self.backend.node_add(
                ids=[entity_id],
                documents=[doc],
                metadatas=[meta],
                embeddings=[None],
            )
        self._enqueue(entity_kind="node", entity_id=node.safe_get_id(), op="UPSERT")

    async def add_edge(self, edge: Edge, *, doc_id: str | None = None) -> None:
        if doc_id is not None:
            edge.doc_id = doc_id
        entity_id = edge.safe_get_id()
        doc = edge.model_dump_json(field_mode="backend", exclude=["embedding"])
        meta = self.engine.write.enrich_edge_meta(edge)
        with self.engine.metadata.transaction():
            if not self._canonical_revision_is_current(
                entity_kind="edge", entity_id=entity_id, expected_document=str(doc)
            ):
                return
            self.backend.edge_clear_embeddings(ids=[entity_id])
            self.backend.edge_add(
                ids=[entity_id],
                documents=[str(doc)],
                metadatas=[meta],
                embeddings=[None],
            )
        self._enqueue(entity_kind="edge", entity_id=edge.safe_get_id(), op="UPSERT")

    async def apply_embedding_job(
        self,
        *,
        entity_kind: str,
        entity_id: str,
        op: str,
        payload_json: str | None,
    ) -> None:
        if entity_kind not in {"node", "edge"}:
            raise ValueError(f"unsupported two-stage entity kind: {entity_kind!r}")
        if op.upper() == "DELETE":
            with self.engine.metadata.transaction():
                if self._canonical_revision_is_current(
                    entity_kind=entity_kind, entity_id=entity_id
                ):
                    return
                getattr(self.backend, f"{entity_kind}_delete")(ids=[entity_id])
            return
        current = getattr(self.backend, f"{entity_kind}_get")(
            ids=[entity_id], include=["documents", "metadatas"]
        )
        if not current.get("ids"):
            return
        expected = str(json.loads(payload_json or "{}").get("source_fingerprint", ""))
        actual = self.engine.indexing.canonical_revision_payload(
            entity_kind=entity_kind, entity_id=entity_id
        )
        if expected and expected != str(json.loads(actual).get("source_fingerprint", "")):
            return
        document = (current.get("documents") or [""])[0] or ""
        provider = getattr(self.engine, "_ef", None)
        if callable(provider):
            embedding_result = provider([str(document)])
            if inspect.isawaitable(embedding_result):
                embedding_result = await cast(Awaitable[object], embedding_result)
            embedding = list(cast(Sequence[Sequence[float]], embedding_result))[0]
        else:
            embedding = self.engine.embed.iterative_defensive_emb(str(document))
            if inspect.isawaitable(embedding):
                embedding = await cast(Awaitable[object], embedding)
        with self.engine.metadata.transaction():
            if not self._canonical_revision_is_current(
                entity_kind=entity_kind,
                entity_id=entity_id,
                expected_fingerprint=expected or None,
            ):
                return
            latest = getattr(self.backend, f"{entity_kind}_get")(
                ids=[entity_id], include=["documents"]
            )
            latest_document = (latest.get("documents") or [None])[0]
            if not latest.get("ids") or latest_document != document:
                return
            getattr(self.backend, f"{entity_kind}_update")(
                ids=[entity_id], embeddings=[embedding]
            )

    async def apply_embedding_jobs_batch(self, jobs: Sequence[object]) -> dict[str, BaseException | None]:
        """Embed compatible in-memory jobs in one provider call."""
        prepared: list[tuple[str, str, str, str, JsonObject]] = []
        outcomes: dict[str, BaseException | None] = {}
        for job in jobs:
            def value(name: str) -> object:
                return job.get(name) if isinstance(job, dict) else getattr(job, name, None)
            job_id = str(value("job_id") or "")
            entity_kind = str(value("entity_kind") or "")
            entity_id = str(value("entity_id") or "")
            payload_json = value("payload_json")
            payload_text = payload_json if isinstance(payload_json, str) else None
            try:
                if str(value("op") or "UPSERT").upper() == "DELETE":
                    await self.apply_embedding_job(
                        entity_kind=entity_kind,
                        entity_id=entity_id,
                        op="DELETE",
                        payload_json=payload_text,
                    )
                    outcomes[job_id] = None
                    continue
                current = getattr(self.backend, f"{entity_kind}_get")(
                    ids=[entity_id], include=["documents"]
                )
                if not current.get("ids"):
                    outcomes[job_id] = None
                    continue
                expected = str(json.loads(payload_text or "{}").get("source_fingerprint", ""))
                actual = self.engine.indexing.canonical_revision_payload(
                    entity_kind=entity_kind, entity_id=entity_id
                )
                if expected and expected != str(json.loads(str(actual)).get("source_fingerprint", "")):
                    outcomes[job_id] = None
                    continue
                prepared.append(
                    (job_id, entity_kind, entity_id, expected,
                     {"document": (current.get("documents") or [""])[0] or ""})
                )
            except BaseException as exc:
                outcomes[job_id] = exc
        if not prepared:
            return outcomes
        documents = [str(row[4]["document"]) for row in prepared]
        provider = getattr(self.engine, "_ef", None)
        try:
            if not callable(provider):
                raise RuntimeError("async in-memory batch requires an embedding provider")
            raw = provider(documents)
            if inspect.isawaitable(raw):
                raw = await cast(Awaitable[object], raw)
            embeddings = list(cast(Sequence[Sequence[float]], raw))
            if len(embeddings) != len(prepared):
                raise RuntimeError("embedding provider returned wrong batch length")
        except BaseException as exc:
            for job_id, *_ in prepared:
                outcomes[job_id] = exc
            return outcomes
        for (job_id, entity_kind, entity_id, _expected, _row), embedding in zip(
            prepared, embeddings
        ):
            try:
                document = str(_row["document"])
                with self.engine.metadata.transaction():
                    if not self._canonical_revision_is_current(
                        entity_kind=entity_kind,
                        entity_id=entity_id,
                        expected_fingerprint=_expected or None,
                    ):
                        outcomes[job_id] = None
                        continue
                    latest = getattr(self.backend, f"{entity_kind}_get")(
                        ids=[entity_id], include=["documents"]
                    )
                    latest_document = (latest.get("documents") or [None])[0]
                    if not latest.get("ids") or latest_document != document:
                        outcomes[job_id] = None
                        continue
                    getattr(self.backend, f"{entity_kind}_update")(
                        ids=[entity_id], embeddings=[embedding]
                    )
                outcomes[job_id] = None
            except BaseException as exc:
                outcomes[job_id] = exc
        return outcomes


class _FakeMetaStore:
    """Legacy pure-Python meta-store stub kept for reference.

    The active fake backend now uses InMemoryMetaStore so tests exercise the
    same metastore API without creating disk-backed sqlite state.
    """

    def __init__(self) -> None:
        self._user_seq: dict[str, int] = {}
        self._global_seq = 0
        self._named_projections: dict[tuple[str, str], JsonObject] = {}

    def ensure_initialized(self) -> None:
        return None

    @contextmanager
    def transaction(self) -> Iterator[None]:
        yield None

    def next_user_seq(self, user_id: str) -> int:
        next_value = self._user_seq.get(user_id, 0) + 1
        self._user_seq[user_id] = next_value
        return next_value

    def next_scoped_seq(self, scope_id: str) -> int:
        return self.next_user_seq(scope_id)

    def current_user_seq(self, user_id: str) -> int:
        return self._user_seq.get(user_id, 0)

    def current_scoped_seq(self, scope_id: str) -> int:
        return self.current_user_seq(scope_id)

    def set_user_seq(self, user_id: str, value: int) -> None:
        self._user_seq[user_id] = int(value)

    def set_scoped_seq(self, scope_id: str, value: int) -> None:
        self.set_user_seq(scope_id, value)

    def next_global_seq(self) -> int:
        self._global_seq += 1
        return self._global_seq

    def current_global_seq(self) -> int:
        return self._global_seq

    def get_named_projection(self, namespace: str, key: str) -> JsonObject | None:
        row = self._named_projections.get((str(namespace), str(key)))
        return copy.deepcopy(row) if row is not None else None

    def replace_named_projection(
        self,
        namespace: str,
        key: str,
        payload: JsonObject,
        *,
        last_authoritative_seq: int,
        last_materialized_seq: int,
        projection_schema_version: int,
        materialization_status: str,
    ) -> None:
        self._named_projections[(str(namespace), str(key))] = {
            "namespace": str(namespace),
            "key": str(key),
            "payload": copy.deepcopy(dict(payload)),
            "last_authoritative_seq": int(last_authoritative_seq),
            "last_materialized_seq": int(last_materialized_seq),
            "projection_schema_version": int(projection_schema_version),
            "materialization_status": str(materialization_status),
            "updated_at_ms": 0,
        }

    def compare_and_swap_named_projection(
        self,
        namespace: str,
        key: str,
        payload: JsonObject,
        *,
        expected_last_authoritative_seq: int | None,
        expected_last_materialized_seq: int | None,
        last_authoritative_seq: int,
        last_materialized_seq: int,
        projection_schema_version: int,
        materialization_status: str,
    ) -> bool:
        row_key = (str(namespace), str(key))
        existing = self._named_projections.get(row_key)
        if expected_last_authoritative_seq is None and expected_last_materialized_seq is None:
            if existing is not None:
                return False
        elif (
            existing is None
            or _object_int(existing.get("last_authoritative_seq"), default=-1)
            != _object_int(expected_last_authoritative_seq, default=-1)
            or _object_int(existing.get("last_materialized_seq"), default=-1)
            != _object_int(expected_last_materialized_seq, default=-1)
        ):
            return False
        self.replace_named_projection(
            namespace,
            key,
            payload,
            last_authoritative_seq=last_authoritative_seq,
            last_materialized_seq=last_materialized_seq,
            projection_schema_version=projection_schema_version,
            materialization_status=materialization_status,
        )
        return True

    def list_named_projections(self, namespace: str) -> list[JsonObject]:
        rows = [
            copy.deepcopy(row)
            for (row_namespace, _key), row in self._named_projections.items()
            if row_namespace == str(namespace)
        ]
        rows.sort(key=lambda item: str(item.get("key") or ""))
        return rows

    def clear_named_projection(self, namespace: str, key: str) -> None:
        self._named_projections.pop((str(namespace), str(key)), None)

    def clear_projection_namespace(self, namespace: str) -> None:
        target_namespace = str(namespace)
        for row_key in list(self._named_projections.keys()):
            if row_key[0] == target_namespace:
                self._named_projections.pop(row_key, None)


class _DummyLock:
    def acquire(self, *args: object, **kwargs: object) -> bool:
        return True

    def release(self) -> None:
        return None

    def __enter__(self) -> _DummyLock:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


def build_in_memory_backend(engine: GraphKnowledgeEngine) -> InMemoryBackend:
    backend = InMemoryBackend(engine)
    setattr(engine, "backend_kind", "memory")
    backend.backend_kind = "memory"
    from kogwistar._rust_bridge import meta_store_implementation_mode

    if meta_store_implementation_mode() == "rust":
        from kogwistar.engine_core.rust_meta_sqlite import build_sqlite_meta_store

        meta_store = build_sqlite_meta_store(
            Path(engine.persist_directory or "./chroma_db"), "meta.sqlite"
        )
    else:
        meta_store = InMemoryMetaStore()
    meta_store.ensure_initialized()
    setattr(engine, "metadata", meta_store)
    setattr(engine, "collection_lock", {
        "node": _DummyLock(),
        "edge": _DummyLock(),
        "node_index": _DummyLock(),
        "edge_endpoints": _DummyLock(),
        "document": _DummyLock(),
        "domain": _DummyLock(),
        "node_docs": _DummyLock(),
        "node_refs": _DummyLock(),
        "edge_refs": _DummyLock(),
    })
    setattr(engine, "node_index_collection", backend.node_index)
    setattr(engine, "node_collection", backend.node)
    setattr(engine, "edge_collection", backend.edge)
    setattr(engine, "edge_endpoints_collection", backend.edge_endpoints)
    setattr(engine, "document_collection", backend.document)
    setattr(engine, "domain_collection", backend.domain)
    setattr(engine, "node_docs_collection", backend.node_docs)
    setattr(engine, "node_refs_collection", backend.node_refs)
    setattr(engine, "edge_refs_collection", backend.edge_refs)
    return backend


build_fake_backend = build_in_memory_backend


__all__ = [
    "InMemoryBackend",
    "build_fake_backend",
    "build_in_memory_backend",
]

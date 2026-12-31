import hashlib
import json
import subprocess
import sys
import uuid
import warnings
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

from .async_compat import run_awaitable_blocking
from .embedding_profile import EmbeddingStorageState
from ..implementation_selection import assert_callback_side_effect_allowed
from ..json_types import JsonValue
from .storage_backend import (
    AsyncTwoStageProjectionAdapter,
    AtomicMutationCapability,
    TwoStageProjectionAdapter,
    TwoStageProjectionCapability,
)
from .where_filter import compose_namespace_where

_VECTOR_COLLECTION_NAMES = (
    "nodes_index",
    "nodes",
    "edges",
    "edge_endpoints",
    "documents",
    "domains",
    "node_docs",
)
_CHROMA_JSON_METADATA_PREFIX = "__kogwistar_json_v1__:"
_CHROMA_MUTATION_METHODS = frozenset({"add", "upsert", "update", "delete"})

_CHROMA_COUNT_PROBE_CODE = r'''
import json
import sys


def _main() -> None:
    payload = json.loads(sys.argv[1])
    from chromadb import Client
    from chromadb.config import Settings

    client = Client(
        Settings(
            is_persistent=True,
            persist_directory=payload["path"],
            anonymized_telemetry=False,
        )
    )
    collection = client.get_collection(name=payload["name"])
    print(json.dumps({"status": "ok", "count": int(collection.count())}))


if __name__ == "__main__":
    try:
        _main()
    except Exception as exc:
        print(json.dumps({"status": "error", "message": str(exc)}))
        raise SystemExit(2)
'''


def _isolated_chroma_count(
    persist_directory: str | None,
    name: str,
) -> tuple[int | None, str | None]:
    """Count one collection in a disposable process to survive native aborts."""

    if persist_directory is None:
        return None, "non-persistent storage cannot use an isolated count probe"

    payload = json.dumps(
        {"path": persist_directory, "name": name},
        separators=(",", ":"),
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", _CHROMA_COUNT_PROBE_CODE, payload],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return None, f"chroma count probe timed out: {exc}"
    except OSError as exc:
        return None, f"chroma count probe could not start: {exc}"

    if completed.returncode != 0:
        message = (completed.stderr or completed.stdout).strip()
        return None, (
            f"chroma count probe exited with code {completed.returncode}: {message}"
        )

    try:
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        if not isinstance(result, dict):
            return None, "invalid chroma count probe output: result is not an object"
        if result.get("status") == "ok":
            return int(result["count"]), None
        if result.get("status") == "missing":
            return 0, None
    except (IndexError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return None, f"invalid chroma count probe output: {exc}"

    return None, f"chroma count probe failed: {result.get('message', 'unknown error')}"


class ChromaCollection(Protocol):
    """Minimal collection surface used by the backend adapter."""

    def count(self) -> int: ...

    def get(self, **kwargs: object) -> object: ...

    def query(self, **kwargs: object) -> object: ...

    def add(self, **kwargs: object) -> object: ...

    def upsert(self, **kwargs: object) -> object: ...

    def update(self, **kwargs: object) -> object: ...

    def delete(self, **kwargs: object) -> object: ...


class ChromaClient(Protocol):
    """Minimal client surface needed to inspect persistent collections."""

    def list_collections(self) -> Sequence[object]: ...

    def get_collection(self, *, name: str) -> ChromaCollection: ...

    def get_or_create_collection(
        self, name: str, **kwargs: object
    ) -> ChromaCollection: ...


def _chroma_scope(persist_directory: str | None) -> str:
    # The profile binding is stored in this directory's metadata database.
    # A portable identity must therefore survive copying the complete bundle
    # to a new host/path; the metadata database provides the physical scope.
    if not persist_directory:
        return "chroma:ephemeral"
    root = Path(persist_directory)
    marker = root / ".kogwistar-storage-identity"
    try:
        root.mkdir(parents=True, exist_ok=True)
        identity = marker.read_text(encoding="ascii").strip()
        if not identity:
            raise ValueError("empty storage identity")
    except (FileNotFoundError, ValueError):
        identity = uuid.uuid4().hex
        try:
            with marker.open("x", encoding="ascii") as handle:
                handle.write(identity + "\n")
        except FileExistsError:
            identity = marker.read_text(encoding="ascii").strip()
    return f"chroma:bundle:{identity}"


def _legacy_chroma_scope(persist_directory: str | None) -> str:
    value = persist_directory or "chroma:ephemeral"
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:32]
    return f"chroma:{digest}"


class ChromaStorageInspector:
    """Inspect existing collections without passing an embedder to Chroma."""

    def __init__(self, client: ChromaClient, persist_directory: str | None) -> None:
        self._client = client
        self._persist_directory = (
            str(Path(persist_directory).expanduser().resolve())
            if persist_directory
            else None
        )

    def embedding_storage_scope(self) -> str:
        return _chroma_scope(self._persist_directory)

    def embedding_storage_scope_aliases(self) -> tuple[str, ...]:
        legacy = _legacy_chroma_scope(self._persist_directory)
        current = self.embedding_storage_scope()
        return (legacy,) if legacy != current else ()

    def inspect_embedding_storage(self) -> EmbeddingStorageState:
        existing = {
            str(getattr(item, "name", item))
            for item in self._client.list_collections()
        }
        counts: list[str] = []
        total = 0
        unavailable: list[str] = []
        for name in _VECTOR_COLLECTION_NAMES:
            if name not in existing:
                counts.append(f"{name}=0")
                continue
            if self._persist_directory is None:
                count = int(self._client.get_collection(name=name).count())
                total += count
                counts.append(f"{name}={count}")
                continue
            count, error = _isolated_chroma_count(self._persist_directory, name)
            if error is not None:
                unavailable.append(name)
                counts.append(f"{name}=unavailable")
                continue
            total += int(count or 0)
            counts.append(f"{name}={count}")
        state = EmbeddingStorageState(
            backend_kind="chroma",
            storage_scope=self.embedding_storage_scope(),
            persistent=self._persist_directory is not None,
            vector_count=None if unavailable else total,
            details=tuple(counts),
            unavailable_collections=tuple(unavailable),
        )
        if state.degraded:
            warnings.warn(
                "Chroma embedding storage is degraded; unavailable collections: "
                + ", ".join(unavailable)
                + ". The total vector count is unknown. Inspect or rebuild the "
                "affected namespace from canonical state before relying on "
                "vector search.",
                RuntimeWarning,
                stacklevel=2,
            )
        return state


def _chroma_safe_where(where: Mapping[str, object]) -> object:
    """Normalize a where filter into Chroma's single-operator grammar.

    Chroma validates ``$and``/``$or`` clauses recursively and requires every
    clause to carry exactly one top-level key, while namespace-scoped reads
    compose an ``$and`` wrapper around a multi-key caller filter. Split
    compound clauses into single-key equalities (which preserve AND
    semantics), keep them as nested ``$and`` wrappers under ``$or``, and
    collapse degenerate single-clause wrappers, because Chroma also rejects
    logical operators with fewer than two clauses. Shapes Chroma already
    accepts are returned unchanged; deeper nesting than the namespace-scope
    wrapper is left for Chroma to accept or reject.
    """
    if not where:
        return where
    if len(where) > 1:
        return {"$and": [{key: value} for key, value in where.items()]}
    (operator, clauses), = where.items()
    if operator not in ("$and", "$or") or not isinstance(clauses, list):
        return where
    flattened: list[object] = []
    changed = False
    for clause in clauses:
        if isinstance(clause, Mapping) and len(clause) > 1:
            changed = True
            single_key_clauses = [{key: value} for key, value in clause.items()]
            if operator == "$and":
                flattened.extend(single_key_clauses)
                continue
            clause = {"$and": single_key_clauses}
        flattened.append(clause)
    if len(flattened) == 1:
        return flattened[0]
    if changed:
        return {operator: flattened}
    return where


def _chroma_safe_kwargs(kwargs: dict[str, object]) -> dict[str, object]:
    """Adapt compound filters and unsupported metadata for Chroma.

    Chroma requires multi-field filters to use an explicit logical operator;
    flat metadata filters retain their public AND semantics via ``$and``.
    Namespace-scoped ``$and`` wrappers around multi-key clauses are split at
    this boundary as well, so scoped reads reach Chroma with one operator per
    clause.
    Chroma also accepts only scalar metadata values and flat lists. Compound
    JSON values use a tagged string representation and are restored on reads.
    Null values are omitted, preserving their effective ``metadata.get(key)``
    behavior. Inputs are never mutated.
    """
    safe_kwargs = kwargs
    where = kwargs.get("where")
    if isinstance(where, Mapping):
        safe_where = _chroma_safe_where(where)
        if safe_where is not where:
            safe_kwargs = {**safe_kwargs, "where": safe_where}

    metadatas = kwargs.get("metadatas")
    if not isinstance(metadatas, (list, tuple)):
        return safe_kwargs
    sanitized: list[object] = []
    changed = False
    for metadata in metadatas:
        if not isinstance(metadata, dict):
            sanitized.append(metadata)
            continue
        safe_metadata: dict[object, object] = {}
        for key, value in metadata.items():
            if value is None:
                continue
            if _is_compound_chroma_metadata(value):
                safe_metadata[key] = _CHROMA_JSON_METADATA_PREFIX + json.dumps(
                    value, sort_keys=True, separators=(",", ":")
                )
            elif isinstance(value, list) and not value:
                safe_metadata[key] = "[]"
            else:
                safe_metadata[key] = value
        sanitized.append(safe_metadata)
        changed = changed or safe_metadata != metadata
    if not changed:
        return safe_kwargs
    return {**safe_kwargs, "metadatas": sanitized}


def _is_compound_chroma_metadata(value: object) -> bool:
    if isinstance(value, Mapping):
        return True
    if isinstance(value, (list, tuple)):
        return any(isinstance(item, (Mapping, list, tuple)) for item in value)
    return False


def _restore_chroma_metadata_map(value: object) -> object:
    if not isinstance(value, Mapping):
        return value
    restored: dict[object, object] = {}
    for key, item in value.items():
        if (
            isinstance(item, str)
            and item.startswith(_CHROMA_JSON_METADATA_PREFIX)
        ):
            restored[key] = json.loads(item[len(_CHROMA_JSON_METADATA_PREFIX) :])
        else:
            restored[key] = item
    return restored


def _restore_chroma_result(value: object) -> object:
    if not isinstance(value, dict):
        return value
    restored = dict(value)
    if "metadatas" in restored:
        def restore_rows(rows: object) -> object:
            if isinstance(rows, list):
                return [restore_rows(row) for row in rows]
            return _restore_chroma_metadata_map(rows)

        restored["metadatas"] = restore_rows(restored["metadatas"])
    if "metadata" in restored:
        restored["metadata"] = _restore_chroma_metadata_map(restored["metadata"])
    return restored


class _AwaitableValue:
    def __init__(self, value: object) -> None:
        self._value = value

    def __await__(self) -> Iterator[object]:
        async def _done() -> object:
            return self._value

        return _done().__await__()

    def __getattr__(self, name: str) -> object:
        return getattr(self._value, name)

    def __bool__(self) -> bool:
        return bool(self._value)

    def __repr__(self) -> str:
        return repr(self._value)


class _AwaitableDict(dict):
    def __await__(self) -> Iterator[object]:
        async def _done() -> object:
            return self

        return _done().__await__()


def _awaitable_result(value: object) -> object:
    if isinstance(value, dict):
        return _AwaitableDict(value)
    return _AwaitableValue(value)


class ChromaBackend:
    """
    Thin wrapper around Chroma collections.

    Important: this class does NOT try to implement transactions; callers should
    treat vector writes as best-effort unless they use an outbox pattern.
    """

    atomic_mutation_capability = AtomicMutationCapability(
        mode="eventual",
        reason="Chroma writes are durable but do not provide multi-operation rollback",
    )
    two_stage_projection_capability: TwoStageProjectionCapability
    two_stage_projection_adapter: TwoStageProjectionAdapter | None
    async_two_stage_projection_adapter: AsyncTwoStageProjectionAdapter | None
    def __init__(
        self,
        *,
        node_index_collection: ChromaCollection,
        node_collection: ChromaCollection,
        edge_collection: ChromaCollection,
        edge_endpoints_collection: ChromaCollection,
        document_collection: ChromaCollection,
        domain_collection: ChromaCollection,
        node_docs_collection: ChromaCollection,
        node_refs_collection: ChromaCollection,
        edge_refs_collection: ChromaCollection,
        persist_directory: str | None = None,
        distance_metric: str = "cosine",
    ) -> None:
        self._collections: dict[str, ChromaCollection] = {
            "node_index": node_index_collection,
            "node": node_collection,
            "edge": edge_collection,
            "edge_endpoints": edge_endpoints_collection,
            "document": document_collection,
            "domain": domain_collection,
            "node_docs": node_docs_collection,
            "node_refs": node_refs_collection,
            "edge_refs": edge_refs_collection,
        }
        self._persist_directory = (
            str(Path(persist_directory).expanduser().resolve())
            if persist_directory
            else None
        )
        metric = str(distance_metric).strip().lower()
        if metric not in {"cosine", "ip", "l2"}:
            raise ValueError("distance_metric must be one of: cosine, ip, l2")
        self._vector_distance_kind = "squared_l2" if metric == "l2" else "distance"

    @property
    def vector_distance_kind(self) -> str:
        return self._vector_distance_kind

    def normalize_scoped_where(
        self, where: dict[str, JsonValue] | None, namespace: object
    ) -> dict[str, JsonValue] | None:
        """ADR-022 hook: compose the namespace scope, then Chroma-normalize.

        ``compose_namespace_where`` is the portable denominator (namespace
        equality on top of the caller filter); ``_chroma_safe_where`` adapts
        the result to Chroma's single-operator clause grammar so scoped reads
        pass ``chromadb.api.types.validate_where``.
        """
        composed = compose_namespace_where(where, namespace)
        if composed is None:
            return None
        return cast(dict[str, JsonValue], _chroma_safe_where(composed))

    def embedding_storage_scope(self) -> str:
        """Return a stable, secret-free identity for this Chroma directory."""

        return _chroma_scope(self._persist_directory)

    def inspect_embedding_storage(self) -> EmbeddingStorageState:
        """Count all collections that participate in semantic vector storage."""

        vector_keys = (
            "node_index",
            "node",
            "edge",
            "edge_endpoints",
            "document",
            "domain",
            "node_docs",
        )
        counts: list[str] = []
        total = 0
        unavailable: list[str] = []
        for key in vector_keys:
            if self._persist_directory is None:
                count = int(self._c(key).count())
                total += count
                counts.append(f"{key}={count}")
                continue
            count, error = _isolated_chroma_count(self._persist_directory, key)
            if error is not None:
                unavailable.append(key)
                counts.append(f"{key}=unavailable")
                continue
            total += int(count or 0)
            counts.append(f"{key}={count}")
        state = EmbeddingStorageState(
            backend_kind="chroma",
            storage_scope=self.embedding_storage_scope(),
            persistent=self._persist_directory is not None,
            vector_count=None if unavailable else total,
            details=tuple(counts),
            unavailable_collections=tuple(unavailable),
        )
        if state.degraded:
            warnings.warn(
                "Chroma embedding storage is degraded; unavailable collections: "
                + ", ".join(unavailable)
                + ". The total vector count is unknown. Inspect or rebuild the "
                "affected namespace from canonical state before relying on "
                "vector search.",
                RuntimeWarning,
                stacklevel=2,
            )
        return state

    def _c(self, key: str) -> ChromaCollection:
        try:
            return self._collections[key]
        except KeyError as e:
            raise KeyError(f"Unknown collection_key={key!r}") from e

    def call(self, collection_key: str, method: str, **kwargs: object) -> object:
        if method in _CHROMA_MUTATION_METHODS:
            assert_callback_side_effect_allowed("Chroma collection mutation")
        coll = self._c(collection_key)
        fn = getattr(coll, method)
        result = run_awaitable_blocking(fn(**_chroma_safe_kwargs(kwargs)))
        restored = _restore_chroma_result(result)
        return _awaitable_result(restored)

    # --- node_index ---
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

    # --- nodes ---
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

    def node_delete(self, **kwargs: object) -> object:
        return self.call("node", "delete", **kwargs)

    # --- edges ---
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

    def edge_delete(self, **kwargs: object) -> object:
        return self.call("edge", "delete", **kwargs)

    # --- edge_endpoints ---
    def edge_endpoints_get(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "get", **kwargs)

    def edge_endpoints_query(self, **kwargs: object) -> object:
        raise ValueError(
            "edge_endpoints is structural; semantic query is unsupported; "
            "use edge_endpoints_get with metadata filters"
        )

    def edge_endpoints_add(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "add", **kwargs)

    def edge_endpoints_upsert(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "upsert", **kwargs)

    def edge_endpoints_update(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "update", **kwargs)

    def edge_endpoints_delete(self, **kwargs: object) -> object:
        return self.call("edge_endpoints", "delete", **kwargs)

    # --- documents ---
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

    # --- domains ---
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

    # --- node_docs ---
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

    # --- node_refs ---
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

    # --- edge_refs ---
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


class AsyncChromaBackend(ChromaBackend):
    """Chroma facade retaining sync API while exposing non-blocking verbs."""

    is_async_backend = True

    async def async_call(self, collection_key: str, method: str, **kwargs: object) -> object:
        if method in _CHROMA_MUTATION_METHODS:
            assert_callback_side_effect_allowed("Chroma collection mutation")
        coll = self._c(collection_key)
        result = getattr(coll, method)(**_chroma_safe_kwargs(kwargs))
        if hasattr(result, "__await__"):
            result = await result
        restored = _restore_chroma_result(result)
        return restored

    async def async_node_get(self, **kwargs: object) -> object:
        return await self.async_call("node", "get", **kwargs)

    async def async_node_upsert(self, **kwargs: object) -> object:
        return await self.async_call("node", "upsert", **kwargs)

    async def async_node_delete(self, **kwargs: object) -> object:
        return await self.async_call("node", "delete", **kwargs)

    async def async_edge_get(self, **kwargs: object) -> object:
        return await self.async_call("edge", "get", **kwargs)

    async def async_edge_upsert(self, **kwargs: object) -> object:
        return await self.async_call("edge", "upsert", **kwargs)

    async def async_edge_delete(self, **kwargs: object) -> object:
        return await self.async_call("edge", "delete", **kwargs)


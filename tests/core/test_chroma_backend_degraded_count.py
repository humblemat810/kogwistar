from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from kogwistar.engine_core.chroma_backend import (
    ChromaBackend,
    ChromaStorageInspector,
    _isolated_chroma_count,
)
from kogwistar.engine_core.embedding_profile import (
    EmbeddingProfileRegistry,
    EmbeddingStorageState,
)
from kogwistar.engine_core.in_memory_meta import InMemoryMetaStore


class _FakeCollection:
    def __init__(self, count: int) -> None:
        self._count = count

    def count(self) -> int:
        return self._count


class _FakeClient:
    def __init__(
        self,
        names: tuple[str, ...],
        counts: dict[str, int] | None = None,
    ) -> None:
        self._names = names
        self._counts = counts or {}

    def list_collections(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=name) for name in self._names]

    def get_collection(self, *, name: str) -> _FakeCollection:
        return _FakeCollection(self._counts.get(name, 0))


def _backend(persist_directory: str) -> ChromaBackend:
    collection = _FakeCollection(0)
    return ChromaBackend(
        node_index_collection=collection,
        node_collection=collection,
        edge_collection=collection,
        edge_endpoints_collection=collection,
        document_collection=collection,
        domain_collection=collection,
        node_docs_collection=collection,
        node_refs_collection=collection,
        edge_refs_collection=collection,
        persist_directory=persist_directory,
    )


def test_inspector_degrades_a_single_unavailable_collection(monkeypatch, tmp_path) -> None:
    client = _FakeClient(("nodes_index", "nodes"))
    inspector = ChromaStorageInspector(client, str(tmp_path))

    def _fake_count(path: str, name: str) -> tuple[int | None, str | None]:
        if name == "nodes":
            return None, "native probe failed"
        return 3, None

    import kogwistar.engine_core.chroma_backend as chroma_backend

    monkeypatch.setattr(chroma_backend, "_isolated_chroma_count", _fake_count)
    state = inspector.inspect_embedding_storage()

    assert state.degraded
    assert state.unavailable_collections == ("nodes",)
    assert state.vector_count is None
    assert state.has_vectors
    assert "nodes=unavailable" in state.details


def test_inspector_warns_when_collection_unavailable(monkeypatch, tmp_path) -> None:
    client = _FakeClient(("nodes_index", "nodes"))
    inspector = ChromaStorageInspector(client, str(tmp_path))

    def _fail_nodes(path: str, name: str) -> tuple[int | None, str | None]:
        if name == "nodes":
            return None, "native probe failed"
        return 3, None

    monkeypatch.setattr(
        "kogwistar.engine_core.chroma_backend._isolated_chroma_count",
        _fail_nodes,
    )

    with pytest.warns(
        RuntimeWarning,
        match=re.compile("unavailable collections: nodes"),
    ):
        state = inspector.inspect_embedding_storage()

    assert state.degraded


def test_non_persistent_inspector_counts_without_isolation() -> None:
    client = _FakeClient(("nodes_index", "nodes"), counts={"nodes": 3})
    inspector = ChromaStorageInspector(client, None)

    state = inspector.inspect_embedding_storage()

    assert state.vector_count == 3
    assert not state.degraded
    assert state.unavailable_collections == ()


def test_probe_survives_native_child_abort(monkeypatch, tmp_path) -> None:
    import kogwistar.engine_core.chroma_backend as chroma_backend

    monkeypatch.setattr(
        chroma_backend,
        "_CHROMA_COUNT_PROBE_CODE",
        "import os\nos._exit(134)\n",
    )

    count, error = _isolated_chroma_count(str(tmp_path), "nodes")

    assert count is None
    assert error is not None
    assert "exited with code 134" in error


def test_backend_degrades_a_single_unavailable_collection(monkeypatch, tmp_path) -> None:
    backend = _backend(str(tmp_path))

    def _fail_node(path: str, name: str) -> tuple[int | None, str | None]:
        if name == "node":
            return None, "native probe failed"
        return 2, None

    monkeypatch.setattr(
        "kogwistar.engine_core.chroma_backend._isolated_chroma_count",
        _fail_node,
    )

    with pytest.warns(
        RuntimeWarning,
        match=re.compile("unavailable collections: node"),
    ):
        state = backend.inspect_embedding_storage()

    assert state.degraded
    assert state.unavailable_collections == ("node",)
    assert state.vector_count is None
    assert "node=unavailable" in state.details


def test_registry_report_exposes_degraded_storage() -> None:
    class _DegradedInspector:
        def embedding_storage_scope(self) -> str:
            return "chroma:degraded"

        def inspect_embedding_storage(self) -> EmbeddingStorageState:
            return EmbeddingStorageState(
                backend_kind="chroma",
                storage_scope="chroma:degraded",
                persistent=True,
                vector_count=None,
                details=("nodes=unavailable",),
                unavailable_collections=("nodes",),
            )

    metadata = InMemoryMetaStore()
    metadata.ensure_initialized()
    report = EmbeddingProfileRegistry(metadata).inspect(_DegradedInspector())

    assert report["storage_state"]["degraded"] is True
    assert report["storage_state"]["unavailable_collections"] == ["nodes"]

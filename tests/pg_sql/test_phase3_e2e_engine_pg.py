from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("sqlalchemy")

from kogwistar.engine_core import models
from kogwistar.engine_core.engine import GraphKnowledgeEngine
from kogwistar.engine_core.postgres_backend import (
    PgVectorBackend,
    PostgresUnitOfWork,
)

pytestmark = pytest.mark.ci_full


def _dummy_grounding(doc_id: str) -> models.Grounding:
    sp = models.Span.from_dummy_for_document()
    sp.doc_id = doc_id
    return models.Grounding(spans=[sp])


def _make_node(*, summary: str, label: str, doc_id: str) -> models.Node:
    return models.Node(
        label=label,
        type="entity",
        summary=summary,
        domain_id=None,
        canonical_entity_id=None,
        mentions=[_dummy_grounding(doc_id)],
        doc_id=doc_id,
        metadata={},
        embedding=None,
    )


def _make_edge(*, src: str, tgt: str, relation: str, doc_id: str) -> models.Edge:
    return models.Edge(
        label=relation,
        type="relationship",
        summary=f"{src} {relation} {tgt}",
        domain_id=None,
        canonical_entity_id=None,
        mentions=[_dummy_grounding(doc_id)],
        doc_id=doc_id,
        metadata={},
        embedding=None,
        source_ids=[src],
        target_ids=[tgt],
        source_edge_ids=None,
        target_edge_ids=None,
        relation=relation,
    )


def _dummy_embed(dim: int):
    def _emb(texts: list[str]) -> list[list[float]]:
        return [[0.0] * dim for _ in texts]

    return _emb


def test_phase3_e2e_engine_edges_by_doc_pg(
    tmp_path: Path, sa_engine, pg_schema
) -> None:
    if sa_engine is None or pg_schema is None:
        pytest.skip("PostgreSQL fixtures are unavailable")
    dim = 8  # small for tests

    be = PgVectorBackend(engine=sa_engine, embedding_dim=dim, schema=pg_schema)
    be.ensure_schema()

    eng = GraphKnowledgeEngine(
        persist_directory=str(tmp_path / "chroma"),
        embedding_function=_dummy_embed(dim),
        backend=be,
    )

    # Swap to Postgres backend + backend UoW
    eng._backend_uow = PostgresUnitOfWork(engine=sa_engine)

    doc_id = "docA"
    n1 = _make_node(summary="A", label="A", doc_id=doc_id)
    n2 = _make_node(summary="B", label="B", doc_id=doc_id)

    eng.add_node(n1)
    eng.add_node(n2)

    e = _make_edge(
        src=n1.safe_get_id(), tgt=n2.safe_get_id(), relation="links_to", doc_id=doc_id
    )
    eng.add_edge(e)

    got = eng.edges_by_doc(doc_id)
    assert e.safe_get_id() in set(got)


def test_python_pg_ocr_document_embedding_matches_serialized_content(
    tmp_path: Path, sa_engine, pg_schema
) -> None:
    if sa_engine is None or pg_schema is None:
        pytest.skip("PostgreSQL fixtures are unavailable")

    dim = 3

    def embed(texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), float(text.count(" ")), 1.0] for text in texts]

    backend = PgVectorBackend(engine=sa_engine, embedding_dim=dim, schema=pg_schema)
    backend.ensure_schema()
    engine = GraphKnowledgeEngine(
        persist_directory=str(tmp_path / "ocr_pg"),
        embedding_function=embed,
        backend=backend,
    )
    engine._backend_uow = PostgresUnitOfWork(engine=sa_engine)
    document = models.Document.from_ocr(
        id="doc::python_pg_ocr_embedding",
        ocr_content={
            "scan.pdf": [
                {
                    "pdf_page_num": 1,
                    "OCR_text_clusters": [{"text": "PG OCR evidence"}],
                    "non_text_objects": [],
                }
            ]
        },
        type="ocr",
    )

    engine.write.add_document(document)

    stored = backend.document_get(
        ids=[document.id], include=["documents", "embeddings", "metadatas"]
    )
    serialized_content = str(document.content)
    assert stored["documents"] == [serialized_content]
    assert stored["metadatas"][0]["type"] == "ocr_document"
    assert stored["embeddings"][0] == embed([serialized_content])[0]
    retrieved = backend.document_query(
        query_embeddings=[embed([serialized_content])[0]],
        n_results=1,
        where={"type": "ocr_document"},
        include=["documents", "metadatas", "distances"],
    )
    assert retrieved["ids"][0] == [document.id]
    assert retrieved["documents"][0] == [serialized_content]
    assert retrieved["metadatas"][0][0]["type"] == "ocr_document"
    engine.rollback.rollback_document(document.id)
    assert backend.document_get(ids=[document.id])["ids"] == []
    after_rollback = backend.document_query(
        query_embeddings=[embed([serialized_content])[0]],
        n_results=1,
        where={"type": "ocr_document"},
        include=["documents", "metadatas"],
    )
    assert after_rollback["ids"][0] == []


def test_rust_postgres_vector_filters_match_python_backend(
    sa_engine, pg_schema, pg_dsn, monkeypatch
) -> None:
    if sa_engine is None or pg_schema is None or pg_dsn is None:
        pytest.skip("PostgreSQL fixtures are unavailable")

    from kogwistar.engine_core.rust_postgres_session import RustEnginePostgresMetaStore
    from kogwistar.engine_core.subsystems.read import ReadSubsystem

    fixture = json.loads(
        (Path(__file__).resolve().parents[2] / "contracts/golden/postgres-vector-filter-parity-v1.json").read_text(
            encoding="utf-8"
        )
    )
    backend = PgVectorBackend(engine=sa_engine, embedding_dim=2, schema=pg_schema)
    backend.ensure_schema()
    records = fixture["records"]
    backend.node_upsert(
        ids=[record["id"] for record in records],
        documents=[record["document"] for record in records],
        metadatas=[record["metadata"] for record in records],
        embeddings=[record["embedding"] for record in records],
    )
    python_result = backend.node_query(
        query_embeddings=[fixture["query_embedding"]],
        n_results=4,
        where=fixture["where"],
        include=["distances"],
    )
    native_filter = ReadSubsystem._native_vector_filter(fixture["where"])
    assert native_filter is not None
    metadata, metadata_not_equals = native_filter

    monkeypatch.setenv("KOGWISTAR_IMPL_META_STORE", "rust")
    rust_store = RustEnginePostgresMetaStore(dsn=pg_dsn, schema=pg_schema)
    try:
        rust_result = rust_store.graph_projection_vector_query_excluding_metadata(
            namespace="default",
            workspace_id=None,
            graph_space=None,
            table="gke_nodes",
            embedding=fixture["query_embedding"],
            embedding_dim=2,
            metadata=metadata,
            metadata_not_equals=metadata_not_equals,
            metric="cosine",
            limit=4,
        )
    finally:
        rust_store.close()

    python_ids = python_result["ids"][0]
    rust_ids = [match["record"]["id"] for match in rust_result]
    assert rust_ids == python_ids == fixture["expected_ids"]
    assert [match["distance"] for match in rust_result] == pytest.approx(
        python_result["distances"][0]
    )


def test_rust_postgres_historical_read_subsystem_matches_python(
    sa_engine, pg_schema, pg_dsn, monkeypatch
) -> None:
    if sa_engine is None or pg_schema is None or pg_dsn is None:
        pytest.skip("PostgreSQL fixtures are unavailable")

    from kogwistar.engine_core.rust_postgres_session import RustEnginePostgresMetaStore
    from kogwistar.engine_core.subsystems.read import ReadSubsystem
    from pydantic_extension.model_slicing import use_mode
    from tests._helpers.graph_builders import build_entity_node

    backend = PgVectorBackend(engine=sa_engine, embedding_dim=2, schema=pg_schema)
    backend.ensure_schema()
    namespace = "historical-read-parity"
    records = (
        build_entity_node(
            node_id="old-node",
            doc_id="historical-doc",
            summary="Historical source",
            embedding=[1.0, 0.0],
            metadata={
                "namespace": namespace,
                "lifecycle_status": "tombstoned",
                "deleted_at": "2026-01-10T00:00:00Z",
                "redirect_to_id": "target-node",
                "effective_from": "1967-01-01T00:00:00Z",
                "workspace_id": "workspace-a",
                "graph_space": "facts",
            },
        ),
        build_entity_node(
            node_id="target-node",
            doc_id="historical-doc",
            summary="Current target",
            embedding=[0.8, 0.6],
            metadata={
                "namespace": namespace,
                "lifecycle_status": "active",
                "effective_from": "2016-01-01T00:00:00Z",
                "workspace_id": "workspace-a",
                "graph_space": "facts",
            },
        ),
        build_entity_node(
            node_id="foreign-distractor",
            doc_id="foreign-doc",
            summary="Out-of-scope exact match",
            embedding=[1.0, 0.0],
            metadata={
                "namespace": namespace,
                "lifecycle_status": "active",
                "effective_from": "1967-01-01T00:00:00Z",
                "workspace_id": "workspace-b",
                "graph_space": "facts",
            },
        ),
        build_entity_node(
            node_id="foreign-graph-space-distractor",
            doc_id="foreign-graph-space-doc",
            summary="Out-of-graph-space exact match",
            embedding=[1.0, 0.0],
            metadata={
                "namespace": namespace,
                "lifecycle_status": "active",
                "effective_from": "1967-01-01T00:00:00Z",
                "workspace_id": "workspace-a",
                "graph_space": "archive",
            },
        ),
    )
    for node in records:
        with use_mode("backend"):
            document = node.model_dump_json()
        backend.node_upsert(
            ids=[node.safe_get_id()],
            documents=[document],
            metadatas=[dict(node.metadata)],
            embeddings=[node.embedding],
        )

    rust_store = RustEnginePostgresMetaStore(dsn=pg_dsn, schema=pg_schema)
    try:
        rust_store.ensure_initialized()

        def make_reader(metadata: object) -> ReadSubsystem:
            engine = SimpleNamespace(
                backend=backend,
                metadata=metadata,
                namespace=namespace,
                kg_graph_type="knowledge",
                embedding_profile=None,
                _filter_items_by_resolve_mode=lambda items, _mode: items,
                _resolve_redirect_chain=lambda *, initial_items, **_kwargs: initial_items,
            )
            return ReadSubsystem(engine)

        python_reader = make_reader(None)
        rust_reader = make_reader(rust_store)
        monkeypatch.setenv("KOGWISTAR_IMPL_META_STORE", "rust")

        def read(reader: ReadSubsystem, as_of: str) -> list[tuple[str, float, str]]:
            return [
                (str(hit.node.id), float(hit.raw_distance), hit.node.summary)
                for hit in reader.search_nodes_as_of_scored(
                    query_embeddings=[1.0, 0.0],
                    as_of_ts=as_of,
                    where={
                        "workspace_id": "workspace-a",
                        "graph_space": "facts",
                    },
                    n_results=1,
                )
            ]

        for reader in (python_reader, rust_reader):
            for foreign_id in (
                "foreign-distractor",
                "foreign-graph-space-distractor",
            ):
                assert reader.get_nodes(
                    ids=[foreign_id],
                    where={
                        "workspace_id": "workspace-a",
                        "graph_space": "facts",
                    },
                ) == []

            current_hits = reader.query_nodes(
                query_embeddings=[1.0, 0.0],
                where={
                    "workspace_id": "workspace-a",
                    "graph_space": "facts",
                },
                n_results=1,
            )[0]
            assert [str(node.id) for node in current_hits] == ["target-node"]

        for as_of, expected_ids in (
            ("2010-01-09T00:00:00Z", {"old-node"}),
            ("2026-01-11T00:00:00Z", {"target-node"}),
        ):
            python_result = read(python_reader, as_of)
            rust_result = read(rust_reader, as_of)
            python_by_id = {row[0]: row[1:] for row in python_result}
            rust_by_id = {row[0]: row[1:] for row in rust_result}
            assert set(python_by_id) == expected_ids
            assert rust_by_id.keys() == python_by_id.keys()
            for node_id, (python_distance, python_summary) in python_by_id.items():
                rust_distance, rust_summary = rust_by_id[node_id]
                assert rust_summary == python_summary
                assert rust_distance == pytest.approx(python_distance)
    finally:
        rust_store.close()


def test_rust_postgres_reference_filters_match_python_backend(
    sa_engine, pg_schema, pg_dsn, monkeypatch
) -> None:
    if sa_engine is None or pg_schema is None or pg_dsn is None:
        pytest.skip("PostgreSQL fixtures are unavailable")

    from kogwistar.engine_core.rust_postgres_session import RustEnginePostgresMetaStore
    from kogwistar.engine_core.subsystems.extract import ExtractSubsystem
    from kogwistar.engine_core.subsystems.read import ReadSubsystem
    from pydantic_extension.model_slicing import use_mode
    from tests._helpers.graph_builders import build_entity_node, build_relationship_edge

    fixture = json.loads(
        (Path(__file__).resolve().parents[2] / "contracts/golden/postgres-derived-reference-parity-v1.json").read_text(
            encoding="utf-8"
        )
    )
    assert fixture["contract"] == "postgres-derived-reference-parity-v1"
    backend = PgVectorBackend(engine=sa_engine, embedding_dim=2, schema=pg_schema)
    backend.ensure_schema()
    namespace = fixture["namespace"]
    doc_id = fixture["doc_id"]
    insertion_method = fixture["insertion_method"]
    for entity_kind, records in (("node", fixture["nodes"]), ("edge", fixture["edges"])):
        entity_key = f"{entity_kind}_id"
        for record in records:
            entity_id = record["id"]
            if entity_kind == "node":
                entity = build_entity_node(node_id=entity_id, doc_id=doc_id)
            else:
                entity = build_relationship_edge(
                    edge_id=entity_id,
                    src="source-node",
                    tgt="target-node",
                    doc_id=doc_id,
                )
            with use_mode("backend"):
                payload = json.loads(entity.model_dump_json())
            payload["mentions"][0]["spans"][0]["insertion_method"] = insertion_method
            document = json.dumps(payload)
            metadata = {
                "namespace": record["namespace"],
                "doc_id": doc_id,
                "entity_type": entity_kind,
            }
            getattr(backend, f"{entity_kind}_upsert")(
                ids=[entity_id],
                documents=[document],
                metadatas=[metadata],
                embeddings=None,
            )
            reference_metadata = {
                **metadata,
                "insertion_method": record["insertion_method"],
                entity_key: entity_id,
            }
            getattr(backend, f"{entity_kind}_refs_upsert")(
                ids=[f"{entity_id}::reference"],
                documents=[json.dumps({entity_key: entity_id})],
                metadatas=[reference_metadata],
                embeddings=None,
            )

    document_node_ids = [
        record["id"]
        for record in fixture["nodes"]
        if record["namespace"] == namespace
    ]
    backend.node_docs_upsert(
        ids=[f"{node_id}::document-reference" for node_id in document_node_ids],
        documents=[json.dumps({"node_id": node_id}) for node_id in document_node_ids],
        metadatas=[
            {"namespace": namespace, "doc_id": doc_id, "node_id": node_id}
            for node_id in document_node_ids
        ],
        embeddings=None,
    )
    document_edge_ids = [
        record["id"]
        for record in fixture["edges"]
        if record["namespace"] == namespace
    ]
    backend.edge_endpoints_upsert(
        ids=[f"{edge_id}::src::node::source-node" for edge_id in document_edge_ids],
        documents=[json.dumps({"edge_id": edge_id}) for edge_id in document_edge_ids],
        metadatas=[
            {"namespace": namespace, "doc_id": doc_id, "edge_id": edge_id}
            for edge_id in document_edge_ids
        ],
        embeddings=None,
    )
    backend.document_upsert(
        ids=[doc_id],
        documents=[fixture["source_text"]],
        metadatas=[{"namespace": namespace, "doc_id": doc_id}],
        embeddings=None,
    )

    rust_store = RustEnginePostgresMetaStore(dsn=pg_dsn, schema=pg_schema)
    try:
        rust_store.ensure_initialized()
        python_engine = SimpleNamespace(
            backend=backend,
            metadata=None,
            namespace=namespace,
            kg_graph_type="knowledge",
            node_docs_collection=object(),
        )
        python_reader = ReadSubsystem(python_engine)
        python_engine.read = python_reader
        python_engine.extract = ExtractSubsystem(python_engine)
        monkeypatch.setattr(python_reader, "_rust_postgres_projection_selected", lambda: False)
        python_results = {
            "node": python_reader.list_nodes_with_ref_filter(
                doc_id,
                where={"namespace": namespace, "insertion_method": insertion_method},
            ),
            "edge": python_reader.list_edges_with_ref_filter(
                doc_id,
                where={"namespace": namespace, "insertion_method": insertion_method},
            ),
        }
        python_fallback_ids = {
            "node": python_reader.ids_with_insertion_method(
                kind="node",
                insertion_method=insertion_method,
                ids=["node-other-method"],
                doc_id=doc_id,
            ),
            "edge": python_reader.ids_with_insertion_method(
                kind="edge",
                insertion_method=insertion_method,
                ids=["edge-other-method"],
                doc_id=doc_id,
            ),
        }
        python_document_ids = {
            "node": python_reader.node_ids_by_doc(doc_id),
            "edge": python_reader.edge_ids_by_doc(doc_id),
        }
        source_node = build_entity_node(node_id="context-node", doc_id=doc_id)
        source_span = source_node.mentions[0].spans[0]
        source_span.insertion_method = insertion_method
        source_span.page_number = 1
        source_span.start_char = 4
        source_span.end_char = 8
        source_span.excerpt = fixture["expected_context"]
        python_contexts = python_reader.extract_reference_contexts(
            source_node, window_chars=fixture["context_window_chars"]
        )

        rust_engine = SimpleNamespace(
            backend=backend,
            metadata=rust_store,
            namespace=namespace,
            kg_graph_type="knowledge",
        )
        rust_reader = ReadSubsystem(rust_engine)
        rust_engine.read = rust_reader
        rust_engine.extract = ExtractSubsystem(rust_engine)
        monkeypatch.setattr(rust_reader, "_rust_postgres_projection_selected", lambda: True)
        monkeypatch.setenv("KOGWISTAR_IMPL_META_STORE", "rust")

        def reject_python_backend(**_kwargs: object) -> None:
            raise AssertionError("Rust-selected reference read called Python backend")

        for method in (
            "node_refs_get",
            "edge_refs_get",
            "node_get",
            "edge_get",
            "document_get",
        ):
            monkeypatch.setattr(backend, method, reject_python_backend)

        rust_results = {
            "node": rust_reader.list_nodes_with_ref_filter(
                doc_id,
                where={"namespace": namespace, "insertion_method": insertion_method},
            ),
            "edge": rust_reader.list_edges_with_ref_filter(
                doc_id,
                where={"namespace": namespace, "insertion_method": insertion_method},
            ),
        }
        rust_fallback_ids = {
            "node": rust_reader.ids_with_insertion_method(
                kind="node",
                insertion_method=insertion_method,
                ids=["node-other-method"],
                doc_id=doc_id,
            ),
            "edge": rust_reader.ids_with_insertion_method(
                kind="edge",
                insertion_method=insertion_method,
                ids=["edge-other-method"],
                doc_id=doc_id,
            ),
        }
        rust_document_ids = {
            "node": rust_reader.node_ids_by_doc(doc_id),
            "edge": rust_reader.edge_ids_by_doc(doc_id),
        }
        rust_contexts = rust_reader.extract_reference_contexts(
            source_node, window_chars=fixture["context_window_chars"]
        )

        for entity_kind, expected_ids in fixture["expected_ids"].items():
            python_entities = python_results[entity_kind]
            rust_entities = rust_results[entity_kind]
            assert [item.id for item in python_entities] == expected_ids
            assert [item.id for item in rust_entities] == expected_ids
            for python_entity, rust_entity in zip(python_entities, rust_entities, strict=True):
                assert python_entity == rust_entity
                span = rust_entity.mentions[0].spans[0]
                assert span.doc_id == doc_id
                assert span.insertion_method == insertion_method
        assert python_fallback_ids == rust_fallback_ids == {
            "node": ["node-other-method"],
            "edge": ["edge-other-method"],
        }
        assert python_document_ids == rust_document_ids == fixture["expected_document_ids"]
        assert rust_contexts == python_contexts
        assert rust_contexts[0]["context"] == fixture["expected_context"]
    finally:
        rust_store.close()


def test_incident_edge_lookup_is_canonical_and_joins_postgres_transaction(
    tmp_path: Path, sa_engine, pg_schema, monkeypatch
) -> None:
    import json

    from sqlalchemy import text

    if sa_engine is None or pg_schema is None:
        pytest.skip("PostgreSQL fixtures are unavailable")
    dim = 8
    backend = PgVectorBackend(engine=sa_engine, embedding_dim=dim, schema=pg_schema)
    backend.ensure_schema()
    eng = GraphKnowledgeEngine(
        persist_directory=str(tmp_path / "incident_edges_pg"),
        embedding_function=_dummy_embed(dim),
        backend=backend,
    )
    eng._backend_uow = PostgresUnitOfWork(engine=sa_engine)

    left = _make_node(summary="left", label="left", doc_id="incident-doc")
    middle = _make_node(summary="middle", label="middle", doc_id="incident-doc")
    right = _make_node(summary="right", label="right", doc_id="incident-doc")
    eng.write.add_node(left)
    eng.write.add_node(middle)
    eng.write.add_node(right)

    ordinary = _make_edge(
        src=left.safe_get_id(),
        tgt=middle.safe_get_id(),
        relation="ordinary",
        doc_id="incident-doc",
    )
    single_endpoint = _make_edge(
        src=left.safe_get_id(),
        tgt=middle.safe_get_id(),
        relation="single_endpoint",
        doc_id="incident-doc",
    )
    single_endpoint.target_ids = []
    eng.write.add_edge(ordinary)
    eng.write.add_edge(single_endpoint)

    hyperedge = _make_edge(
        src=middle.safe_get_id(),
        tgt=right.safe_get_id(),
        relation="hyperedge",
        doc_id="incident-doc",
    )
    hyperedge.source_edge_ids = [ordinary.safe_get_id()]
    hyperedge.target_edge_ids = [ordinary.safe_get_id()]
    eng.write.add_edge(hyperedge)

    raw_incident = backend.edge_get_by_endpoint(
        endpoint_id=left.safe_get_id(), endpoint_type="node"
    )
    assert ordinary.safe_get_id() in raw_incident["ids"], raw_incident
    edge_table = backend.edges.name
    explain_sql = text(
        f"""EXPLAIN SELECT id FROM "{pg_schema}"."{edge_table}"
        WHERE ((metadata ->> 'source_ids')::jsonb) @> CAST(:endpoint AS jsonb)
           OR ((metadata ->> 'target_ids')::jsonb) @> CAST(:endpoint AS jsonb)"""
    )
    with sa_engine.begin() as connection:
        connection.execute(text("SET LOCAL enable_seqscan = off"))
        plan = connection.execute(
            explain_sql, {"endpoint": json.dumps([left.safe_get_id()])}
        ).scalars().all()
    assert any(
        f"idx_{edge_table}_source_ids_gin" in str(line)
        or f"idx_{edge_table}_target_ids_gin" in str(line)
        for line in plan
    ), plan
    backend.edge_endpoints_delete(where={"edge_id": ordinary.safe_get_id()})
    by_left = eng.read.get_incident_edges(left.safe_get_id())
    assert {edge.safe_get_id() for edge in by_left} == {
        ordinary.safe_get_id(),
        single_endpoint.safe_get_id(),
    }
    by_edge = eng.read.get_incident_edges(
        ordinary.safe_get_id(), endpoint_type="edge"
    )
    assert [edge.safe_get_id() for edge in by_edge] == [hyperedge.safe_get_id()]

    from kogwistar.engine_core.rust_postgres_session import RustEnginePostgresMetaStore
    from kogwistar.engine_core.subsystems.read import ReadSubsystem

    class NoPythonReadFallback:
        def edge_endpoints_get(self, **_values):
            raise AssertionError("Rust-selected read crossed into Python backend")

        def edge_get_by_endpoint(self, **_values):
            raise AssertionError("Rust-selected read crossed into Python backend")

    no_python_backend = NoPythonReadFallback()
    no_python_backend.edge_endpoints = backend.edge_endpoints
    with monkeypatch.context() as rust_selectors:
        rust_selectors.setenv("KOGWISTAR_IMPL_META_STORE", "rust")
        rust_metadata = RustEnginePostgresMetaStore(
            dsn=sa_engine.url.render_as_string(hide_password=False), schema=pg_schema
        )
        rust_reader = ReadSubsystem(
            SimpleNamespace(
                metadata=rust_metadata,
                backend=no_python_backend,
                namespace="default",
                kg_graph_type="knowledge",
                _resolve_redirect_chain=lambda *, initial_items, **_values: initial_items,
                _filter_items_by_resolve_mode=lambda items, _mode: items,
            )
        )
        python_endpoint_rows = backend.edge_endpoints_get(
            where={"doc_id": "incident-doc"},
            include=["documents", "metadatas"],
            limit=100,
        )
        rust_endpoint_rows = rust_reader.get_edge_endpoints(
            where={"doc_id": "incident-doc"},
            include=["documents", "metadatas"],
            limit=100,
        )
        assert set(rust_endpoint_rows["ids"]) == set(python_endpoint_rows["ids"])
        assert sorted(rust_endpoint_rows["documents"]) == sorted(
            python_endpoint_rows["documents"]
        )
        assert sorted(
            json.dumps(metadata, sort_keys=True)
            for metadata in rust_endpoint_rows["metadatas"]
        ) == sorted(
            json.dumps(metadata, sort_keys=True)
            for metadata in python_endpoint_rows["metadatas"]
        )
        other_namespace_reader = ReadSubsystem(
            SimpleNamespace(
                metadata=rust_metadata,
                backend=no_python_backend,
                namespace="other-namespace",
                kg_graph_type="knowledge",
            )
        )
        assert other_namespace_reader.get_edge_endpoints(
            where={"doc_id": "incident-doc"},
            include=["documents", "metadatas"],
            limit=100,
        )["ids"] == []
        rust_by_left = rust_reader.get_incident_edges(left.safe_get_id())
        assert {edge.safe_get_id() for edge in rust_by_left} == {
            ordinary.safe_get_id(),
            single_endpoint.safe_get_id(),
        }
        rust_by_edge = rust_reader.get_incident_edges(
            ordinary.safe_get_id(), endpoint_type="edge"
        )
        assert [edge.safe_get_id() for edge in rust_by_edge] == [
            hyperedge.safe_get_id()
        ]

    transient = _make_edge(
        src=left.safe_get_id(),
        tgt=right.safe_get_id(),
        relation="transaction-local",
        doc_id="incident-doc",
    )
    with pytest.raises(RuntimeError, match="rollback probe"):
        with eng.uow():
            eng.write.add_edge(transient)
            inside_transaction = eng.read.get_incident_edges(right.safe_get_id())
            assert transient.safe_get_id() in {
                edge.safe_get_id() for edge in inside_transaction
            }
            raise RuntimeError("rollback probe")

    after_rollback = eng.read.get_incident_edges(right.safe_get_id())
    assert transient.safe_get_id() not in {
        edge.safe_get_id() for edge in after_rollback
    }

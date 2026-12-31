"""Regression coverage for namespace isolation on graph projection reads.

The reported failure mode was a bare ``get_nodes(limit=500)`` inside a scoped
namespace returning workspace-global rows, so background curation selected
nothing. The Rust-selected projection read always isolates by namespace through
``GraphScope``; the Python backends have no namespace column and therefore have
to carry the isolation as a metadata equality filter. These tests pin that the
Python read path does so as well.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

from kogwistar.engine_core.engine import (
    GraphKnowledgeEngine,
    effective_namespace,
    scoped_namespace,
)
from kogwistar.engine_core.models import Edge
from kogwistar.engine_core.subsystems.read import ReadSubsystem
from kogwistar.engine_core.where_filter import compose_namespace_where
from tests._helpers.fake_backend import build_fake_backend
from tests._helpers.graph_builders import build_entity_node, mk_document_grounding

pytestmark = pytest.mark.core


def _make_engine() -> tuple[GraphKnowledgeEngine, Path]:
    test_db_dir = Path.cwd() / ".tmp_namespace_reads" / str(uuid.uuid4())
    test_db_dir.mkdir(parents=True, exist_ok=True)
    engine = GraphKnowledgeEngine(
        persist_directory=str(test_db_dir),
        backend_factory=build_fake_backend,
        kg_graph_type="base_kg",
    )
    return engine, test_db_dir


def _write_nodes(engine: GraphKnowledgeEngine, namespace: str, prefix: str) -> None:
    with scoped_namespace(engine, namespace):
        for index in range(3):
            engine.write.add_node(
                build_entity_node(
                    node_id=f"{prefix}::{index}",
                    doc_id=f"doc::{prefix}",
                    metadata={"graph_space": prefix},
                )
            )


def test_scoped_node_scan_excludes_other_namespaces() -> None:
    engine, test_db_dir = _make_engine()
    try:
        _write_nodes(engine, "ws:demo:g:source", "source")
        _write_nodes(engine, "ws:demo:g:base_kg", "base")
        _write_nodes(engine, "ws:demo:g:curated_kg", "curated")

        with scoped_namespace(engine, "ws:demo:g:curated_kg"):
            selected = engine.read.get_nodes(limit=500)

        assert sorted(str(node.id) for node in selected) == [
            "curated::0",
            "curated::1",
            "curated::2",
        ]
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)


def test_scoped_node_scan_isolates_each_namespace() -> None:
    engine, test_db_dir = _make_engine()
    try:
        for namespace, prefix in (
            ("ws:demo:g:source", "source"),
            ("ws:demo:g:base_kg", "base"),
            ("ws:demo:g:curated_kg", "curated"),
        ):
            _write_nodes(engine, namespace, prefix)

        for namespace, prefix in (
            ("ws:demo:g:source", "source"),
            ("ws:demo:g:base_kg", "base"),
            ("ws:demo:g:curated_kg", "curated"),
        ):
            with scoped_namespace(engine, namespace):
                selected = engine.read.get_nodes(limit=500)
            assert {str(node.id).split("::")[0] for node in selected} == {prefix}
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)


def test_default_namespace_scan_stays_unfiltered() -> None:
    engine, test_db_dir = _make_engine()
    try:
        _write_nodes(engine, "ws:demo:g:source", "source")
        _write_nodes(engine, "ws:demo:g:curated_kg", "curated")

        selected = engine.read.get_nodes(limit=500)

        assert {str(node.id).split("::")[0] for node in selected} == {
            "source",
            "curated",
        }
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)


def test_scoped_edge_scan_excludes_other_namespaces() -> None:
    engine, test_db_dir = _make_engine()
    try:
        _write_nodes(engine, "ws:demo:g:source", "source")
        _write_nodes(engine, "ws:demo:g:curated_kg", "curated")
        with scoped_namespace(engine, "ws:demo:g:curated_kg"):
            engine.write.add_edge(
                Edge(
                    id="edge::curated",
                    label="curated link",
                    type="relationship",
                    summary="curated link",
                    relation="next_page",
                    source_ids=["curated::0"],
                    target_ids=["curated::1"],
                    source_edge_ids=[],
                    target_edge_ids=[],
                    doc_id="doc::curated",
                    mentions=[mk_document_grounding("doc::curated")],
                    metadata={"graph_space": "curated"},
                    level_from_root=0,
                )
            )
        with scoped_namespace(engine, "ws:demo:g:source"):
            engine.write.add_edge(
                Edge(
                    id="edge::source",
                    label="source link",
                    type="relationship",
                    summary="source link",
                    relation="next_page",
                    source_ids=["source::0"],
                    target_ids=["source::1"],
                    source_edge_ids=[],
                    target_edge_ids=[],
                    doc_id="doc::source",
                    mentions=[mk_document_grounding("doc::source")],
                    metadata={"graph_space": "source"},
                    level_from_root=0,
                )
            )

        with scoped_namespace(engine, "ws:demo:g:curated_kg"):
            selected = engine.read.get_edges(limit=500)

        assert [str(edge.id) for edge in selected] == ["edge::curated"]
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        (None, {"namespace": "ws:demo:g:curated_kg"}),
        (
            {"graph_space": "curated_kg"},
            {"$and": [{"graph_space": "curated_kg"}, {"namespace": "ws:demo:g:curated_kg"}]},
        ),
        (
            {"$and": [{"graph_space": "curated_kg"}]},
            {
                "$and": [
                    {"graph_space": "curated_kg"},
                    {"namespace": "ws:demo:g:curated_kg"},
                ]
            },
        ),
    ],
)
def test_namespace_scoped_where_composes_filters(where, expected) -> None:
    assert compose_namespace_where(where, "ws:demo:g:curated_kg") == expected


def test_namespace_scoped_where_preserves_legacy_default_and_explicit_namespace() -> None:
    assert compose_namespace_where(None, "default") is None
    assert compose_namespace_where({"graph_space": "x"}, "default") == {
        "graph_space": "x"
    }
    assert compose_namespace_where(
        {"namespace": "ws:other:g:source"}, "ws:demo:g:curated_kg"
    ) == {"namespace": "ws:other:g:source"}
    assert compose_namespace_where(None, "") is None


def test_scoped_where_reads_the_engine_namespace() -> None:
    reader = ReadSubsystem.__new__(ReadSubsystem)
    reader._e = type(
        "_Engine", (), {"namespace": "ws:demo:g:curated_kg"}
    )()  # type: ignore[attr-defined]
    assert reader._scoped_where({"graph_space": "curated_kg"}) == {
        "$and": [{"graph_space": "curated_kg"}, {"namespace": "ws:demo:g:curated_kg"}]
    }


def test_effective_namespace_reports_the_base_namespace_outside_any_scope() -> None:
    engine, test_db_dir = _make_engine()
    try:
        assert effective_namespace(engine) == "default"
        assert engine.namespace == "default"
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)


def test_effective_namespace_follows_the_ambient_scope() -> None:
    engine, test_db_dir = _make_engine()
    try:
        with scoped_namespace(engine, "ws:demo:g:curated_kg"):
            # ``scoped_namespace`` rebinds the subsystems instead of mutating the
            # engine, so the base attribute keeps reporting ``default``.
            assert engine.namespace == "default"
            assert effective_namespace(engine) == "ws:demo:g:curated_kg"
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)


def test_effective_namespace_is_the_namespace_the_write_subsystem_stamps() -> None:
    engine, test_db_dir = _make_engine()
    try:
        with scoped_namespace(engine, "ws:demo:g:curated_kg"):
            engine.write.add_node(
                build_entity_node(
                    node_id="stamped::0",
                    doc_id="doc::stamped",
                    metadata={},
                )
            )
            stored = engine.read.get_nodes(ids=["stamped::0"])
        assert [str(node.id) for node in stored] == ["stamped::0"]
        assert stored[0].metadata["namespace"] == "ws:demo:g:curated_kg"
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)


def _mk_cross_namespace_edge(edge_id: str, source_ids: list[str], target_ids: list[str]) -> Edge:
    return Edge(
        id=edge_id,
        label="grouping link",
        type="relationship",
        summary="grouping link",
        relation="member_of_document",
        source_ids=source_ids,
        target_ids=target_ids,
        source_edge_ids=[],
        target_edge_ids=[],
        doc_id="doc::grouping",
        mentions=[mk_document_grounding("doc::grouping")],
        metadata={"graph_space": "curated_kg"},
        level_from_root=0,
    )


def test_cross_namespace_edge_write_succeeds_and_scans_stay_isolated() -> None:
    """Regression: curated grouping edges may reference source-space pages.

    The endpoint contract is structural and namespace-agnostic, so a write
    under ``curated_kg`` whose endpoints live in ``source`` must succeed;
    projection scans must still isolate by namespace.
    """
    engine, test_db_dir = _make_engine()
    try:
        _write_nodes(engine, "ws:demo:g:source", "source")
        _write_nodes(engine, "ws:demo:g:curated_kg", "curated")

        with scoped_namespace(engine, "ws:demo:g:curated_kg"):
            engine.write.add_edge(
                _mk_cross_namespace_edge(
                    "edge::cross", ["source::0"], ["curated::0"]
                )
            )
            stored_edges = engine.read.get_edges(limit=500)
            stored_nodes = engine.read.get_nodes(limit=500)

        assert [str(edge.id) for edge in stored_edges] == ["edge::cross"]
        assert {str(node.id).split("::")[0] for node in stored_nodes} == {"curated"}
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)


def test_classify_endpoint_id_resolves_ids_from_other_namespaces() -> None:
    """Regression: adjudication classifies id kind, not namespace visibility.

    ``classify_endpoint_id`` must resolve ids that live in a different graph
    space than the ambient namespace, matching the unscoped backend primitive
    contract (see ``adjudicate.AdjudicateSubsystem._backend_entity_exists``).
    """
    engine, test_db_dir = _make_engine()
    try:
        _write_nodes(engine, "ws:demo:g:source", "source")
        with scoped_namespace(engine, "ws:demo:g:source"):
            engine.write.add_edge(
                _mk_cross_namespace_edge("edge::source", ["source::0"], ["source::1"])
            )

        with scoped_namespace(engine, "ws:demo:g:curated_kg"):
            assert engine._classify_endpoint_id("source::0") == "node"
            assert engine._classify_endpoint_id("edge::source") == "edge"
            with pytest.raises(ValueError):
                engine._classify_endpoint_id("nowhere::9")
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)


def test_assert_endpoints_exist_allows_cross_namespace_endpoints() -> None:
    """Regression: the structural endpoint check is namespace-agnostic.

    ``assert_endpoints_exist`` must accept endpoints stored under another
    graph space, and must still reject ids that exist nowhere.
    """
    engine, test_db_dir = _make_engine()
    try:
        _write_nodes(engine, "ws:demo:g:source", "source")

        with scoped_namespace(engine, "ws:demo:g:curated_kg"):
            engine.persist.assert_endpoints_exist(
                _mk_cross_namespace_edge(
                    "edge::pending", ["source::0"], ["source::1"]
                )
            )
            with pytest.raises(ValueError):
                engine.persist.assert_endpoints_exist(
                    _mk_cross_namespace_edge(
                        "edge::missing", ["source::0"], ["nowhere::9"]
                    )
                )
    finally:
        shutil.rmtree(test_db_dir, ignore_errors=True)

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kogwistar.provenance import (
    PageRegionLocatorV1,
    ProvenanceDocumentV1,
    ProvenanceIncompleteError,
    ProvenancePrincipal,
    ProvenanceRecordV1,
    ProvenanceReferenceV1,
    ProvenanceResolver,
    ProvenanceSnapshot,
    ProvenanceStepV1,
    RedactionEventV1,
    TemporalIntervalLocatorV1,
    parse_provenance_reference,
    parser_pointer_reference,
)


def _ref(value: str) -> ProvenanceReferenceV1:
    return parse_provenance_reference(value)


def _record(
    value: str,
    *,
    visibility: str = "public",
    lifecycle: str = "active",
    owner_id: str | None = None,
) -> ProvenanceRecordV1:
    return ProvenanceRecordV1(
        reference=_ref(value),
        label=value,
        metadata={"visibility": visibility, "owner_id": owner_id},
        lifecycle=lifecycle,
    )


def _step(source: str, target: str, relation: str = "summarizes") -> ProvenanceStepV1:
    return ProvenanceStepV1(from_ref=_ref(source), to_ref=_ref(target), relation=relation)


def test_bare_node_preserves_append_only_identity() -> None:
    reference = _ref("node-123")

    assert reference.kind == "graph_node"
    assert reference.id == "node-123"
    assert reference.source_revision_id is None

    view = ProvenanceResolver(ProvenanceSnapshot(records=[_record("node-123")])).resolve(
        "node-123", principal=ProvenancePrincipal("alice")
    )

    assert view.complete is True
    assert view.items[0].reference is not None
    assert view.items[0].reference.id == "node-123"
    assert view.items[0].lifecycle == "active"


def test_node_id_uri_is_internal_not_http() -> None:
    reference = _ref("node-id://ws/facts/node/node-123")

    assert reference.kind == "graph_node"
    assert reference.id == "node-123"
    assert reference.workspace_id == "ws"
    assert reference.graph_space == "facts"
    assert reference.raw_ref == "node-id://ws/facts/node/node-123"


def test_node_id_scheme_underscore_is_opaque() -> None:
    assert _ref("node_id://ws/facts/node/node-123").kind == "opaque"


def test_legacy_document_conversation_workflow_and_external_forms() -> None:
    assert _ref("document/doc-1").kind == "document"
    assert _ref("document_collection/doc-1").kind == "collection"
    conversation = _ref("conversation/c1#node-9")
    assert conversation.graph_space == "conversation"
    assert conversation.fragment == "node-9"
    assert _ref("workflow/_wf:run-1").graph_space == "workflow"
    assert _ref("doc://doc-1#cluster-7").source_cluster_id == "cluster-7"
    assert _ref("https://example.test/a#span").kind == "external_resource"
    assert _ref("file:///C:/private/report.pdf").kind == "external_resource"


def test_unknown_and_dummy_refs_are_opaque() -> None:
    for value in ("N/A", "doc://doc-1#UNKNOWN", "doc://doc-1#synthetic", "not a reference"):
        reference = _ref(value)
        assert reference.kind == "opaque"
        assert reference.raw_ref == value

    view = ProvenanceResolver(ProvenanceSnapshot()).resolve("N/A", principal=ProvenancePrincipal("alice"), view="external")
    assert view.items[0].reference is None
    assert "N/A" not in view.model_dump_json()


def test_parser_pointer_converts_inclusive_end_and_validates_revision() -> None:
    digest = hashlib.sha256(b"Alpha").hexdigest()
    reference = parser_pointer_reference(
        {
            "source_cluster_id": "cluster-1",
            "start_char": 0,
            "end_char": 4,
            "verbatim_text": "Alpha",
        },
        document_id="doc-1",
        source_revision_id="rev-1",
        revision_document_id="doc-1:rev-1",
        source_digest=digest,
    )
    document = ProvenanceDocumentV1(reference=reference, text="Alpha")
    snapshot = ProvenanceSnapshot(records=[_record("doc-1")], documents=[document])

    view = ProvenanceResolver(snapshot).resolve(reference, principal=ProvenancePrincipal("alice"))

    assert view.complete is True
    assert view.items[0].reference is not None
    assert view.items[0].reference.locator is not None
    assert view.items[0].reference.locator.end_char == 5
    assert view.items[0].reference.locator.excerpt == "Alpha"


def test_revision_mismatch_does_not_fall_back_to_latest() -> None:
    reference = parser_pointer_reference(
        {"source_cluster_id": "cluster-1", "start_char": 0, "end_char": 4},
        document_id="doc-1",
        source_revision_id="rev-1",
        revision_document_id="doc-1:rev-1",
        source_digest=hashlib.sha256(b"Alpha").hexdigest(),
    )
    snapshot = ProvenanceSnapshot(
        records=[_record("doc-1")],
        documents=[ProvenanceDocumentV1(reference=reference, text="Bob")],
    )

    view = ProvenanceResolver(snapshot).resolve(reference, principal=ProvenancePrincipal("alice"))

    assert view.complete is False
    assert view.items[0].status == "unresolved"
    assert view.items[0].resolution_detail == "source_digest_mismatch"


def test_internal_view_resolves_summary_dag_and_dedupes_terminal() -> None:
    snapshot = ProvenanceSnapshot(
        records=[_record(value) for value in ("summary", "s1", "s2", "doc-a")],
        steps=[
            _step("summary", "s1"),
            _step("summary", "s2"),
            _step("s1", "doc-a"),
            _step("s2", "doc-a"),
        ],
    )

    view = ProvenanceResolver(snapshot).resolve("summary", principal=ProvenancePrincipal("alice"))

    doc_items = [item for item in view.items if item.reference and item.reference.id == "doc-a"]
    assert len(doc_items) == 1
    assert doc_items[0].direct is False
    assert len(view.items) == 4
    assert view.complete is True


def test_structural_edges_are_not_followed_as_lineage() -> None:
    snapshot = ProvenanceSnapshot(
        records=[_record("a"), _record("b")],
        steps=[_step("a", "b", relation="related_to")],
    )

    view = ProvenanceResolver(snapshot).resolve("a", principal=ProvenancePrincipal("alice"))

    assert len(view.items) == 1
    assert view.complete is True


def test_cycle_and_cross_workspace_are_explicit() -> None:
    snapshot = ProvenanceSnapshot(
        records=[_record("a"), _record("b")],
        steps=[_step("a", "b"), _step("b", "a")],
    )
    view = ProvenanceResolver(snapshot).resolve("a", principal=ProvenancePrincipal("alice"))
    assert view.complete is False
    assert any(item.status == "cycle" for item in view.items)

    cross = _ref("node-id://other/facts/node/a")
    view = ProvenanceResolver(snapshot).resolve(cross, principal=ProvenancePrincipal("alice"), view="external")
    assert view.items[0].status == "cross_workspace"
    assert view.items[0].reference is None

    private_cycle = ProvenanceSnapshot(
        records=[_record("a"), _record("b", visibility="private")],
        steps=[_step("a", "b"), _step("b", "a")],
    )
    external = ProvenanceResolver(private_cycle).resolve("a", principal=ProvenancePrincipal("alice"), view="external")
    assert "private:b" not in external.model_dump_json()


def test_truncation_is_deterministic_and_complete_false() -> None:
    snapshot = ProvenanceSnapshot(
        records=[_record("root"), _record("b"), _record("a")],
        steps=[_step("root", "b"), _step("root", "a")],
    )
    resolver = ProvenanceResolver(snapshot, max_steps=1)

    first = resolver.resolve("root", principal=ProvenancePrincipal("alice"))
    second = resolver.resolve("root", principal=ProvenancePrincipal("alice"))

    assert first.truncated is True
    assert first.complete is False
    assert [item.reference.id for item in first.items if item.reference] == ["root", "a"]
    assert first.model_dump() == second.model_dump()


def test_external_view_redacts_private_sources_and_keeps_public() -> None:
    snapshot = ProvenanceSnapshot(
        records=[
            _record("derived", visibility="projection"),
            _record("private:a", visibility="private"),
            _record("public:b", visibility="public"),
        ],
        steps=[_step("derived", "private:a", "derived_from"), _step("derived", "public:b", "derived_from")],
    )

    view = ProvenanceResolver(snapshot).resolve("derived", principal=ProvenancePrincipal("alice"), view="external")
    serialized = view.model_dump_json()

    assert view.visible_source_count == 1
    assert view.redacted_source_count == 1
    assert view.complete is False
    assert "public:b" in serialized
    assert "private:a" not in serialized
    assert any(item.redaction_token for item in view.items)


def test_public_derived_artifact_does_not_declassify_private_source() -> None:
    snapshot = ProvenanceSnapshot(
        records=[_record("public-summary"), _record("private:a", visibility="private")],
        steps=[_step("public-summary", "private:a", "derived_from")],
    )

    view = ProvenanceResolver(snapshot).resolve("public-summary", principal=ProvenancePrincipal("alice"), view="external")

    assert view.items[0].reference is not None
    assert view.redacted_source_count == 1
    assert view.complete is False


def test_existing_redact_event_id_is_used_without_new_history() -> None:
    private = _ref("private:a")
    snapshot = ProvenanceSnapshot(
        records=[_record("derived"), _record("private:a", visibility="private")],
        steps=[_step("derived", "private:a", "derived_from")],
        redaction_events=[RedactionEventV1(event_id="redact-event-7", target=private)],
    )

    view = ProvenanceResolver(snapshot).resolve("derived", principal=ProvenancePrincipal("alice"), view="external")

    assert view.items[-1].redaction_token == "redact-event-7"
    assert len(snapshot.redaction_events) == 1


def test_multiple_private_owners_redact_independently() -> None:
    snapshot = ProvenanceSnapshot(
        records=[
            _record("summary"),
            _record("private:a", visibility="private", owner_id="alice"),
            _record("private:b", visibility="private", owner_id="bob"),
        ],
        steps=[_step("summary", "private:a"), _step("summary", "private:b")],
    )

    view = ProvenanceResolver(snapshot).resolve("summary", principal=ProvenancePrincipal("alice"), view="external")

    assert view.visible_source_count == 1
    assert view.redacted_source_count == 1
    assert "private:a" in view.model_dump_json()
    assert "private:b" not in view.model_dump_json()


def test_missing_tombstoned_and_redirect_lifecycle() -> None:
    snapshot = ProvenanceSnapshot(
        records=[
            _record("root"),
            _record("old", lifecycle="tombstoned"),
            _record("redirected", lifecycle="redirected"),
        ],
        steps=[_step("root", "missing"), _step("root", "old"), _step("root", "redirected")],
    )

    view = ProvenanceResolver(snapshot).resolve("root", principal=ProvenancePrincipal("alice"))
    by_id = {item.reference.id if item.reference else "missing": item for item in view.items}

    assert by_id["missing"].status == "unresolved"
    assert by_id["old"].lifecycle == "tombstoned"
    assert by_id["redirected"].lifecycle == "redirected"

    external = ProvenanceResolver(snapshot).resolve("root", principal=ProvenancePrincipal("alice"), view="external")
    assert all(item.reference is None or item.reference.id != "missing" for item in external.items)


def test_require_complete_fails_closed() -> None:
    snapshot = ProvenanceSnapshot(
        records=[_record("derived"), _record("private:a", visibility="private")],
        steps=[_step("derived", "private:a", "derived_from")],
    )

    with pytest.raises(ProvenanceIncompleteError) as exc_info:
        ProvenanceResolver(snapshot).resolve(
            "derived", principal=ProvenancePrincipal("alice"), view="external", require_complete=True
        )

    assert exc_info.value.view.redacted_source_count == 1


def test_view_digest_is_principal_scoped_and_legacy_shape_stays_parseable() -> None:
    snapshot = ProvenanceSnapshot(
        records=[_record("root"), _record("private:a", visibility="private", owner_id="alice")],
        steps=[_step("root", "private:a")],
    )
    resolver = ProvenanceResolver(snapshot)

    alice = resolver.resolve("root", principal=ProvenancePrincipal("alice"), view="external")
    bob = resolver.resolve("root", principal=ProvenancePrincipal("bob"), view="external")
    restored = type(alice).model_validate_json(alice.model_dump_json())

    assert alice.view_digest != bob.view_digest
    assert restored.model_dump() == alice.model_dump()
    assert restored.items[0].reference is not None
    assert restored.items[0].reference.raw_ref is None
    assert all(
        item.reference.raw_ref is None
        for item in restored.items
        if item.reference is not None
    )


def test_multimodal_locators_survive_projection() -> None:
    page_reference = ProvenanceReferenceV1(
        kind="external_resource",
        id="https://media.test/page.png",
        locator=PageRegionLocatorV1(
            page_number=2,
            printed_page_label="ii",
            bbox={"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0, "coordinate_system": "relative"},
        ),
    )
    temporal_reference = ProvenanceReferenceV1(
        kind="external_resource",
        id="https://media.test/a.mp4",
        locator=TemporalIntervalLocatorV1(start_ms=0, end_ms=1250),
    )
    snapshot = ProvenanceSnapshot(
        records=[
            ProvenanceRecordV1(reference=page_reference, label="page", metadata={"visibility": "public"}),
            ProvenanceRecordV1(reference=temporal_reference, label="video", metadata={"visibility": "public"}),
        ],
        steps=[
            ProvenanceStepV1(
                from_ref=page_reference,
                to_ref=temporal_reference,
                relation="has_source_evidence",
            )
        ],
    )

    view = ProvenanceResolver(snapshot).resolve(page_reference, principal=ProvenancePrincipal("alice"), view="external")

    assert view.complete is True
    assert view.items[0].reference.locator.kind == "page_region"
    assert view.items[1].reference.locator.kind == "temporal_interval"
    assert view.items[0].public_uri == "https://media.test/page.png"


def test_shared_reference_forms_match_golden_fixture() -> None:
    fixture_path = Path(__file__).parents[2] / "contracts" / "golden" / "provenance-reference-forms-v1.json"
    cases = json.loads(fixture_path.read_text(encoding="utf-8"))

    for case in cases:
        reference = _ref(case["value"])
        for key in ("kind", "id", "workspace_id", "graph_space", "source_cluster_id", "fragment"):
            if key in case:
                assert getattr(reference, key) == case[key], case["value"]

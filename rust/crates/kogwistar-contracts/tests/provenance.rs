use kogwistar_contracts::{
    ProvenanceError, ProvenancePrincipal, ProvenanceRecordV1, ProvenanceResolver,
    ProvenanceSnapshot, ProvenanceStepV1, RedactionEventV1, ReferenceKind, ViewKind,
    parse_provenance_reference,
};
use serde_json::{Value, json};

fn record(value: &str, visibility: &str) -> ProvenanceRecordV1 {
    ProvenanceRecordV1::new(
        parse_provenance_reference(value),
        value.to_owned(),
        json!({"visibility": visibility}),
    )
}

fn step(source: &str, target: &str, relation: &str) -> ProvenanceStepV1 {
    ProvenanceStepV1::new(
        parse_provenance_reference(source),
        parse_provenance_reference(target),
        relation,
    )
}

#[test]
fn bare_node_preserves_identity() {
    let reference = parse_provenance_reference("node-123");
    assert_eq!(reference.kind, ReferenceKind::GraphNode);
    assert_eq!(reference.id, "node-123");
    assert!(reference.source_revision_id.is_none());

    let snapshot =
        ProvenanceSnapshot::new(vec![record("node-123", "public")], vec![], vec![], vec![]);
    let view = ProvenanceResolver::new(snapshot)
        .resolve(
            &reference,
            &ProvenancePrincipal::new("alice"),
            ViewKind::Internal,
            false,
        )
        .unwrap();
    assert!(view.complete);
    assert_eq!(view.items[0].reference.as_ref().unwrap().id, "node-123");
}

#[test]
fn node_id_uri_is_internal() {
    let reference = parse_provenance_reference("node-id://ws/facts/node/node-123");
    assert_eq!(reference.kind, ReferenceKind::GraphNode);
    assert_eq!(reference.workspace_id.as_deref(), Some("ws"));
    assert_eq!(reference.graph_space.as_deref(), Some("facts"));
    assert_eq!(
        reference.raw_ref.as_deref(),
        Some("node-id://ws/facts/node/node-123")
    );
    assert_eq!(reference.public_uri(), None);
}

#[test]
fn reference_forms_match_shared_golden_fixture() {
    let fixture: Vec<Value> = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../../contracts/golden/provenance-reference-forms-v1.json"
    )))
    .unwrap();
    for case in fixture {
        let reference = parse_provenance_reference(case["value"].as_str().unwrap());
        assert_eq!(reference.kind.as_str(), case["kind"].as_str().unwrap());
        assert_eq!(reference.id, case["id"].as_str().unwrap());
        for key in [
            "workspace_id",
            "graph_space",
            "source_cluster_id",
            "fragment",
        ] {
            if let Some(expected) = case.get(key).and_then(Value::as_str) {
                assert_eq!(
                    reference.optional_string(key).as_deref(),
                    Some(expected),
                    "{}",
                    case["value"]
                );
            }
        }
    }
}

#[test]
fn summary_dag_is_bounded_and_deduplicated() {
    let snapshot = ProvenanceSnapshot::new(
        vec![
            record("summary", "public"),
            record("s1", "public"),
            record("s2", "public"),
            record("doc-a", "public"),
        ],
        vec![
            step("summary", "s1", "summarizes"),
            step("summary", "s2", "summarizes"),
            step("s1", "doc-a", "summarizes"),
            step("s2", "doc-a", "summarizes"),
        ],
        vec![],
        vec![],
    );

    let view = ProvenanceResolver::new(snapshot)
        .resolve(
            &parse_provenance_reference("summary"),
            &ProvenancePrincipal::new("alice"),
            ViewKind::Internal,
            false,
        )
        .unwrap();

    assert_eq!(view.items.len(), 4);
    assert_eq!(
        view.items
            .iter()
            .filter(|item| item
                .reference
                .as_ref()
                .is_some_and(|reference| reference.id == "doc-a"))
            .count(),
        1
    );
    assert!(view.complete);
}

#[test]
fn structural_edges_are_not_lineage() {
    let snapshot = ProvenanceSnapshot::new(
        vec![record("a", "public"), record("b", "public")],
        vec![step("a", "b", "related_to")],
        vec![],
        vec![],
    );
    let view = ProvenanceResolver::new(snapshot)
        .resolve(
            &parse_provenance_reference("a"),
            &ProvenancePrincipal::new("alice"),
            ViewKind::Internal,
            false,
        )
        .unwrap();
    assert_eq!(view.items.len(), 1);
}

#[test]
fn external_view_redacts_private_sources() {
    let snapshot = ProvenanceSnapshot::new(
        vec![
            record("derived", "projection"),
            record("private:a", "private"),
            record("public:b", "public"),
        ],
        vec![
            step("derived", "private:a", "derived_from"),
            step("derived", "public:b", "derived_from"),
        ],
        vec![],
        vec![],
    );
    let view = ProvenanceResolver::new(snapshot)
        .resolve(
            &parse_provenance_reference("derived"),
            &ProvenancePrincipal::new("alice"),
            ViewKind::External,
            false,
        )
        .unwrap();
    let serialized = serde_json::to_string(&view).unwrap();

    assert_eq!(view.visible_source_count, 1);
    assert_eq!(view.redacted_source_count, 1);
    assert!(!view.complete);
    assert!(serialized.contains("public:b"));
    assert!(!serialized.contains("private:a"));
}

#[test]
fn existing_redact_event_id_is_reused() {
    let private = parse_provenance_reference("private:a");
    let snapshot = ProvenanceSnapshot::new(
        vec![record("derived", "public"), record("private:a", "private")],
        vec![step("derived", "private:a", "derived_from")],
        vec![],
        vec![RedactionEventV1::new("redact-event-7", private)],
    );
    let view = ProvenanceResolver::new(snapshot)
        .resolve(
            &parse_provenance_reference("derived"),
            &ProvenancePrincipal::new("alice"),
            ViewKind::External,
            false,
        )
        .unwrap();
    assert_eq!(
        view.items.last().unwrap().redaction_token.as_deref(),
        Some("redact-event-7")
    );
}

#[test]
fn require_complete_fails_closed() {
    let snapshot = ProvenanceSnapshot::new(
        vec![record("derived", "public"), record("private:a", "private")],
        vec![step("derived", "private:a", "derived_from")],
        vec![],
        vec![],
    );
    let result = ProvenanceResolver::new(snapshot).resolve(
        &parse_provenance_reference("derived"),
        &ProvenancePrincipal::new("alice"),
        ViewKind::External,
        true,
    );
    assert!(matches!(result, Err(ProvenanceError::Incomplete(_))));
}

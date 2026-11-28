use kogwistar_agent::{OntologyCatalogEntryV1, OntologyCatalogProvider, rank_semantic_candidates};
use kogwistar_contracts::OntologyPackageV1;
use std::collections::BTreeMap;

fn provider(package_json: &str) -> OntologyCatalogProvider {
    OntologyCatalogProvider::new(
        OntologyPackageV1::from_json(package_json).unwrap(),
        Some("tenant-a".to_owned()),
        Some("project-7".to_owned()),
    )
}

// Python: kogwistar/agent/ontology.py::OntologyCatalogProvider.catalog_entries
#[test]
fn ontology_provider_projects_python_compatible_catalog_fields() {
    let package_json =
        include_str!("../../../../contracts/ontology/fixtures/ontology-package-v1.json");
    let entries = provider(package_json).catalog_entries();
    let thing = entries.iter().find(|entry| entry.name == "Thing").unwrap();

    assert_eq!(thing.logical_id, "interop:Thing");
    assert_eq!(thing.provider_id, "ontology:interop");
    assert_eq!(thing.provider_local_id, "Thing");
    assert_eq!(thing.kind, "ontology_class");
    assert_eq!(thing.provider_version, "1.0.0");
    assert_eq!(thing.version, "1.0.0");
    assert_eq!(
        thing.source_fingerprint,
        "818fc29ebb90dc3ef6b8f2b120953a9edd34092f5511eceaef5d3d376d9c537c"
    );
    assert_eq!(thing.tenant_id.as_deref(), Some("tenant-a"));
    assert_eq!(thing.project_id.as_deref(), Some("project-7"));
    assert_eq!(thing.metadata["descriptor_id"], "Thing");
    assert_eq!(thing.metadata["descriptor_kind"], "ontology_class");
}

// Python: tests/ontology/test_ontology_contracts.py::test_catalog_acl_filters_before_semantic_ranking
#[test]
fn ontology_catalog_acl_filters_candidates_before_semantic_ranking() {
    let package_json =
        include_str!("../../../../contracts/ontology/fixtures/ontology-package-v1.json");
    let mut entries = provider(package_json).catalog_entries();
    for entry in &mut entries {
        entry.semantic_ready = true;
    }
    let mut ranked_names = Vec::new();
    let ranked = rank_semantic_candidates(
        &entries,
        "thing",
        "alice",
        |entry: &OntologyCatalogEntryV1, principal| principal == "alice" && entry.name != "Thing",
        |_query, candidates| {
            ranked_names.extend(candidates.iter().map(|entry| entry.name.clone()));
            candidates
                .iter()
                .map(|entry| (entry.logical_id.clone(), 1.0))
                .collect::<BTreeMap<_, _>>()
        },
    );

    assert!(!ranked_names.iter().any(|name| name == "Thing"));
    assert!(ranked.iter().all(|result| result.entry.name != "Thing"));
    assert!(ranked.iter().all(|result| result.score == 1.0));
}

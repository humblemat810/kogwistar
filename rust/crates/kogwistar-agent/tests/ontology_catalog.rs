use kogwistar_agent::{
    CatalogSearchMode, CatalogSearchOptions, OntologyCatalogEntryV1, OntologyCatalogProvider,
    search_catalog_entries, search_durable_catalog_entries,
};
use kogwistar_contracts::OntologyPackageV1;
use kogwistar_store::{NamedProjection, ProjectionReadStore};
use kogwistar_store_memory::InMemoryStore;
use kogwistar_store_postgres::PostgresStore;
use kogwistar_store_sqlite::SqliteStore;
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

fn fixture_provider(package_json: &str) -> OntologyCatalogProvider {
    OntologyCatalogProvider::new(
        OntologyPackageV1::from_json(package_json).unwrap(),
        Some("tenant-a".to_owned()),
        Some("project-7".to_owned()),
    )
}

fn search_entry(
    logical_id: &str,
    name: &str,
    summary: &str,
    scope: Option<&str>,
    semantic_ready: bool,
    aliases: &[&str],
) -> OntologyCatalogEntryV1 {
    OntologyCatalogEntryV1 {
        logical_id: logical_id.to_owned(),
        provider_id: "ontology:test".to_owned(),
        provider_local_id: logical_id.to_owned(),
        kind: "ontology_class".to_owned(),
        name: name.to_owned(),
        provider_version: "1.0.0".to_owned(),
        summary: summary.to_owned(),
        version: "1.0.0".to_owned(),
        source_fingerprint: "fixture".to_owned(),
        revision: 1,
        group_ids: vec![],
        group_parent_ids: vec![],
        tags: vec![],
        aliases: aliases.iter().map(|alias| (*alias).to_owned()).collect(),
        required_capabilities: vec![],
        scope: scope.map(str::to_owned),
        tenant_id: None,
        project_id: None,
        semantic_ready,
        metadata: serde_json::Value::Null,
        extra: BTreeMap::new(),
    }
}

fn search_options(mode: CatalogSearchMode, scope: Option<&str>) -> CatalogSearchOptions<'_> {
    CatalogSearchOptions {
        principal: "alice",
        scope,
        tenant_id: None,
        project_id: None,
        acl_enabled: true,
        mode,
        limit: 20,
    }
}

fn projection_signature(rows: &[NamedProjection]) -> BTreeMap<String, serde_json::Value> {
    rows.iter()
        .map(|row| {
            (
                row.key.clone(),
                serde_json::json!({
                    "namespace": row.namespace,
                    "payload": row.payload,
                    "last_authoritative_seq": row.last_authoritative_seq,
                    "last_materialized_seq": row.last_materialized_seq,
                    "projection_schema_version": row.projection_schema_version,
                    "materialization_status": row.materialization_status,
                }),
            )
        })
        .collect()
}

fn disposable_postgres_schema() -> String {
    format!(
        "ontology_catalog_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )
}

async fn drop_postgres_schema(dsn: &str, schema: &str) {
    let (client, connection) = tokio_postgres::connect(dsn, tokio_postgres::NoTls)
        .await
        .unwrap();
    tokio::spawn(async move {
        let _ = connection.await;
    });
    client
        .batch_execute(&format!("DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"))
        .await
        .unwrap();
}

// Python: kogwistar/agent/ontology.py::OntologyCatalogProvider.catalog_entries
#[test]
fn ontology_provider_projects_python_compatible_catalog_fields() {
    let package_json =
        include_str!("../../../../contracts/ontology/fixtures/ontology-package-v1.json");
    let entries = fixture_provider(package_json).catalog_entries();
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
    let mut entries = fixture_provider(package_json).catalog_entries();
    for entry in &mut entries {
        entry.semantic_ready = true;
    }
    entries
        .iter_mut()
        .find(|entry| entry.name != "Thing")
        .unwrap()
        .semantic_ready = false;
    let mut options = search_options(CatalogSearchMode::Semantic, None);
    options.tenant_id = Some("tenant-a");
    options.project_id = Some("project-7");
    let acl = |entry: &OntologyCatalogEntryV1, principal: &str| {
        principal == "alice" && entry.name != "Thing"
    };
    let ranker = |_query: &str, candidates: &[OntologyCatalogEntryV1]| {
        assert!(
            candidates
                .iter()
                .all(|entry| entry.name != "Thing" && entry.semantic_ready)
        );
        Ok(candidates
            .iter()
            .map(|entry| (entry.logical_id.clone(), 1.0))
            .collect::<BTreeMap<_, _>>())
    };
    let ranked = search_catalog_entries(&entries, "thing", &options, &acl, Some(&ranker));

    assert!(!ranked.iter().any(|result| result.entry.name == "Thing"));
    assert!(ranked.iter().all(|result| result.match_kind == "semantic"));
    assert!(ranked.iter().all(|result| result.score == 1.0));
}

// Python: tests/agent/test_agent_phase0_2.py::test_catalog_applies_acl_scope_group_and_lexical_fallback
#[test]
fn ontology_catalog_search_applies_acl_scope_and_exact_alias_rules() {
    let entries = vec![
        search_entry(
            "skill:deploy",
            "deploy",
            "deploy safely",
            Some("project-a"),
            false,
            &["release"],
        ),
        search_entry(
            "skill:private",
            "private",
            "private note",
            Some("private"),
            false,
            &[],
        ),
    ];
    let options = search_options(CatalogSearchMode::Lexical, Some("project-a"));
    let acl = |entry: &OntologyCatalogEntryV1, _principal: &str| entry.name != "private";
    let no_ranker = None;

    let exact = search_catalog_entries(&entries, " RELEASE ", &options, &acl, no_ranker);
    assert_eq!(exact.len(), 1);
    assert_eq!(exact[0].entry.logical_id, "skill:deploy");
    assert_eq!(exact[0].match_kind, "exact");
    assert!(search_catalog_entries(&entries, "private", &options, &acl, None).is_empty());
    let no_scope = search_options(CatalogSearchMode::Lexical, None);
    assert!(search_catalog_entries(&entries, "deploy", &no_scope, &acl, None).is_empty());
}

// Python: tests/agent/test_agent_phase0_2.py::test_catalog_supports_bm25_alias_and_graph_group_projection
#[test]
fn ontology_catalog_search_matches_python_lexical_and_bm25_modes() {
    let entries = vec![search_entry(
        "skill:deploy",
        "deploy service",
        "deploy service safely",
        None,
        false,
        &["rollout"],
    )];
    let acl = |_entry: &OntologyCatalogEntryV1, _principal: &str| true;
    let lexical = search_options(CatalogSearchMode::Lexical, None);
    let exact = search_catalog_entries(&entries, "rollout", &lexical, &acl, None);
    assert_eq!(exact[0].match_kind, "exact");
    assert_eq!(
        search_catalog_entries(&entries, "deploy s", &lexical, &acl, None)[0].match_kind,
        "prefix"
    );
    assert_eq!(
        search_catalog_entries(&entries, "service safely", &lexical, &acl, None)[0].match_kind,
        "lexical"
    );
    assert_eq!(
        search_catalog_entries(&entries, "ely", &lexical, &acl, None)[0].match_kind,
        "partial"
    );
    let bm25 = search_options(CatalogSearchMode::Bm25, None);
    let bm25_result = search_catalog_entries(&entries, "safely", &bm25, &acl, None);
    assert_eq!(bm25_result[0].match_kind, "bm25");
    assert!(bm25_result[0].score > 0.0);
}

// Python: tests/agent/test_agent_phase0_2.py::test_catalog_semantic_mode_falls_back_when_ranker_is_unavailable
#[test]
fn ontology_catalog_semantic_search_falls_back_to_bm25_without_ranker_result() {
    let entries = vec![search_entry(
        "skill:ready",
        "ready",
        "deploy service safely",
        None,
        true,
        &[],
    )];
    let options = search_options(CatalogSearchMode::Semantic, None);
    let acl = |_entry: &OntologyCatalogEntryV1, _principal: &str| true;
    let unavailable =
        |_query: &str, _entries: &[OntologyCatalogEntryV1]| Err("ranker unavailable".to_owned());
    let failed = search_catalog_entries(&entries, "deploy", &options, &acl, Some(&unavailable));
    assert_eq!(failed[0].entry.logical_id, "skill:ready");
    assert_eq!(failed[0].match_kind, "bm25");

    let no_scores = |_query: &str, _entries: &[OntologyCatalogEntryV1]| Ok(BTreeMap::new());
    let empty = search_catalog_entries(&entries, "deploy", &options, &acl, Some(&no_scores));
    assert_eq!(empty[0].match_kind, "bm25");
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#catalog_entry_visible; python=kogwistar/agent/catalog.py#CatalogStore._visible; fixture=contracts/ontology/fixtures/catalog-global-visibility-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_catalog_global_extra_field_matches_shared_visibility_fixture; python_test=tests/ontology/test_ontology_contracts.py#test_catalog_global_extra_field_matches_shared_visibility_fixture
#[test]
fn ontology_catalog_global_extra_field_matches_shared_visibility_fixture() {
    let entries: Vec<OntologyCatalogEntryV1> = serde_json::from_str(include_str!(
        "../../../../contracts/ontology/fixtures/catalog-global-visibility-v1.json"
    ))
    .unwrap();
    assert_eq!(
        serde_json::to_value(&entries[0]).unwrap()["is_global"],
        true
    );

    let options = search_options(CatalogSearchMode::Lexical, None);
    let acl = |_entry: &OntologyCatalogEntryV1, _principal: &str| true;
    let results = search_catalog_entries(&entries, "shared resource", &options, &acl, None);
    assert_eq!(
        results
            .iter()
            .map(|result| result.entry.logical_id.as_str())
            .collect::<Vec<_>>(),
        ["catalog:shared"]
    );
}

// Python: tests/ontology/test_ontology_contracts.py::test_durable_catalog_search_refreshes_and_enforces_store_scope
#[tokio::test]
async fn ontology_catalog_durable_search_reads_persisted_current_rows_and_checks_scope() {
    let package_json =
        include_str!("../../../../contracts/ontology/fixtures/ontology-package-v1.json");
    let memory = InMemoryStore::default();
    fixture_provider(package_json)
        .ingest(&memory)
        .await
        .unwrap();
    let mut options = search_options(CatalogSearchMode::Lexical, None);
    options.tenant_id = Some("tenant-a");
    options.project_id = Some("project-7");
    let acl = |_entry: &OntologyCatalogEntryV1, _principal: &str| true;
    let results = search_durable_catalog_entries(
        &memory,
        "Thing",
        Some("tenant-a"),
        Some("project-7"),
        &options,
        &acl,
        None,
    )
    .await
    .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].entry.logical_id, "interop:Thing");

    options.tenant_id = Some("tenant-b");
    assert!(
        search_durable_catalog_entries(
            &memory,
            "Thing",
            Some("tenant-a"),
            Some("project-7"),
            &options,
            &acl,
            None,
        )
        .await
        .unwrap()
        .is_empty()
    );

    let database = std::env::temp_dir().join(format!(
        "kogwistar-ontology-search-{}-{}.sqlite",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let sqlite = SqliteStore::open(&database).unwrap();
    fixture_provider(package_json)
        .ingest(&sqlite)
        .await
        .unwrap();
    drop(sqlite);
    let reopened = SqliteStore::open(&database).unwrap();
    let mut reopened_options = search_options(CatalogSearchMode::Lexical, None);
    reopened_options.tenant_id = Some("tenant-a");
    reopened_options.project_id = Some("project-7");
    let reopened_results = search_durable_catalog_entries(
        &reopened,
        "Thing",
        Some("tenant-a"),
        Some("project-7"),
        &reopened_options,
        &acl,
        None,
    )
    .await
    .unwrap();
    assert_eq!(reopened_results, results);
    drop(reopened);
    std::fs::remove_file(database).unwrap();
}

#[tokio::test]
async fn ontology_catalog_durable_search_uses_live_postgres_projection_store() {
    let Ok(dsn) = std::env::var("KOGWISTAR_TEST_PG_DSN") else {
        return;
    };
    let schema = disposable_postgres_schema();
    let postgres = PostgresStore::from_dsn(&dsn, &schema).unwrap();
    postgres.ensure_schema().await.unwrap();
    let package_json =
        include_str!("../../../../contracts/ontology/fixtures/ontology-package-v1.json");
    fixture_provider(package_json)
        .ingest(&postgres)
        .await
        .unwrap();

    let mut options = search_options(CatalogSearchMode::Lexical, None);
    options.tenant_id = Some("tenant-a");
    options.project_id = Some("project-7");
    let acl = |_entry: &OntologyCatalogEntryV1, _principal: &str| true;
    let results = search_durable_catalog_entries(
        &postgres,
        "Thing",
        Some("tenant-a"),
        Some("project-7"),
        &options,
        &acl,
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        results
            .iter()
            .map(|result| result.entry.logical_id.as_str())
            .collect::<Vec<_>>(),
        ["interop:Thing"]
    );

    drop(postgres);
    drop_postgres_schema(&dsn, &schema).await;
}

// Python: tests/ontology/test_ontology_contracts.py::test_ontology_provider_ingest_persists_and_reloads_shared_fixture
#[tokio::test]
async fn ontology_provider_ingest_writes_python_catalog_rows() {
    let package_json =
        include_str!("../../../../contracts/ontology/fixtures/ontology-package-v1.json");
    let store = InMemoryStore::default();
    let provider = fixture_provider(package_json);

    let entries = provider.ingest(&store).await.unwrap();
    let rows = store
        .named_projections("agent_catalog:tenant=value:tenant-a:project=value:project-7")
        .await
        .unwrap();

    assert_eq!(entries.len(), 3);
    assert_eq!(rows.len(), entries.len() * 2);
    let thing_row = rows
        .iter()
        .find(|row| {
            row.payload["record_kind"] == "catalog_revision"
                && row.payload["logical_id"] == "interop:Thing"
        })
        .unwrap();
    assert_eq!(thing_row.materialization_status, "ready");
    assert_eq!(thing_row.last_authoritative_seq, 1);
    assert_eq!(thing_row.last_materialized_seq, 1);
    assert_eq!(thing_row.payload["entry"]["logical_id"], "interop:Thing");
    assert_eq!(thing_row.payload["entry"]["revision"], 1);
    assert_eq!(
        thing_row.payload["entry"]["group_ids"],
        serde_json::json!([])
    );
    assert_eq!(thing_row.payload["entry"]["scope"], serde_json::Value::Null);
    let pointer = rows
        .iter()
        .find(|row| {
            row.payload["record_kind"] == "catalog_current"
                && row.payload["logical_id"] == "interop:Thing"
        })
        .unwrap();
    assert_eq!(pointer.payload["current_revision"], 1);

    let database = std::env::temp_dir().join(format!(
        "kogwistar-ontology-{}-{}.sqlite",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let sqlite = SqliteStore::open(&database).unwrap();
    fixture_provider(package_json)
        .ingest(&sqlite)
        .await
        .unwrap();
    let sqlite_rows = sqlite
        .named_projections("agent_catalog:tenant=value:tenant-a:project=value:project-7")
        .await
        .unwrap();
    assert_eq!(sqlite_rows.len(), 6);
    assert_eq!(
        projection_signature(&sqlite_rows),
        projection_signature(&rows)
    );
    drop(sqlite);
    let reopened = SqliteStore::open(&database).unwrap();
    let reopened_rows = reopened
        .named_projections("agent_catalog:tenant=value:tenant-a:project=value:project-7")
        .await
        .unwrap();
    assert_eq!(
        projection_signature(&reopened_rows),
        projection_signature(&rows)
    );
    drop(reopened);
    std::fs::remove_file(database).unwrap();

    if let Ok(dsn) = std::env::var("KOGWISTAR_TEST_PG_DSN") {
        let schema = disposable_postgres_schema();
        let postgres = PostgresStore::from_dsn(&dsn, &schema).unwrap();
        postgres.ensure_schema().await.unwrap();
        fixture_provider(package_json)
            .ingest(&postgres)
            .await
            .unwrap();
        let postgres_rows = postgres
            .named_projections("agent_catalog:tenant=value:tenant-a:project=value:project-7")
            .await
            .unwrap();
        assert_eq!(
            projection_signature(&postgres_rows),
            projection_signature(&rows)
        );
        drop(postgres);
        drop_postgres_schema(&dsn, &schema).await;
    }
}

// Python: tests/ontology/test_ontology_contracts.py::test_ontology_provider_ingest_is_idempotent_and_scope_isolated
#[tokio::test]
async fn ontology_provider_ingest_is_idempotent_and_scope_isolated() {
    let package_json =
        include_str!("../../../../contracts/ontology/fixtures/ontology-package-v1.json");
    let store = InMemoryStore::default();
    let first = fixture_provider(package_json);

    first.ingest(&store).await.unwrap();
    first.ingest(&store).await.unwrap();
    let first_scope = store
        .named_projections("agent_catalog:tenant=value:tenant-a:project=value:project-7")
        .await
        .unwrap();
    assert_eq!(first_scope.len(), 6);
    assert_eq!(
        first_scope
            .iter()
            .filter(|row| row.payload["record_kind"] == "catalog_current")
            .count(),
        3
    );

    for (tenant_id, project_id) in [("tenant-b", "project-7"), ("tenant-a", "project-8")] {
        let other_scope = OntologyCatalogProvider::new(
            OntologyPackageV1::from_json(package_json).unwrap(),
            Some(tenant_id.to_owned()),
            Some(project_id.to_owned()),
        );
        other_scope.ingest(&store).await.unwrap();
        let namespace =
            format!("agent_catalog:tenant=value:{tenant_id}:project=value:{project_id}");
        assert_eq!(store.named_projections(&namespace).await.unwrap().len(), 6);
    }
    assert_eq!(
        store
            .named_projections("agent_catalog:tenant=value:tenant-a:project=value:project-7")
            .await
            .unwrap()
            .len(),
        6
    );

    let sqlite = SqliteStore::open(":memory:").unwrap();
    let sqlite_provider = fixture_provider(package_json);
    sqlite_provider.ingest(&sqlite).await.unwrap();
    sqlite_provider.ingest(&sqlite).await.unwrap();
    for (tenant_id, project_id) in [
        ("tenant-a", "project-7"),
        ("tenant-b", "project-7"),
        ("tenant-a", "project-8"),
    ] {
        let scoped = OntologyCatalogProvider::new(
            OntologyPackageV1::from_json(package_json).unwrap(),
            Some(tenant_id.to_owned()),
            Some(project_id.to_owned()),
        );
        if tenant_id != "tenant-a" || project_id != "project-7" {
            scoped.ingest(&sqlite).await.unwrap();
        }
        let namespace =
            format!("agent_catalog:tenant=value:{tenant_id}:project=value:{project_id}");
        assert_eq!(sqlite.named_projections(&namespace).await.unwrap().len(), 6);
    }

    if let Ok(dsn) = std::env::var("KOGWISTAR_TEST_PG_DSN") {
        let schema = disposable_postgres_schema();
        let postgres = PostgresStore::from_dsn(&dsn, &schema).unwrap();
        postgres.ensure_schema().await.unwrap();
        let postgres_provider = fixture_provider(package_json);
        postgres_provider.ingest(&postgres).await.unwrap();
        postgres_provider.ingest(&postgres).await.unwrap();
        for (tenant_id, project_id) in [
            ("tenant-a", "project-7"),
            ("tenant-b", "project-7"),
            ("tenant-a", "project-8"),
        ] {
            let scoped = OntologyCatalogProvider::new(
                OntologyPackageV1::from_json(package_json).unwrap(),
                Some(tenant_id.to_owned()),
                Some(project_id.to_owned()),
            );
            if tenant_id != "tenant-a" || project_id != "project-7" {
                scoped.ingest(&postgres).await.unwrap();
            }
            let namespace =
                format!("agent_catalog:tenant=value:{tenant_id}:project=value:{project_id}");
            assert_eq!(
                postgres.named_projections(&namespace).await.unwrap().len(),
                6
            );
        }
        drop(postgres);
        drop_postgres_schema(&dsn, &schema).await;
    }
}

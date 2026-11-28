use kogwistar_agent::{OntologyCatalogEntryV1, OntologyCatalogProvider, rank_semantic_candidates};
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

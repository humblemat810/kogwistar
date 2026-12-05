#![cfg(feature = "native")]

//! Differential parity test: the PGlite backend and the Postgres backend must
//! agree on the kogwistar store contract.
//!
//! Both stores implement the same traits, so the same helper drives both and
//! the assertions compare the observable results. This is the parity evidence
//! for the browser path: the Rust that runs in the browser is the same Rust,
//! over the same SQL contract, and it must behave like the Postgres backend.

use kogwistar_store::{
    EventReadStore, EventWriteStore, GraphProjectionWriteStore, GraphRecord, NamedProjection,
    NamedProjectionWrite, NewEntityEvent, ProjectionReadStore, ProjectionWriteStore, ReplayCursor,
    StoreError, StoreResult,
};
use kogwistar_store_pglite::store::PgliteStore;
use kogwistar_store_pglite::transport::tcp::PgliteTcpTransport;
use kogwistar_store_postgres::PostgresStore;
use serde_json::{Map, Value};

/// The event and projection contract both backends must satisfy.
trait ContractStore:
    EventReadStore
    + EventWriteStore
    + ProjectionReadStore
    + ProjectionWriteStore
    + GraphProjectionWriteStore
{
}

impl<T> ContractStore for T where
    T: EventReadStore
        + EventWriteStore
        + ProjectionReadStore
        + ProjectionWriteStore
        + GraphProjectionWriteStore
{
}

async fn run_contract<S: ContractStore>(store: &S, namespace: &str) -> StoreResult<ContractReport> {
    store
        .append_entity_event(
            namespace,
            NewEntityEvent {
                event_id: "parity-event-1".to_owned(),
                entity_kind: "node".to_owned(),
                entity_id: "parity-node-1".to_owned(),
                op: "ADD".to_owned(),
                payload: serde_json::json!({"label": "Parity", "kind": "node"}),
            },
        )
        .await?;
    let replayed = store.replay_events(namespace, 0, 10).await?;
    let latest = store.latest_event_seq(namespace).await?;
    let cursor = store
        .advance_replay_cursor(namespace, "parity-consumer", latest)
        .await?;

    let mut payload = Map::new();
    payload.insert(
        "reducer".to_owned(),
        Value::String("entity_event_v1".to_owned()),
    );
    payload.insert("last_seq".to_owned(), Value::Number(latest.into()));
    payload.insert("entities".to_owned(), Value::Object(Map::new()));
    store
        .replace_named_projection(
            namespace,
            "parity-projection",
            NamedProjectionWrite {
                payload,
                last_authoritative_seq: latest,
                last_materialized_seq: latest,
                projection_schema_version: 1,
                materialization_status: "materialized".to_owned(),
            },
        )
        .await?;
    let projection = store
        .named_projection(namespace, "parity-projection")
        .await?;
    let projections = store.named_projections(namespace).await?;

    let mut metadata = Map::new();
    metadata.insert("namespace".to_owned(), Value::String(namespace.to_owned()));
    store
        .upsert_graph_projection_record(
            namespace,
            "node",
            GraphRecord {
                id: "parity-node-1".to_owned(),
                document: Some("{}".to_owned()),
                metadata,
                embedding: Some(vec![1.0, 0.0, 0.0]),
            },
        )
        .await?;

    Ok(ContractReport {
        replayed: replayed
            .into_iter()
            .map(|event| {
                (
                    event.seq,
                    event.event_id.clone(),
                    event.entity_kind.clone(),
                    event.entity_id.clone(),
                    event.op.clone(),
                    event.payload.clone(),
                )
            })
            .collect(),
        latest,
        cursor,
        projection,
        projection_count: projections.len(),
    })
}

#[derive(Debug, PartialEq)]
struct ContractReport {
    replayed: Vec<(i64, String, String, String, String, Value)>,
    latest: i64,
    cursor: ReplayCursor,
    projection: Option<NamedProjection>,
    projection_count: usize,
}

fn schema(label: &str) -> String {
    format!("kogwistar_parity_{label}_{}", std::process::id())
}

#[tokio::test]
#[ignore = "requires KOGWISTAR_TEST_PG_DSN and PGLITE_DSN"]
async fn pglite_and_postgres_agree_on_the_store_contract() -> Result<(), Box<dyn std::error::Error>>
{
    // The test is opt-in: when it is selected explicitly it has to fail
    // without its databases, instead of reporting a green no-op.
    let postgres_dsn = std::env::var("KOGWISTAR_TEST_PG_DSN")
        .expect("set KOGWISTAR_TEST_PG_DSN for the PGlite and Postgres parity test");
    let pglite_dsn = std::env::var("PGLITE_DSN")
        .expect("set PGLITE_DSN for the PGlite and Postgres parity test");

    let postgres_schema = schema("postgres");
    let pglite_schema = schema("pglite");

    let postgres = PostgresStore::from_dsn(&postgres_dsn, &postgres_schema)?;
    postgres.ensure_schema().await?;

    let pglite_transport = PgliteTcpTransport::connect(&pglite_dsn).await?;
    let pglite = PgliteStore::new(&pglite_schema, pglite_transport)?;
    pglite.ensure_schema(3).await?;

    let postgres_report = run_contract(&postgres, "parity").await?;
    let pglite_report = run_contract(&pglite, "parity").await?;

    assert_eq!(postgres_report.replayed, pglite_report.replayed);
    assert_eq!(postgres_report.latest, pglite_report.latest);
    assert_eq!(postgres_report.cursor, pglite_report.cursor);
    assert_eq!(
        postgres_report.projection_count,
        pglite_report.projection_count
    );
    let postgres_projection = postgres_report.projection.expect("postgres projection");
    let pglite_projection = pglite_report.projection.expect("pglite projection");
    assert_eq!(postgres_projection.payload, pglite_projection.payload);
    assert_eq!(
        postgres_projection.last_authoritative_seq,
        pglite_projection.last_authoritative_seq
    );
    assert_eq!(
        postgres_projection.last_materialized_seq,
        pglite_projection.last_materialized_seq
    );
    assert_eq!(
        postgres_projection.projection_schema_version,
        pglite_projection.projection_schema_version
    );
    assert_eq!(
        postgres_projection.materialization_status,
        pglite_projection.materialization_status
    );
    Ok(())
}

#[tokio::test]
async fn pglite_rejects_a_cross_namespace_event_id_collision()
-> Result<(), Box<dyn std::error::Error>> {
    let Ok(pglite_dsn) = std::env::var("PGLITE_DSN") else {
        eprintln!("environment-blocked: PGLITE_DSN is not set; this case did not run");
        return Ok(());
    };
    let pglite_schema = schema("collision");
    let pglite_transport = PgliteTcpTransport::connect(&pglite_dsn).await?;
    let pglite = PgliteStore::new(&pglite_schema, pglite_transport)?;
    pglite.ensure_schema(3).await?;
    let event = NewEntityEvent {
        event_id: "shared-event-id".to_owned(),
        entity_kind: "node".to_owned(),
        entity_id: "shared-node".to_owned(),
        op: "ADD".to_owned(),
        payload: serde_json::json!({"label": "Shared"}),
    };
    pglite
        .append_entity_event("namespace-a", event.clone())
        .await?;
    let repeated = pglite
        .append_entity_event("namespace-a", event.clone())
        .await?;
    assert!(
        !repeated.inserted,
        "the same event id in one namespace is idempotent"
    );
    let collision = pglite.append_entity_event("namespace-b", event).await;
    assert!(matches!(
        collision,
        Err(StoreError::EventIdNamespaceCollision { .. })
    ));
    Ok(())
}

#![cfg(feature = "native")]

//! Native integration tests for PGlite runtime orchestration contracts.

use kogwistar_store::{
    DocumentProjectionUpsert, DocumentStore, EventPruneStore, EventReadStore, EventWriteStore,
    GraphMutation, GraphMutationBatch, GraphMutationStore, GraphRecord, GraphScope, NewEntityEvent,
    NewIndexJob, ServerRunCreate, ServerRunReadStore, ServerRunUpdate, ServerRunWriteStore,
    WorkflowDesignDeltaWrite, WorkflowDesignHistoryReadStore, WorkflowDesignHistoryWriteStore,
    WorkflowDesignSnapshotWrite,
};
use kogwistar_store_pglite::store::PgliteStore;
use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::transport::tcp::PgliteTcpTransport;

static PG_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test(flavor = "multi_thread")]
async fn server_runs_and_workflow_design_history_round_trip() {
    let _pglite_lock = PG_LOCK.lock().await;
    let Ok(dsn) = std::env::var("PGLITE_DSN") else {
        eprintln!("environment-blocked: PGLITE_DSN is not set; this case did not run");
        return;
    };
    let transport = PgliteTcpTransport::connect(&dsn).await.unwrap();
    let store = PgliteStore::new("pglite_runtime", transport).unwrap();
    store
        .transport()
        .exec("DROP SCHEMA IF EXISTS pglite_runtime CASCADE")
        .await
        .unwrap();
    store.ensure_schema(3).await.unwrap();

    ServerRunWriteStore::create_server_run(
        &store,
        ServerRunCreate {
            run_id: "run-1".to_owned(),
            conversation_id: "conversation-1".to_owned(),
            workflow_id: "workflow-1".to_owned(),
            user_id: Some("user-1".to_owned()),
            user_turn_node_id: "start".to_owned(),
            status: "running".to_owned(),
        },
    )
    .await
    .unwrap();
    let run = ServerRunReadStore::server_run(&store, "run-1")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(run.status, "running");
    assert_eq!(run.cancel_requested, false);

    ServerRunWriteStore::append_server_run_event(
        &store,
        "run-1",
        "workflow.recorded_transition.v1",
        r#"{"transition":1}"#.to_owned(),
    )
    .await
    .unwrap();
    let events = ServerRunReadStore::server_run_events(&store, "run-1", 0, 10)
        .await
        .unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].seq, 1);

    ServerRunWriteStore::update_server_run(
        &store,
        "run-1",
        ServerRunUpdate {
            status: "succeeded".to_owned(),
            assistant_turn_node_id: Some("finish".to_owned()),
            result_json: Some(r#"{"ok":true}"#.to_owned()),
            error_json: None,
            started_at_ms: Some(100),
            finished_at_ms: Some(200),
            cancel_requested: None,
        },
    )
    .await
    .unwrap();
    let run = ServerRunReadStore::server_run(&store, "run-1")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(run.status, "succeeded");
    assert_eq!(run.started_at_ms, Some(100));
    assert_eq!(run.finished_at_ms, Some(200));

    let listed = ServerRunReadStore::server_runs(
        &store,
        Some("succeeded"),
        Some("workflow-1"),
        Some("conversation-1"),
        10,
    )
    .await
    .unwrap();
    assert_eq!(listed.len(), 1);

    WorkflowDesignHistoryWriteStore::put_workflow_design_snapshot(
        &store,
        "workflow-1",
        WorkflowDesignSnapshotWrite {
            version: 2,
            seq: 20,
            payload_json: r#"{"version":2}"#.to_owned(),
            schema_version: 1,
        },
    )
    .await
    .unwrap();
    let snapshot =
        WorkflowDesignHistoryReadStore::workflow_design_snapshot(&store, "workflow-1", 3, 1)
            .await
            .unwrap()
            .unwrap();
    assert_eq!(snapshot.version, 2);

    WorkflowDesignHistoryWriteStore::put_workflow_design_delta(
        &store,
        "workflow-1",
        WorkflowDesignDeltaWrite {
            version: 2,
            prev_version: 1,
            target_seq: 20,
            forward_json: r#"{"forward":true}"#.to_owned(),
            inverse_json: r#"{"inverse":true}"#.to_owned(),
            schema_version: 1,
        },
    )
    .await
    .unwrap();
    let delta = WorkflowDesignHistoryReadStore::workflow_design_delta(&store, "workflow-1", 2, 1)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(delta.prev_version, 1);

    WorkflowDesignHistoryWriteStore::clear_workflow_design_deltas(&store, "workflow-1")
        .await
        .unwrap();
    assert!(
        WorkflowDesignHistoryReadStore::workflow_design_delta(&store, "workflow-1", 2, 1)
            .await
            .unwrap()
            .is_none()
    );
    WorkflowDesignHistoryWriteStore::clear_workflow_design_snapshots(&store, "workflow-1")
        .await
        .unwrap();
    assert!(
        WorkflowDesignHistoryReadStore::workflow_design_snapshot(&store, "workflow-1", 3, 1)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn graph_mutations_are_atomic_and_replay_safe() {
    let _pglite_lock = PG_LOCK.lock().await;
    let Ok(dsn) = std::env::var("PGLITE_DSN") else {
        eprintln!("environment-blocked: PGLITE_DSN is not set; this case did not run");
        return;
    };
    let transport = PgliteTcpTransport::connect(&dsn).await.unwrap();
    let store = PgliteStore::new("pglite_mutation", transport).unwrap();
    store
        .transport()
        .exec("DROP SCHEMA IF EXISTS pglite_mutation CASCADE")
        .await
        .unwrap();
    store.ensure_schema(2).await.unwrap();
    let scope = GraphScope {
        namespace: "mutation-test".to_owned(),
        workspace_id: None,
        graph_space: None,
    };
    let node = kogwistar_store::GraphRecord {
        id: "node-1".to_owned(),
        document: Some(r#"{"id":"node-1"}"#.to_owned()),
        metadata: serde_json::from_str(r#"{"namespace":"mutation-test"}"#).unwrap(),
        embedding: Some(vec![1.0, 0.0]),
    };
    let mutation = GraphMutation {
        scope: scope.clone(),
        table: "gke_nodes".to_owned(),
        entity_kind: "node".to_owned(),
        event_id: "mutation-1".to_owned(),
        op: "REPLACE".to_owned(),
        payload: serde_json::from_str(r#"{"id":"node-1"}"#).unwrap(),
        record: node,
        embedding_dim: 2,
    };
    let applied = GraphMutationStore::apply_graph_mutation(&store, mutation.clone())
        .await
        .unwrap();
    assert!(applied.inserted);
    let replay = GraphMutationStore::apply_graph_mutation(&store, mutation.clone())
        .await
        .unwrap();
    assert!(!replay.inserted);
    assert!(!replay.mutated);

    let mut replacement = mutation.clone();
    replacement.event_id = "mutation-2".to_owned();
    let mut edge = replacement.record.clone();
    edge.id = "edge-1".to_owned();
    edge.metadata = serde_json::from_str(r#"{"namespace":"mutation-test"}"#).unwrap();
    replacement.entity_kind = "edge".to_owned();
    replacement.table = "gke_edges".to_owned();
    replacement.record = edge;
    replacement.payload = serde_json::from_str(r#"{"id":"edge-1"}"#).unwrap();
    let batch = GraphMutationStore::apply_graph_mutations_with_index_jobs_atomic(
        &store,
        GraphMutationBatch {
            mutations: vec![replacement],
            index_jobs: vec![NewIndexJob {
                job_id: "mutation-index-job".to_owned(),
                namespace: "mutation-test".to_owned(),
                entity_kind: "node".to_owned(),
                entity_id: "node-1".to_owned(),
                index_kind: "node_embedding".to_owned(),
                op: "UPSERT".to_owned(),
                payload_json: None,
                max_retries: 2,
            }],
        },
    )
    .await
    .unwrap();
    assert_eq!(batch.len(), 1);
    assert!(batch[0].mutated);

    EventWriteStore::append_entity_event(
        &store,
        "mutation-test",
        NewEntityEvent {
            event_id: "prune-event".to_owned(),
            entity_kind: "node".to_owned(),
            entity_id: "node-prune".to_owned(),
            op: "UPSERT".to_owned(),
            payload: serde_json::from_str(r#"{}"#).unwrap(),
        },
    )
    .await
    .unwrap();
    let pruned = EventPruneStore::prune_entity_events_after(&store, "mutation-test", 2)
        .await
        .unwrap();
    assert_eq!(pruned, 1);
    assert_eq!(
        EventReadStore::latest_event_seq(&store, "mutation-test")
            .await
            .unwrap(),
        2
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn document_projections_scope_and_delete_by_source() {
    let _pglite_lock = PG_LOCK.lock().await;
    let Ok(dsn) = std::env::var("PGLITE_DSN") else {
        eprintln!("environment-blocked: PGLITE_DSN is not set; this case did not run");
        return;
    };
    let transport = PgliteTcpTransport::connect(&dsn).await.unwrap();
    let store = PgliteStore::new("pglite_documents", transport).unwrap();
    store
        .transport()
        .exec("DROP SCHEMA IF EXISTS pglite_documents CASCADE")
        .await
        .unwrap();
    store.ensure_schema(1).await.unwrap();
    let scope = GraphScope {
        namespace: "document-test".to_owned(),
        workspace_id: Some("workspace-1".to_owned()),
        graph_space: None,
    };
    let record = GraphRecord {
        id: "document-1".to_owned(),
        document: Some(r#"{"source":"source-1"}"#.to_owned()),
        metadata: serde_json::from_str(
            r#"{"namespace":"document-test","workspace_id":"workspace-1","doc_id":"source-1"}"#,
        )
        .unwrap(),
        embedding: Some(vec![1.0]),
    };
    DocumentStore::upsert_document_projection(
        &store,
        DocumentProjectionUpsert {
            scope: scope.clone(),
            record,
            embedding_dim: 1,
        },
    )
    .await
    .unwrap();
    assert_eq!(
        DocumentStore::document_projection_ids(
            &store,
            scope.clone(),
            vec!["document-1".to_owned()]
        )
        .await
        .unwrap(),
        vec!["document-1".to_owned()]
    );
    assert_eq!(
        DocumentStore::delete_document_projections_by_source_id(
            &store,
            scope,
            "source-1".to_owned()
        )
        .await
        .unwrap(),
        vec!["document-1".to_owned()]
    );
}

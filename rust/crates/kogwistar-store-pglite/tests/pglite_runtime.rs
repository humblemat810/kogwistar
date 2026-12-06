#![cfg(feature = "native")]

//! Native integration tests for PGlite runtime orchestration contracts.

use kogwistar_store::{
    ServerRunCreate, ServerRunReadStore, ServerRunUpdate, ServerRunWriteStore,
    WorkflowDesignDeltaWrite, WorkflowDesignHistoryReadStore, WorkflowDesignHistoryWriteStore,
    WorkflowDesignSnapshotWrite,
};
use kogwistar_store_pglite::store::PgliteStore;
use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::transport::tcp::PgliteTcpTransport;

#[tokio::test(flavor = "multi_thread")]
async fn server_runs_and_workflow_design_history_round_trip() {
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

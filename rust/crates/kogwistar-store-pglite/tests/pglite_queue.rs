#![cfg(feature = "native")]

//! Native integration tests for PGlite index-job and lane-message contracts.

use kogwistar_store::{
    IndexJobClaimFilter, IndexJobReadStore, IndexJobWriteStore, LaneMessageClaimFilter,
    LaneMessageFilter, LaneMessageReadStore, LaneMessageWriteStore, NewIndexJob,
    NewProjectedLaneMessage,
};
use kogwistar_store_pglite::store::PgliteStore;
use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::transport::tcp::PgliteTcpTransport;

fn index_job(id: &str, index_kind: &str) -> NewIndexJob {
    NewIndexJob {
        job_id: id.to_owned(),
        namespace: "queue-test".to_owned(),
        entity_kind: "node".to_owned(),
        entity_id: "node-1".to_owned(),
        index_kind: index_kind.to_owned(),
        op: "UPSERT".to_owned(),
        payload_json: Some(r#"{"kind":"node"}"#.to_owned()),
        max_retries: 2,
    }
}

fn lane_message(id: &str) -> NewProjectedLaneMessage {
    NewProjectedLaneMessage {
        message_id: id.to_owned(),
        namespace: "queue-test".to_owned(),
        purpose: "runtime".to_owned(),
        inbox_id: "inbox-1".to_owned(),
        conversation_id: "conversation-1".to_owned(),
        recipient_id: "agent".to_owned(),
        sender_id: "user".to_owned(),
        msg_type: "step".to_owned(),
        status: "pending".to_owned(),
        created_at: 100,
        available_at: 100,
        run_id: Some("run-1".to_owned()),
        step_id: Some(id.to_owned()),
        correlation_id: Some("correlation-1".to_owned()),
        payload_json: Some(r#"{"ok":true}"#.to_owned()),
        error_json: None,
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn index_jobs_coalesce_claim_and_accept_results() {
    let Ok(dsn) = std::env::var("PGLITE_DSN") else {
        eprintln!("environment-blocked: PGLITE_DSN is not set; this case did not run");
        return;
    };
    let transport = PgliteTcpTransport::connect(&dsn).await.unwrap();
    let store = PgliteStore::new("pglite_queue", transport).unwrap();
    store
        .transport()
        .exec("DROP SCHEMA IF EXISTS pglite_queue CASCADE")
        .await
        .unwrap();
    store.ensure_schema(3).await.unwrap();

    let first_id = IndexJobWriteStore::enqueue_index_job(&store, index_job("job-a", "alpha"))
        .await
        .unwrap();
    let second_id = IndexJobWriteStore::enqueue_index_job(&store, index_job("job-b", "alpha"))
        .await
        .unwrap();
    assert_eq!(first_id, second_id);
    IndexJobWriteStore::enqueue_index_job(&store, index_job("job-c", "beta"))
        .await
        .unwrap();

    let pending = IndexJobReadStore::index_jobs(
        &store,
        Some("queue-test"),
        Some("PENDING"),
        None,
        None,
        None,
        10,
    )
    .await
    .unwrap();
    assert_eq!(pending.len(), 2);
    assert_eq!(pending[0].job_id, first_id);
    assert_eq!(pending[1].job_id, "job-c");

    let wrong_kind = IndexJobWriteStore::claim_index_jobs_filtered(
        &store,
        10,
        30,
        IndexJobClaimFilter {
            namespace: Some("queue-test".to_owned()),
            index_kinds: vec!["gamma".to_owned()],
        },
    )
    .await
    .unwrap();
    assert!(wrong_kind.is_empty());

    let claimed = IndexJobWriteStore::claim_index_jobs_filtered(
        &store,
        10,
        30,
        IndexJobClaimFilter {
            namespace: Some("queue-test".to_owned()),
            index_kinds: vec!["alpha".to_owned()],
        },
    )
    .await
    .unwrap();
    assert_eq!(claimed.len(), 1);
    let job = &claimed[0];
    assert_eq!(job.status, "DOING");
    let token = job.claim_token.as_deref().unwrap();

    assert!(
        !IndexJobWriteStore::mark_index_job_done(&store, &job.job_id, Some("wrong-token"))
            .await
            .unwrap()
    );
    let accepted = IndexJobWriteStore::accept_index_job_result(
        &store,
        &job.job_id,
        token,
        r#"{"value":1}"#,
        "hash",
    )
    .await
    .unwrap();
    assert_eq!(accepted.status, "accepted");
    let replay = IndexJobWriteStore::accept_index_job_result(
        &store,
        &job.job_id,
        token,
        r#"{"value":2}"#,
        "hash-2",
    )
    .await
    .unwrap();
    assert_eq!(replay.status, "existing");
    assert!(
        IndexJobWriteStore::mark_index_job_done(&store, &job.job_id, Some(token))
            .await
            .unwrap()
    );
    assert_eq!(
        IndexJobWriteStore::index_job_result(&store, &job.job_id)
            .await
            .unwrap()
            .unwrap()
            .result_json,
        Some(r#"{"value":1}"#.to_owned())
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn lane_messages_project_claim_and_transition() {
    let Ok(dsn) = std::env::var("PGLITE_DSN") else {
        eprintln!("environment-blocked: PGLITE_DSN is not set; this case did not run");
        return;
    };
    let transport = PgliteTcpTransport::connect(&dsn).await.unwrap();
    let store = PgliteStore::new("pglite_queue", transport).unwrap();
    store
        .transport()
        .exec("DROP SCHEMA IF EXISTS pglite_queue CASCADE")
        .await
        .unwrap();
    store.ensure_schema(3).await.unwrap();

    for id in ["lane-1", "lane-2", "lane-3"] {
        LaneMessageWriteStore::project_lane_message(&store, lane_message(id))
            .await
            .unwrap();
    }
    let messages = LaneMessageReadStore::projected_lane_messages(
        &store,
        LaneMessageFilter::namespace("queue-test"),
    )
    .await
    .unwrap();
    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].seq, 1);
    assert_eq!(messages[2].seq, 3);
    assert_eq!(messages[2].conversation_seq, 3);

    let filtered = LaneMessageWriteStore::claim_projected_lane_messages_filtered(
        &store,
        LaneMessageClaimFilter {
            namespace: "queue-test".to_owned(),
            inbox_id: "inbox-1".to_owned(),
            claimed_by: "owner-b".to_owned(),
            message_ids: Some(vec!["lane-2".to_owned()]),
            run_id: Some("run-1".to_owned()),
            msg_type: None,
            recipient_id: None,
            limit: 1,
            lease_seconds: 30,
        },
    )
    .await
    .unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].message_id, "lane-2");
    LaneMessageWriteStore::ack_projected_lane_message(&store, "lane-2", "owner-b")
        .await
        .unwrap();

    let claimed = LaneMessageWriteStore::claim_projected_lane_messages(
        &store,
        "queue-test",
        "inbox-1",
        "owner-a",
        1,
        30,
    )
    .await
    .unwrap();
    assert_eq!(claimed.len(), 1);
    assert_eq!(claimed[0].status, "claimed");
    assert_eq!(claimed[0].claimed_by.as_deref(), Some("owner-a"));
    assert!(
        LaneMessageWriteStore::renew_projected_lane_message_claim(&store, "lane-1", "owner-a", 60)
            .await
            .unwrap()
    );
    assert!(
        !LaneMessageWriteStore::renew_projected_lane_message_claim(
            &store,
            "lane-1",
            "wrong-owner",
            60
        )
        .await
        .unwrap()
    );

    assert!(
        LaneMessageWriteStore::compare_and_set_projected_lane_message_status(
            &store, "lane-3", "pending", "running", None,
        )
        .await
        .unwrap()
    );
    assert!(
        !LaneMessageWriteStore::compare_and_set_projected_lane_message_status(
            &store, "lane-3", "pending", "running", None,
        )
        .await
        .unwrap()
    );
    LaneMessageWriteStore::ack_projected_lane_message(&store, "lane-2", "nobody")
        .await
        .unwrap();
    LaneMessageWriteStore::requeue_projected_lane_message(&store, "lane-1", "owner-a", None, 0)
        .await
        .unwrap();
    LaneMessageWriteStore::dead_letter_projected_lane_message(&store, "lane-3", "nobody", None)
        .await
        .unwrap();

    let requeued = LaneMessageReadStore::projected_lane_message(&store, "lane-1")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(requeued.status, "pending");
    assert_eq!(requeued.retry_count, 1);
    assert_eq!(
        LaneMessageWriteStore::clear_projected_lane_messages(&store, "queue-test")
            .await
            .unwrap(),
        3
    );
}

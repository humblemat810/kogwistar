    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-memory/src/tests/queue_lanes.rs#expired_claim_token_cannot_mutate_queue_state; python=tests/core/test_claim_result.py#test_expired_claim_token_cannot_mutate_queue_state
    #[test]
    fn expired_claim_token_cannot_mutate_queue_state() {
        let store = InMemoryStore::new();
        for job_id in ["done", "failed", "retried", "requeued"] {
            block_on(store.enqueue_index_job(NewIndexJob {
                job_id: job_id.to_owned(),
                namespace: "ns".to_owned(),
                entity_kind: "node".to_owned(),
                entity_id: job_id.to_owned(),
                index_kind: "test".to_owned(),
                op: "UPSERT".to_owned(),
                payload_json: None,
                max_retries: 3,
            }))
            .unwrap();
        }
        let claims = block_on(store.claim_index_jobs(4, -1, Some("ns"))).unwrap();
        let tokens = claims
            .iter()
            .map(|claim| (claim.job_id.as_str(), claim.claim_token.as_deref().unwrap()))
            .collect::<BTreeMap<_, _>>();

        assert!(!block_on(store.mark_index_job_done("done", Some(tokens["done"]))).unwrap());
        block_on(store.mark_index_job_failed("failed", "late", true, Some(tokens["failed"])))
            .unwrap();
        block_on(store.bump_retry_and_requeue("retried", "late", 0, Some(tokens["retried"])))
            .unwrap();
        block_on(store.requeue_index_job_at_tail(
            "requeued",
            "{}".to_owned(),
            0,
            Some(tokens["requeued"]),
        ))
        .unwrap();

        let reclaimed = block_on(store.claim_index_jobs(4, 30, Some("ns"))).unwrap();
        assert_eq!(reclaimed.len(), 4);
        assert!(reclaimed.iter().all(|claim| claim.retry_count == 0));
        assert!(
            reclaimed.iter().all(|claim| {
                claim.claim_token.as_deref() != Some(tokens[claim.job_id.as_str()])
            })
        );
        assert!(block_on(store.mark_index_job_done("done", None)).unwrap());
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-memory/src/tests/queue_lanes.rs#expired_lane_claim_cannot_be_finalized_before_reclaim; python=tests/core/test_lane_message_meta_store_contract.py#test_expired_lane_claim_cannot_be_finalized_before_reclaim
    #[test]
    fn expired_lane_claim_cannot_be_finalized_before_reclaim() {
        let store = InMemoryStore::new();
        for (message_id, operation) in [
            ("expired-ack", "ack"),
            ("expired-requeue", "requeue"),
            ("expired-dead-letter", "dead-letter"),
        ] {
            block_on(store.project_lane_message(NewProjectedLaneMessage {
                message_id: message_id.to_owned(),
                namespace: "runtime".to_owned(),
                purpose: "user_visible".to_owned(),
                inbox_id: "python-workers".to_owned(),
                conversation_id: "conversation".to_owned(),
                recipient_id: "python-worker".to_owned(),
                sender_id: "agent".to_owned(),
                msg_type: "workflow.worker.request.v1".to_owned(),
                status: "pending".to_owned(),
                created_at: 1,
                available_at: 0,
                run_id: Some("run-target".to_owned()),
                step_id: Some("step".to_owned()),
                correlation_id: Some("correlation".to_owned()),
                payload_json: Some("{}".to_owned()),
                error_json: None,
            }))
            .unwrap();
            let claimed = block_on(store.claim_projected_lane_messages_filtered(
                LaneMessageClaimFilter {
                    namespace: "runtime".to_owned(),
                    inbox_id: "python-workers".to_owned(),
                    claimed_by: "attempt-1".to_owned(),
                    message_ids: Some(vec![message_id.to_owned()]),
                    run_id: Some("run-target".to_owned()),
                    msg_type: Some("workflow.worker.request.v1".to_owned()),
                    recipient_id: Some("python-worker".to_owned()),
                    limit: 1,
                    lease_seconds: -5,
                },
            ))
            .unwrap();
            assert_eq!(claimed.len(), 1);
            assert!(timestamp_i64(claimed[0].lease_until.as_ref().unwrap()) < now_seconds());

            match operation {
                "ack" => block_on(store.ack_projected_lane_message(message_id, "attempt-1")),
                "requeue" => {
                    block_on(store.requeue_projected_lane_message(message_id, "attempt-1", None, 0))
                }
                "dead-letter" => block_on(store.dead_letter_projected_lane_message(
                    message_id,
                    "attempt-1",
                    None,
                )),
                _ => unreachable!(),
            }
            .unwrap();
            let state = store.state.read().unwrap();
            let row = &state.lane_messages[message_id];
            assert_eq!(row.status, "claimed", "{operation}");
            assert_eq!(row.claimed_by.as_deref(), Some("attempt-1"), "{operation}");
            assert_eq!(row.retry_count, 0, "{operation}");
        }
    }

    fn event(event_id: &str, entity_id: &str) -> NewEntityEvent {
        NewEntityEvent {
            event_id: event_id.to_owned(),
            entity_kind: "node".to_owned(),
            entity_id: entity_id.to_owned(),
            op: "upsert".to_owned(),
            payload: json!({"id": entity_id}),
        }
    }

    fn graph_mutation(
        scope: GraphScope,
        event_id: &str,
        id: &str,
        embedding: &[f32],
    ) -> GraphMutation {
        GraphMutation {
            scope,
            table: "gke_nodes".to_owned(),
            entity_kind: "node".to_owned(),
            event_id: event_id.to_owned(),
            op: "ADD".to_owned(),
            payload: json!({"id": id}),
            record: record(id, "red", embedding),
            embedding_dim: embedding.len(),
        }
    }

    #[test]
    fn lane_status_compare_and_set_allows_only_one_replay_transition() {
        let store = InMemoryStore::new();
        block_on(store.project_lane_message(NewProjectedLaneMessage {
            message_id: "dead-letter-cas".to_owned(),
            namespace: "workflow".to_owned(),
            purpose: "system".to_owned(),
            inbox_id: "workflow-runtime".to_owned(),
            conversation_id: "conversation-cas".to_owned(),
            recipient_id: "worker".to_owned(),
            sender_id: "scheduler".to_owned(),
            msg_type: "workflow.run.execute".to_owned(),
            status: "dead-letter".to_owned(),
            created_at: 1,
            available_at: 1,
            run_id: Some("run-cas".to_owned()),
            step_id: None,
            correlation_id: None,
            payload_json: None,
            error_json: None,
        }))
        .unwrap();

        assert!(
            block_on(store.compare_and_set_projected_lane_message_status(
                "dead-letter-cas",
                "dead-letter",
                "pending",
                None,
            ))
            .unwrap()
        );
        assert!(
            !block_on(store.compare_and_set_projected_lane_message_status(
                "dead-letter-cas",
                "dead-letter",
                "pending",
                None,
            ))
            .unwrap()
        );
        assert_eq!(
            block_on(store.projected_lane_message("dead-letter-cas"))
                .unwrap()
                .unwrap()
                .status,
            "pending"
        );
    }

    #[test]
    fn lane_claim_renewal_requires_current_live_owner() {
        let store = InMemoryStore::new();
        block_on(store.project_lane_message(NewProjectedLaneMessage {
            message_id: "renew-live".to_owned(),
            namespace: "runtime".to_owned(),
            purpose: "system".to_owned(),
            inbox_id: "python-workers".to_owned(),
            conversation_id: "conversation".to_owned(),
            recipient_id: "python-worker".to_owned(),
            sender_id: "scheduler".to_owned(),
            msg_type: "workflow.worker.request.v1".to_owned(),
            status: "pending".to_owned(),
            created_at: now_seconds(),
            available_at: 0,
            run_id: Some("run-target".to_owned()),
            step_id: Some("step".to_owned()),
            correlation_id: Some("run-target".to_owned()),
            payload_json: Some("{}".to_owned()),
            error_json: None,
        }))
        .unwrap();
        let claimed = block_on(store.claim_projected_lane_messages_filtered(
            LaneMessageClaimFilter {
                namespace: "runtime".to_owned(),
                inbox_id: "python-workers".to_owned(),
                claimed_by: "attempt-1".to_owned(),
                message_ids: Some(vec!["renew-live".to_owned()]),
                run_id: Some("run-target".to_owned()),
                msg_type: Some("workflow.worker.request.v1".to_owned()),
                recipient_id: Some("python-worker".to_owned()),
                limit: 1,
                lease_seconds: 60,
            },
        ))
        .unwrap();
        let old_deadline = timestamp_i64(claimed[0].lease_until.as_ref().unwrap());
        assert!(
            !block_on(store.renew_projected_lane_message_claim("renew-live", "other-worker", 120))
                .unwrap()
        );
        assert!(
            block_on(store.renew_projected_lane_message_claim("renew-live", "attempt-1", 120))
                .unwrap()
        );
        let renewed = block_on(store.projected_lane_message("renew-live"))
            .unwrap()
            .unwrap();
        assert!(timestamp_i64(renewed.lease_until.as_ref().unwrap()) > old_deadline);
        assert!(block_on(store.ack_projected_lane_message("renew-live", "attempt-1")).is_ok());
        assert!(
            !block_on(store.renew_projected_lane_message_claim("renew-live", "attempt-1", 120))
                .unwrap()
        );
        assert!(
            block_on(store.renew_projected_lane_message_claim("renew-live", "attempt-1", 0))
                .is_err()
        );
    }

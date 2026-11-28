    #[test]
    fn resume_records_transition_and_native_lane_atomically() {
        let store = InMemoryStore::new();
        store
            .apply_recorded_runtime_transition(pending_start(), false)
            .unwrap();
        block_on(store.project_lane_message(worker_lane())).unwrap();
        let claimed = block_on(store.claim_projected_lane_messages_filtered(
            kogwistar_store::LaneMessageClaimFilter {
                namespace: "workflow".to_owned(),
                inbox_id: "workflow-runtime".to_owned(),
                claimed_by: "rust-native-worker#suspend".to_owned(),
                message_ids: Some(vec!["lane-noop-1".to_owned()]),
                run_id: Some("memory-run".to_owned()),
                msg_type: Some("workflow.step.execute".to_owned()),
                recipient_id: Some("rust-native-worker".to_owned()),
                limit: 1,
                lease_seconds: 60,
            },
        ))
        .unwrap();
        assert_eq!(claimed.len(), 1);
        let mut suspension = noop_effect();
        suspension.status = RuntimeWorkerEffectStatus::Suspended;
        suspension.wait_reason = Some("approval".to_owned());
        suspension.resume_payload = Some(json!({"question": "approve?"}));
        store
            .apply_claimed_recorded_worker_effect(handoff("rust-native-worker#suspend"), suspension)
            .unwrap();

        let resumed = store
            .resume_recorded_runtime_token(
                "memory-run",
                "memory-workflow",
                "memory-conversation",
                "noop",
                "token-1",
                Some(json!({"approved": true})),
            )
            .unwrap();
        assert_eq!(resumed.reduced.state.status, RecordedRunStatus::Running);
        assert_eq!(
            resumed.reduced.state.resume_payload,
            Some(json!({"approved": true}))
        );
        assert_eq!(resumed.reduced.state.frontier.pending.len(), 1);
        assert!(resumed.reduced.state.frontier.suspended.is_empty());

        let resumed_lane = block_on(store.projected_lane_messages(
            kogwistar_store::LaneMessageFilter {
                namespace: Some("workflow".to_owned()),
                inbox_id: Some("workflow-runtime".to_owned()),
                conversation_id: Some("memory-conversation".to_owned()),
                msg_type: Some("workflow.step.execute".to_owned()),
                ..Default::default()
            },
        ))
        .unwrap();
        let continuation = resumed_lane
            .iter()
            .find(|lane| lane.message_id != "lane-noop-1")
            .expect("resume transition and continuation lane commit together");
        let payload: Value =
            serde_json::from_str(continuation.payload_json.as_deref().unwrap()).unwrap();
        assert_eq!(continuation.status, "pending");
        assert_eq!(continuation.recipient_id, "rust-native-worker");
        assert_eq!(payload["resume_effect"], json!({"approved": true}));
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 10))
                .unwrap()
                .len(),
            4,
            "run creation, start, suspend, and resume are durably ordered"
        );
    }

    #[test]
    fn cancel_commits_runtime_transition_and_lane_cleanup_atomically() {
        let store = admitted_store();
        let events_before = block_on(store.server_run_events("memory-run", 0, 20))
            .unwrap()
            .len();

        block_on(
            kogwistar_store::ServerRunWriteStore::request_server_run_cancel(&store, "memory-run"),
        )
        .unwrap();

        let run = block_on(store.server_run("memory-run"))
            .unwrap()
            .expect("admitted run remains inspectable");
        assert_eq!(run.status, "cancelled");
        assert!(run.cancel_requested);
        let state = block_on(store.named_projection(RUNTIME_CURRENT_STATE_NAMESPACE, "memory-run"))
            .unwrap()
            .unwrap();
        let runtime: RecordedRuntimeState =
            serde_json::from_value(Value::Object(state.payload)).unwrap();
        assert_eq!(runtime.status, RecordedRunStatus::Cancelled);
        assert!(runtime.frontier.pending.is_empty());
        assert!(runtime.frontier.suspended.is_empty());
        let lane = block_on(store.projected_lane_message("lane-noop-1"))
            .unwrap()
            .unwrap();
        assert_eq!(lane.status, "cancelled");
        assert!(lane.claimed_by.is_none());
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 20))
                .unwrap()
                .len(),
            events_before + 1
        );

        block_on(
            kogwistar_store::ServerRunWriteStore::request_server_run_cancel(&store, "memory-run"),
        )
        .unwrap();
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 20))
                .unwrap()
                .len(),
            events_before + 1,
            "repeated cancel must not append another transition"
        );
    }

    #[test]
    fn recorded_transition_is_atomic_replayable_and_projected_in_memory() {
        let store = InMemoryStore::new();
        let transition = start("start-1");
        let aborted = store
            .apply_recorded_runtime_transition(transition.clone(), true)
            .expect_err("injected abort must not commit staged writes");
        assert!(aborted.to_string().contains("aborted before atomic commit"));
        assert!(block_on(store.server_run("memory-run")).unwrap().is_none());
        assert!(
            block_on(store.server_run_events("memory-run", 0, 10))
                .unwrap()
                .is_empty()
        );
        assert!(
            block_on(store.named_projection("workflow_runtime_current_state", "memory-run"))
                .unwrap()
                .is_none()
        );

        let first = store
            .apply_recorded_runtime_transition(transition.clone(), false)
            .unwrap();
        assert_eq!(first.event_seq, 1);
        assert!(!first.idempotent);
        let replay = store
            .apply_recorded_runtime_transition(transition, false)
            .unwrap();
        assert!(replay.idempotent);
        assert_eq!(replay.event_seq, first.event_seq);
        assert_eq!(replay.reduced.state_digest, first.reduced.state_digest);

        let stale = store
            .apply_recorded_runtime_transition(start("stale-start"), false)
            .expect_err("stale event sequence must fail closed");
        assert!(
            stale
                .to_string()
                .contains("expected_event_seq 0, current 1")
        );

        let run = block_on(store.server_run("memory-run"))
            .unwrap()
            .expect("accepted start creates run registry row");
        assert_eq!(run.status, "running");
        let events = block_on(store.server_run_events("memory-run", 0, 10)).unwrap();
        assert_eq!(
            events.len(),
            1,
            "exact replay must not append another event"
        );
        let current =
            block_on(store.named_projection(RUNTIME_CURRENT_STATE_NAMESPACE, "memory-run"))
                .unwrap()
                .expect("accepted transition materializes current state");
        assert_eq!(current.payload["state"]["seed"], 1);
        assert_eq!(current.last_authoritative_seq, 1);
    }

    #[test]
    fn runtime_admission_atomically_records_start_and_first_lane() {
        let store = InMemoryStore::new();
        let run = ServerRunCreate {
            run_id: "memory-run".to_owned(),
            conversation_id: "memory-conversation".to_owned(),
            workflow_id: "memory-workflow".to_owned(),
            user_id: Some("user-1".to_owned()),
            user_turn_node_id: "turn-1".to_owned(),
            status: "queued".to_owned(),
        };
        let mut transition = pending_start();
        transition.expected_event_seq = 1;
        transition.node_id = Some("noop".to_owned());
        let lane = worker_lane();

        let mut invalid_transition = transition.clone();
        invalid_transition.expected_event_seq = 0;
        let failure = store
            .admit_server_run_with_start(
                run.clone(),
                runtime_admission_payload(),
                invalid_transition,
                lane.clone(),
            )
            .expect_err("invalid start must fail before any admission write");
        assert!(failure.to_string().contains("runtime admission"));
        assert!(block_on(store.server_run("memory-run")).unwrap().is_none());
        assert!(
            block_on(store.projected_lane_message("lane-noop-1"))
                .unwrap()
                .is_none()
        );

        let mut invalid_payload = runtime_admission_payload();
        invalid_payload["conversation_id"] = json!("other-conversation");
        assert!(
            store
                .admit_server_run_with_start(
                    run.clone(),
                    invalid_payload,
                    transition.clone(),
                    lane.clone(),
                )
                .is_err()
        );
        assert!(block_on(store.server_run("memory-run")).unwrap().is_none());

        let admitted = store
            .admit_server_run_with_start(
                run.clone(),
                runtime_admission_payload(),
                transition.clone(),
                lane.clone(),
            )
            .unwrap();
        assert_eq!(admitted.event_seq, 2);
        assert!(!admitted.idempotent);
        assert_eq!(
            block_on(store.server_run("memory-run"))
                .unwrap()
                .unwrap()
                .status,
            "running"
        );
        let events = block_on(store.server_run_events("memory-run", 0, 10)).unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event_type, "run.created");
        assert_eq!(events[1].event_type, RECORDED_RUNTIME_EVENT_TYPE);
        let queued = block_on(store.projected_lane_message("lane-noop-1"))
            .unwrap()
            .unwrap();
        assert_eq!(queued.status, "pending");
        assert_eq!(queued.run_id.as_deref(), Some("memory-run"));

        let mut conflicting_lane = lane.clone();
        conflicting_lane.recipient_id = "other-worker".to_owned();
        assert!(
            store
                .admit_server_run_with_start(
                    run.clone(),
                    runtime_admission_payload(),
                    transition.clone(),
                    conflicting_lane,
                )
                .is_err()
        );
        let mut changed_payload = runtime_admission_payload();
        changed_payload["changed"] = json!(true);
        assert!(
            store
                .admit_server_run_with_start(
                    run.clone(),
                    changed_payload,
                    transition.clone(),
                    lane.clone(),
                )
                .is_err()
        );

        let replay = store
            .admit_server_run_with_start(run, runtime_admission_payload(), transition, lane)
            .unwrap();
        assert!(replay.idempotent);
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 10))
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn runtime_admission_commits_graph_and_run_as_one_unit() {
        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "conversation".to_owned(),
            workspace_id: None,
            graph_space: Some("conversation".to_owned()),
        };
        let graph_batch = || GraphMutationBatch {
            mutations: vec![GraphMutation {
                scope: scope.clone(),
                table: "gke_nodes".to_owned(),
                entity_kind: "node".to_owned(),
                event_id: "conversation-turn-event".to_owned(),
                op: "ADD".to_owned(),
                payload: json!({"id": "conversation-turn", "metadata": {}}),
                record: GraphRecord {
                    id: "conversation-turn".to_owned(),
                    document: Some("user turn".to_owned()),
                    metadata: serde_json::Map::new(),
                    embedding: None,
                },
                embedding_dim: 0,
            }],
            index_jobs: vec![NewIndexJob {
                job_id: "conversation-turn-index".to_owned(),
                namespace: "conversation".to_owned(),
                entity_kind: "node".to_owned(),
                entity_id: "conversation-turn".to_owned(),
                index_kind: "node_embedding".to_owned(),
                op: "UPSERT".to_owned(),
                payload_json: None,
                max_retries: 3,
            }],
        };
        let run = ServerRunCreate {
            run_id: "memory-run".to_owned(),
            conversation_id: "memory-conversation".to_owned(),
            workflow_id: "memory-workflow".to_owned(),
            user_id: Some("user-1".to_owned()),
            user_turn_node_id: "conversation-turn".to_owned(),
            status: "queued".to_owned(),
        };
        let mut transition = pending_start();
        transition.expected_event_seq = 1;
        transition.node_id = Some("noop".to_owned());
        transition.user_turn_node_id = Some("conversation-turn".to_owned());
        let mut admission_payload = runtime_admission_payload();
        admission_payload["turn_node_id"] = json!("conversation-turn");

        let mut invalid = transition.clone();
        invalid.expected_event_seq = 0;
        assert!(
            store
                .admit_server_run_with_graph_and_start(
                    graph_batch(),
                    run.clone(),
                    admission_payload.clone(),
                    invalid,
                    worker_lane(),
                )
                .is_err()
        );
        assert!(block_on(store.server_run("memory-run")).unwrap().is_none());
        assert!(
            block_on(store.graph_projection_records(GraphProjectionRead {
                scope: scope.clone(),
                table: "gke_nodes".to_owned(),
                ids: Some(vec!["conversation-turn".to_owned()]),
                metadata: Default::default(),
                limit: 10,
            }))
            .unwrap()
            .is_empty()
        );
        assert!(
            block_on(store.index_jobs(
                Some("conversation"),
                Some("PENDING"),
                Some("node"),
                Some("conversation-turn"),
                Some("node_embedding"),
                10,
            ))
            .unwrap()
            .is_empty()
        );

        let first = store
            .admit_server_run_with_graph_and_start(
                graph_batch(),
                run.clone(),
                admission_payload.clone(),
                transition.clone(),
                worker_lane(),
            )
            .unwrap();
        assert!(!first.idempotent);
        let replay = store
            .admit_server_run_with_graph_and_start(
                graph_batch(),
                run.clone(),
                admission_payload.clone(),
                transition.clone(),
                worker_lane(),
            )
            .unwrap();
        assert!(replay.idempotent);
        let mut changed_graph = graph_batch();
        changed_graph.mutations[0].payload["summary"] = json!("changed");
        assert!(
            store
                .admit_server_run_with_graph_and_start(
                    changed_graph,
                    run.clone(),
                    admission_payload.clone(),
                    transition.clone(),
                    worker_lane(),
                )
                .is_err()
        );
        let mut changed_index = graph_batch();
        changed_index.index_jobs[0].op = "DELETE".to_owned();
        assert!(
            store
                .admit_server_run_with_graph_and_start(
                    changed_index,
                    run,
                    admission_payload,
                    transition,
                    worker_lane(),
                )
                .is_err()
        );
        assert_eq!(
            block_on(store.graph_projection_records(GraphProjectionRead {
                scope,
                table: "gke_nodes".to_owned(),
                ids: Some(vec!["conversation-turn".to_owned()]),
                metadata: Default::default(),
                limit: 10,
            }))
            .unwrap()
            .len(),
            1
        );
        assert_eq!(
            block_on(store.index_jobs(
                Some("conversation"),
                Some("PENDING"),
                Some("node"),
                Some("conversation-turn"),
                Some("node_embedding"),
                10,
            ))
            .unwrap()
            .len(),
            1
        );
        assert_eq!(
            block_on(store.projected_lane_message("lane-noop-1"))
                .unwrap()
                .unwrap()
                .status,
            "pending"
        );
    }

    #[test]
    fn runtime_admission_rejects_stale_graph_projection_without_partial_writes() {
        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "conversation".to_owned(),
            workspace_id: None,
            graph_space: Some("conversation".to_owned()),
        };
        let tail_read = GraphProjectionRead {
            scope: scope.clone(),
            table: "gke_nodes".to_owned(),
            ids: Some(vec!["existing-tail".to_owned()]),
            metadata: Default::default(),
            limit: 1,
        };
        let expectation = GraphProjectionExpectation {
            records: block_on(store.graph_projection_records(tail_read.clone())).unwrap(),
            read: tail_read,
        };
        assert!(expectation.records.is_empty());

        block_on(store.apply_graph_mutation(GraphMutation {
            scope: scope.clone(),
            table: "gke_nodes".to_owned(),
            entity_kind: "node".to_owned(),
            event_id: "concurrent-tail-event".to_owned(),
            op: "ADD".to_owned(),
            payload: json!({"id": "existing-tail", "metadata": {}}),
            record: GraphRecord {
                id: "existing-tail".to_owned(),
                document: Some("concurrent conversation turn".to_owned()),
                metadata: serde_json::Map::new(),
                embedding: None,
            },
            embedding_dim: 0,
        }))
        .unwrap();

        let mut transition = pending_start();
        transition.expected_event_seq = 1;
        transition.node_id = Some("noop".to_owned());
        transition.user_turn_node_id = Some("new-turn".to_owned());
        let mut admission_payload = runtime_admission_payload();
        admission_payload["turn_node_id"] = json!("new-turn");
        let batch = GraphMutationBatch {
            mutations: vec![GraphMutation {
                scope: scope.clone(),
                table: "gke_nodes".to_owned(),
                entity_kind: "node".to_owned(),
                event_id: "new-turn-event".to_owned(),
                op: "ADD".to_owned(),
                payload: json!({"id": "new-turn", "metadata": {}}),
                record: GraphRecord {
                    id: "new-turn".to_owned(),
                    document: Some("stale submitted turn".to_owned()),
                    metadata: serde_json::Map::new(),
                    embedding: None,
                },
                embedding_dim: 0,
            }],
            index_jobs: vec![NewIndexJob {
                job_id: "new-turn-index".to_owned(),
                namespace: "conversation".to_owned(),
                entity_kind: "node".to_owned(),
                entity_id: "new-turn".to_owned(),
                index_kind: "node_embedding".to_owned(),
                op: "UPSERT".to_owned(),
                payload_json: None,
                max_retries: 3,
            }],
        };
        let error = store
            .admit_server_run_with_graph_and_start_if_unchanged(
                batch,
                &[expectation],
                ServerRunCreate {
                    run_id: "memory-run".to_owned(),
                    conversation_id: "memory-conversation".to_owned(),
                    workflow_id: "memory-workflow".to_owned(),
                    user_id: Some("user-1".to_owned()),
                    user_turn_node_id: "new-turn".to_owned(),
                    status: "queued".to_owned(),
                },
                admission_payload,
                transition,
                worker_lane(),
            )
            .unwrap_err();
        assert!(error.to_string().contains("graph projection changed"));
        assert!(block_on(store.server_run("memory-run")).unwrap().is_none());
        assert!(
            block_on(store.graph_projection_records(GraphProjectionRead {
                scope,
                table: "gke_nodes".to_owned(),
                ids: Some(vec!["new-turn".to_owned()]),
                metadata: Default::default(),
                limit: 1,
            }))
            .unwrap()
            .is_empty()
        );
        assert!(
            block_on(store.index_jobs(
                Some("conversation"),
                Some("PENDING"),
                Some("node"),
                Some("new-turn"),
                Some("node_embedding"),
                10,
            ))
            .unwrap()
            .is_empty()
        );
        assert!(
            block_on(store.projected_lane_message("lane-noop-1"))
                .unwrap()
                .is_none()
        );
    }

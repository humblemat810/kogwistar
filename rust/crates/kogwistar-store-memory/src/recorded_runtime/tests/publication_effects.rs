    #[test]
    fn provider_event_publication_commits_graph_lane_and_trace_atomically_and_idempotently() {
        let store = admitted_store();
        let publication = provider_publication("provider-event-1");
        assert!(
            store
                .persist_provider_event_publication(publication.clone())
                .unwrap()
        );
        assert!(
            !store
                .persist_provider_event_publication(publication.clone())
                .unwrap()
        );
        assert_eq!(
            block_on(store.projected_lane_message("msg:provider-event-1"))
                .unwrap()
                .unwrap()
                .status,
            "pending"
        );
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 10))
                .unwrap()
                .iter()
                .filter(|event| event.event_type == "workflow.provider_event.v1")
                .count(),
            1
        );
        assert!(
            store
                .state
                .read()
                .unwrap()
                .graph_projections
                .values()
                .any(|projection| projection.records.contains_key(&(
                    "gke_nodes".to_owned(),
                    "event-node-provider-event-1".to_owned()
                )))
        );

        let mut conflicting_replay = publication;
        conflicting_replay.run_event_payload_json =
            json!({"event_id": "provider-event-1", "trace_id": "changed"}).to_string();
        assert!(
            store
                .persist_provider_event_publication(conflicting_replay)
                .is_err()
        );
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 10))
                .unwrap()
                .iter()
                .filter(|event| event.event_type == "workflow.provider_event.v1")
                .count(),
            1
        );
    }

    #[test]
    fn invalid_provider_event_publication_leaves_no_partial_projection() {
        let store = admitted_store();
        let mut publication = provider_publication("provider-event-invalid");
        publication.graph_mutations[0].scope.namespace = "other-namespace".to_owned();
        assert!(
            store
                .persist_provider_event_publication(publication)
                .is_err()
        );
        assert!(
            block_on(store.projected_lane_message("msg:provider-event-invalid"))
                .unwrap()
                .is_none()
        );
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 10))
                .unwrap()
                .len(),
            2
        );

        let mut mismatched_trace = provider_publication("provider-event-trace-mismatch");
        mismatched_trace.run_event_payload_json = json!({
            "event_id": "different-event"
        })
        .to_string();
        assert!(
            store
                .persist_provider_event_publication(mismatched_trace)
                .is_err()
        );
        assert!(
            block_on(store.projected_lane_message("msg:provider-event-trace-mismatch"))
                .unwrap()
                .is_none()
        );
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 10))
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn claimed_noop_effect_and_lane_ack_are_atomic_and_idempotent() {
        let store = InMemoryStore::new();
        store
            .apply_recorded_runtime_transition(pending_start(), false)
            .unwrap();
        block_on(store.project_lane_message(worker_lane())).unwrap();
        let claimed = block_on(store.claim_projected_lane_messages_filtered(
            LaneMessageClaimFilter {
                namespace: "workflow".to_owned(),
                inbox_id: "workflow-runtime".to_owned(),
                claimed_by: "rust-native-worker#claim-1".to_owned(),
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

        let denied = store
            .apply_claimed_recorded_worker_effect(
                handoff("rust-native-worker#stale"),
                noop_effect(),
            )
            .expect_err("a different claimant must not commit an effect");
        assert!(denied.to_string().contains("not actively claimed"));
        assert_eq!(
            block_on(store.projected_lane_message("lane-noop-1"))
                .unwrap()
                .unwrap()
                .status,
            "claimed"
        );

        let effect = noop_effect();
        let applied = store
            .apply_claimed_recorded_worker_effect(
                handoff("rust-native-worker#claim-1"),
                effect.clone(),
            )
            .unwrap();
        assert!(!applied.idempotent);
        assert_eq!(applied.reduced.state.status, RecordedRunStatus::Completed);
        assert_eq!(applied.reduced.state.state["seed"], 1);
        let lane = block_on(store.projected_lane_message("lane-noop-1"))
            .unwrap()
            .unwrap();
        assert_eq!(lane.status, "completed");
        assert!(lane.claimed_by.is_none());

        let replay = store
            .apply_claimed_recorded_worker_effect(handoff("rust-native-worker#claim-1"), effect)
            .unwrap();
        assert!(replay.idempotent);
        assert_eq!(replay.event_seq, applied.event_seq);
        let events = block_on(store.server_run_events("memory-run", 0, 10)).unwrap();
        assert_eq!(events.len(), 4, "start, worker step, completion, and trace");
        assert_eq!(events[3].event_type, "workflow.trace.v1");
        assert_eq!(
            block_on(store.server_run("memory-run"))
                .unwrap()
                .unwrap()
                .status,
            "succeeded"
        );

        let mut changed = noop_effect();
        changed.result = Some(json!({"different": true}));
        assert!(
            store
                .apply_claimed_recorded_worker_effect(
                    handoff("rust-native-worker#claim-1"),
                    changed
                )
                .is_err()
        );
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 10))
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn claimed_graph_effect_commits_projection_index_and_lane_atomically() {
        let store = admitted_store();
        let claimed_by = "rust-native-worker#graph-effect";
        assert_eq!(
            block_on(
                store.claim_projected_lane_messages_filtered(LaneMessageClaimFilter {
                    namespace: "workflow".to_owned(),
                    inbox_id: "workflow-runtime".to_owned(),
                    claimed_by: claimed_by.to_owned(),
                    message_ids: Some(vec!["lane-noop-1".to_owned()]),
                    run_id: Some("memory-run".to_owned()),
                    msg_type: Some("workflow.step.execute".to_owned()),
                    recipient_id: Some("rust-native-worker".to_owned()),
                    limit: 1,
                    lease_seconds: 60,
                })
            )
            .unwrap()
            .len(),
            1
        );

        let scope = GraphScope {
            namespace: "docs".to_owned(),
            workspace_id: Some("workspace-1".to_owned()),
            graph_space: Some("knowledge".to_owned()),
        };
        let mutation = GraphMutation {
            scope: scope.clone(),
            table: "gke_nodes".to_owned(),
            entity_kind: "node".to_owned(),
            event_id: "native-graph-effect-event".to_owned(),
            op: "ADD".to_owned(),
            payload: json!({"id": "native-graph-effect-node", "metadata": {}}),
            record: GraphRecord {
                id: "native-graph-effect-node".to_owned(),
                document: Some("native graph effect".to_owned()),
                metadata: serde_json::Map::new(),
                embedding: None,
            },
            embedding_dim: 0,
        };
        let graph_batch = GraphMutationBatch {
            mutations: vec![mutation],
            index_jobs: vec![NewIndexJob {
                job_id: "native-graph-effect-index".to_owned(),
                namespace: "docs".to_owned(),
                entity_kind: "node".to_owned(),
                entity_id: "native-graph-effect-node".to_owned(),
                index_kind: "embedding".to_owned(),
                op: "UPSERT".to_owned(),
                payload_json: None,
                max_retries: 3,
            }],
        };
        let effect: RecordedWorkerSuccessEffect = serde_json::from_value(json!({
            "contract_version": 1,
            "effect_id": "native-graph-effect",
            "status": "success",
            "state_update": [],
            "successors": [],
            "route_next": [],
            "result": {"workflow_status": "succeeded"},
            "graph_mutation_batch": {
                "contract_version": 1,
                "atomic": true,
                "mutations": [{
                    "scope": {"namespace": "docs", "workspace_id": "workspace-1", "graph_space": "knowledge"},
                    "table": "gke_nodes",
                    "entity_kind": "node",
                    "event_id": "native-graph-effect-event",
                    "op": "ADD",
                    "payload": {"id": "native-graph-effect-node", "metadata": {}},
                    "record": {"id": "native-graph-effect-node", "document": "native graph effect", "metadata": {}, "embedding": null},
                    "embedding_dim": 0
                }],
                "index_jobs": [{
                    "job_id": "native-graph-effect-index",
                    "namespace": "docs",
                    "entity_kind": "node",
                    "entity_id": "native-graph-effect-node",
                    "index_kind": "embedding",
                    "op": "UPSERT",
                    "payload_json": null,
                    "max_retries": 3
                }]
            }
        }))
        .unwrap();
        let worker_handoff = handoff(claimed_by);
        let mut mismatched_batch = graph_batch.clone();
        mismatched_batch.mutations[0].record.document = Some("substituted payload".to_owned());
        assert!(
            store
                .apply_claimed_recorded_worker_effect_with_graph_effects(
                    worker_handoff.clone(),
                    effect.clone(),
                    mismatched_batch,
                    None,
                )
                .unwrap_err()
                .to_string()
                .contains("differs from worker-declared graph effect")
        );
        assert_eq!(
            block_on(store.projected_lane_message("lane-noop-1"))
                .unwrap()
                .unwrap()
                .status,
            "claimed"
        );
        let mut undeclared_batch = graph_batch.clone();
        let mut undeclared_mutation = undeclared_batch.mutations[0].clone();
        undeclared_mutation.event_id = "undeclared-graph-event".to_owned();
        undeclared_mutation.record.id = "undeclared-node".to_owned();
        undeclared_mutation.payload["id"] = json!("undeclared-node");
        undeclared_batch.mutations.push(undeclared_mutation);
        assert!(
            store
                .apply_claimed_recorded_worker_effect_with_graph_effects(
                    worker_handoff.clone(),
                    effect.clone(),
                    undeclared_batch,
                    None,
                )
                .unwrap_err()
                .to_string()
                .contains("differs from worker-declared graph effect")
        );
        assert_eq!(
            block_on(store.projected_lane_message("lane-noop-1"))
                .unwrap()
                .unwrap()
                .status,
            "claimed"
        );
        let first = store
            .apply_claimed_recorded_worker_effect_with_graph_effects(
                worker_handoff.clone(),
                effect.clone(),
                graph_batch.clone(),
                None,
            )
            .unwrap();
        assert!(!first.idempotent);
        assert_eq!(
            block_on(store.projected_lane_message("lane-noop-1"))
                .unwrap()
                .unwrap()
                .status,
            "completed"
        );
        assert_eq!(
            block_on(store.graph_projection_records(GraphProjectionRead {
                scope,
                table: "gke_nodes".to_owned(),
                ids: Some(vec!["native-graph-effect-node".to_owned()]),
                metadata: MetadataFilter::default(),
                limit: 10,
            }))
            .unwrap()
            .len(),
            1
        );
        assert_eq!(
            block_on(store.index_jobs(
                Some("docs"),
                Some("PENDING"),
                Some("node"),
                Some("native-graph-effect-node"),
                Some("embedding"),
                10,
            ))
            .unwrap()
            .len(),
            1
        );
        assert!(
            store
                .apply_claimed_recorded_worker_effect_with_graph_effects(
                    worker_handoff,
                    effect,
                    graph_batch,
                    None,
                )
                .unwrap()
                .idempotent
        );
    }

    #[test]
    fn stale_acl_snapshot_rejects_graph_effect_without_acknowledging_lane() {
        let store = admitted_store();
        let claimed_by = "rust-native-worker#stale-acl";
        block_on(
            store.claim_projected_lane_messages_filtered(LaneMessageClaimFilter {
                namespace: "workflow".to_owned(),
                inbox_id: "workflow-runtime".to_owned(),
                claimed_by: claimed_by.to_owned(),
                message_ids: Some(vec!["lane-noop-1".to_owned()]),
                run_id: Some("memory-run".to_owned()),
                msg_type: Some("workflow.step.execute".to_owned()),
                recipient_id: Some("rust-native-worker".to_owned()),
                limit: 1,
                lease_seconds: 60,
            }),
        )
        .unwrap();
        let scope = GraphScope {
            namespace: "docs".to_owned(),
            workspace_id: Some("workspace-1".to_owned()),
            graph_space: Some("knowledge".to_owned()),
        };
        let acl_record = GraphRecord {
            id: "acl-for-new-node".to_owned(),
            document: None,
            metadata: json!({
                "entity_type": "acl_record",
                "acl_truth_graph": "knowledge",
                "acl_target_entity_id": "new-node"
            })
            .as_object()
            .unwrap()
            .clone(),
            embedding: None,
        };
        let acl_payload = json!({"id": acl_record.id, "metadata": acl_record.metadata});
        block_on(store.apply_graph_mutation(GraphMutation {
            scope: scope.clone(),
            table: "gke_nodes".to_owned(),
            entity_kind: "node".to_owned(),
            event_id: "concurrent-acl-write".to_owned(),
            op: "ADD".to_owned(),
            payload: acl_payload,
            record: acl_record,
            embedding_dim: 0,
        }))
        .unwrap();
        let mutation = GraphMutation {
            scope: scope.clone(),
            table: "gke_nodes".to_owned(),
            entity_kind: "node".to_owned(),
            event_id: "stale-acl-graph-event".to_owned(),
            op: "ADD".to_owned(),
            payload: json!({"id": "new-node", "metadata": {}}),
            record: GraphRecord {
                id: "new-node".to_owned(),
                document: None,
                metadata: serde_json::Map::new(),
                embedding: None,
            },
            embedding_dim: 0,
        };
        let effect: RecordedWorkerSuccessEffect = serde_json::from_value(json!({
            "contract_version": 1,
            "effect_id": "stale-acl-graph-effect",
            "status": "success",
            "state_update": [],
            "successors": [],
            "route_next": [],
            "result": {"workflow_status": "succeeded"},
            "graph_mutation_batch_v2": {
                "contract_version": 2,
                "atomic": true,
                "mutations": [{
                    "scope": {"namespace": "docs", "workspace_id": "workspace-1", "graph_space": "knowledge"},
                    "table": "gke_nodes",
                    "entity_kind": "node",
                    "event_id": "stale-acl-graph-event",
                    "op": "ADD",
                    "payload": {"id": "new-node", "metadata": {}},
                    "record": {"id": "new-node", "document": null, "metadata": {}, "embedding": null},
                    "embedding_dim": 0
                }],
                "index_jobs": [],
                "default_acl": {"truth_graph": "knowledge"}
            }
        }))
        .unwrap();
        let snapshot = super::super::GraphAclSnapshot {
            scope: scope.clone(),
            truth_graph: "knowledge".to_owned(),
            target_entity_ids: vec!["new-node".to_owned()],
            records: Vec::new(),
        };
        assert!(
            store
                .apply_claimed_recorded_worker_effect_with_graph_effects(
                    handoff(claimed_by),
                    effect,
                    GraphMutationBatch {
                        mutations: vec![mutation],
                        index_jobs: Vec::new(),
                    },
                    Some(snapshot),
                )
                .unwrap_err()
                .to_string()
                .contains("ACL truth changed")
        );
        assert_eq!(
            block_on(store.projected_lane_message("lane-noop-1"))
                .unwrap()
                .unwrap()
                .status,
            "claimed"
        );
        assert!(
            block_on(store.graph_projection_records(GraphProjectionRead {
                scope,
                table: "gke_nodes".to_owned(),
                ids: Some(vec!["new-node".to_owned()]),
                metadata: MetadataFilter::default(),
                limit: 10,
            }))
            .unwrap()
            .is_empty()
        );
    }

    #[test]
    fn provider_event_acknowledgement_and_run_trace_are_atomic_and_idempotent() {
        use kogwistar_store::{GraphMutationStore, GraphProjectionRead, IndexJobReadStore};

        let raw_event = json!({
            "event_id": "provider-event-ack",
            "trace": {
                "run_id": "memory-run",
                "turn_id": "turn-1",
                "workflow_node_id": "request",
                "step_id": "provider-response:response-1",
                "producer_step_seq": 0,
                "provider_id": "test-provider"
            },
            "event": {
                "kind": "response_started",
                "provider_event_id": "provider-event-ack",
                "provider_sequence": 1,
                "response_id": "response-1"
            }
        });
        let typed_event: kogwistar_contracts::DurableProviderEventV1 =
            serde_json::from_value(raw_event).unwrap();
        let event = serde_json::to_value(&typed_event).unwrap();
        let claim = json!({
            "message_id": "msg:provider-event-ack",
            "claimed_by": "rust-native-agent-event:claim-1",
            "event_id": "provider-event-ack"
        });
        let mut transition = pending_start();
        transition.frontier = Some(
            serde_json::from_value(json!({
                "pending": [["receive", 0, "token-1", null]],
                "suspended": [],
                "join_node_ids": [],
                "join_outstanding": [],
                "join_waiters": {}
            }))
            .unwrap(),
        );
        transition.initial_state = Some(
            serde_json::from_value(json!({
                "_rt_graph_scope": {"storage_namespace": "docs"},
                "_rt_run_owner_id": "user-1",
                "agent_event_current": event,
                "agent_event_claim": claim,
                "agent_event_route": "final",
                "agent_event_handling_step_seq": 0
            }))
            .unwrap(),
        );
        let store = InMemoryStore::new();
        store
            .apply_recorded_runtime_transition(transition, false)
            .unwrap();
        store
            .apply_recorded_runtime_transition(
                serde_json::from_value(json!({
                    "contract_version": 1,
                    "transition_id": "provider-event-received",
                    "expected_event_seq": 1,
                    "kind": "recorded_step_success",
                    "run_id": "memory-run",
                    "workflow_id": "memory-workflow",
                    "conversation_id": "memory-conversation",
                    "step_seq": 0,
                    "node_id": "receive",
                    "token_id": "token-1",
                    "state_update": [],
                    "frontier": {
                        "pending": [["ack", 0, "token-1", null]],
                        "suspended": [],
                        "join_node_ids": [],
                        "join_outstanding": [],
                        "join_waiters": {}
                    }
                }))
                .unwrap(),
                false,
            )
            .unwrap();

        block_on(store.project_lane_message(NewProjectedLaneMessage {
            message_id: "msg:provider-event-ack".to_owned(),
            namespace: "docs".to_owned(),
            purpose: "agent_event".to_owned(),
            inbox_id: "agent-provider-events".to_owned(),
            conversation_id: "memory-conversation".to_owned(),
            recipient_id: "agent-event-consumer".to_owned(),
            sender_id: "agent-runtime".to_owned(),
            msg_type: "agent.provider_event".to_owned(),
            status: "pending".to_owned(),
            created_at: now_seconds(),
            available_at: now_seconds(),
            run_id: Some("memory-run".to_owned()),
            step_id: Some("provider-response:response-1".to_owned()),
            correlation_id: Some("provider-event-ack".to_owned()),
            payload_json: Some(serde_json::to_string(&typed_event).unwrap()),
            error_json: None,
        }))
        .unwrap();
        assert_eq!(
            block_on(
                store.claim_projected_lane_messages_filtered(LaneMessageClaimFilter {
                    namespace: "docs".to_owned(),
                    inbox_id: "agent-provider-events".to_owned(),
                    claimed_by: "rust-native-agent-event:claim-1".to_owned(),
                    message_ids: Some(vec!["msg:provider-event-ack".to_owned()]),
                    run_id: Some("memory-run".to_owned()),
                    msg_type: Some("agent.provider_event".to_owned()),
                    recipient_id: Some("agent-event-consumer".to_owned()),
                    limit: 1,
                    lease_seconds: 60,
                })
            )
            .unwrap()
            .len(),
            1
        );
        let mut ack_worker_lane = worker_lane();
        ack_worker_lane.step_id = Some("ack".to_owned());
        block_on(store.project_lane_message(ack_worker_lane)).unwrap();
        assert_eq!(
            block_on(
                store.claim_projected_lane_messages_filtered(LaneMessageClaimFilter {
                    namespace: "workflow".to_owned(),
                    inbox_id: "workflow-runtime".to_owned(),
                    claimed_by: "rust-native-worker#claim-1".to_owned(),
                    message_ids: Some(vec!["lane-noop-1".to_owned()]),
                    run_id: Some("memory-run".to_owned()),
                    msg_type: Some("workflow.step.execute".to_owned()),
                    recipient_id: Some("rust-native-worker".to_owned()),
                    limit: 1,
                    lease_seconds: 60,
                })
            )
            .unwrap()
            .len(),
            1
        );

        let effect: RecordedWorkerSuccessEffect = serde_json::from_value(json!({
            "contract_version": 1,
            "effect_id": "native-provider-event-ack-effect",
            "status": "success",
            "state_update": [["u", {
                "agent_event_route": "done",
                "agent_event_claim": null
            }]],
            "successors": [],
            "route_next": [],
            "result": {"workflow_status": "succeeded"},
            "provider_event_acknowledgements": [{
                "message_id": "msg:provider-event-ack",
                "claimed_by": "rust-native-agent-event:claim-1",
                "event_id": "provider-event-ack"
            }]
        }))
        .unwrap();
        let current =
            block_on(store.named_projection(RUNTIME_CURRENT_STATE_NAMESPACE, "memory-run"))
                .unwrap()
                .unwrap();
        let lane = block_on(store.projected_lane_message("msg:provider-event-ack"))
            .unwrap()
            .unwrap();
        let event: kogwistar_contracts::DurableProviderEventV1 =
            serde_json::from_str(lane.payload_json.as_deref().unwrap()).unwrap();
        let run = block_on(store.server_run("memory-run")).unwrap().unwrap();
        let live_state = store.state.read().unwrap();
        let runtime_state = recorded_state_for(
            &live_state,
            "memory-run",
            "memory-workflow",
            "memory-conversation",
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            current.payload["state"]["_rt_graph_scope"]["storage_namespace"],
            "docs"
        );
        assert_eq!(current.payload["state"]["_rt_run_owner_id"], "user-1");
        assert_eq!(lane.namespace, "docs");
        assert_eq!(lane.status, "claimed");
        assert_eq!(
            lane.claimed_by.as_deref(),
            Some("rust-native-agent-event:claim-1")
        );
        assert_eq!(lane.purpose, "agent_event");
        assert_eq!(lane.inbox_id, "agent-provider-events");
        assert_eq!(lane.recipient_id, "agent-event-consumer");
        assert_eq!(lane.sender_id, "agent-runtime");
        assert_eq!(lane.msg_type, "agent.provider_event");
        assert_eq!(lane.run_id.as_deref(), Some("memory-run"));
        assert_eq!(lane.conversation_id, "memory-conversation");
        assert_eq!(lane.step_id.as_deref(), Some(event.trace.step_id.as_str()));
        assert_eq!(lane.correlation_id.as_deref(), Some("provider-event-ack"));
        assert_eq!(event.event_id, "provider-event-ack");
        assert_eq!(event.trace.run_id, "memory-run");
        assert_eq!(event.trace.producer_step_seq, Some(0));
        assert_eq!(runtime_state.state["agent_event_handling_step_seq"], 0);
        assert_eq!(runtime_state.last_step_seq, 0);
        drop(live_state);
        assert_eq!(run.user_id.as_deref(), Some("user-1"));
        assert_eq!(
            current.payload["state"]["agent_event_current"],
            serde_json::to_value(&event).unwrap()
        );
        assert_eq!(
            current.payload["state"]["agent_event_claim"],
            json!({
                "message_id": "msg:provider-event-ack",
                "claimed_by": "rust-native-agent-event:claim-1",
                "event_id": "provider-event-ack"
            })
        );
        let mut worker_handoff = handoff("rust-native-worker#claim-1");
        worker_handoff.step_id = "ack".to_owned();
        let mut unbound = effect.clone();
        unbound.provider_event_acknowledgements[0].claimed_by = "other-claim".to_owned();
        assert!(
            store
                .apply_claimed_recorded_worker_effect(worker_handoff.clone(), unbound)
                .is_err()
        );
        let mut uncleared = effect.clone();
        uncleared.effect_id = "native-provider-event-ack-uncleared".to_owned();
        uncleared.state_update.clear();
        let uncleared_error = store
            .apply_claimed_recorded_worker_effect(worker_handoff.clone(), uncleared)
            .unwrap_err();
        assert!(
            uncleared_error
                .to_string()
                .contains("must clear the persisted claim"),
            "unexpected rejection: {uncleared_error}"
        );
        assert_eq!(
            block_on(store.projected_lane_message("msg:provider-event-ack"))
                .unwrap()
                .unwrap()
                .status,
            "claimed"
        );

        let graph_scope = GraphScope {
            namespace: "docs".to_owned(),
            workspace_id: Some("workspace-1".to_owned()),
            graph_space: Some("conversation".to_owned()),
        };
        let mutation = |event_id: &str, record_id: &str| {
            let metadata = json!({
                "entity_type": "workflow_step_exec",
                "run_id": "memory-run",
                "conversation_id": "memory-conversation",
                "namespace": "docs",
                "workspace_id": "workspace-1",
                "graph_space": "conversation",
                "in_conversation_chain": false
            });
            let payload = json!({
                "id": record_id,
                "label": "ack step",
                "type": "entity",
                "summary": "ack step",
                "doc_id": record_id,
                "metadata": metadata,
                "properties": {},
                "embedding": null
            });
            GraphMutation {
                scope: graph_scope.clone(),
                table: "gke_nodes".to_owned(),
                entity_kind: "node".to_owned(),
                event_id: event_id.to_owned(),
                op: "ADD".to_owned(),
                record: kogwistar_store::GraphRecord {
                    id: record_id.to_owned(),
                    document: Some("ack step".to_owned()),
                    metadata: payload["metadata"].as_object().unwrap().clone(),
                    embedding: None,
                },
                payload,
                embedding_dim: 0,
            }
        };
        block_on(store.apply_graph_mutation(mutation("ack-graph-conflict-v1", "existing-step")))
            .unwrap();
        let conflicting_graph = GraphMutationBatch {
            mutations: vec![mutation("ack-graph-conflict-v1", "different-step")],
            index_jobs: Vec::new(),
        };
        assert!(
            store
                .apply_claimed_recorded_worker_effect_with_graph(
                    worker_handoff.clone(),
                    effect.clone(),
                    conflicting_graph,
                )
                .is_err()
        );
        assert_eq!(
            block_on(store.projected_lane_message("msg:provider-event-ack"))
                .unwrap()
                .unwrap()
                .status,
            "claimed",
            "failed graph projection must not acknowledge provider lane"
        );
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 20))
                .unwrap()
                .iter()
                .filter(|event| event.event_type == "workflow.provider_event.handled.v1")
                .count(),
            0,
            "failed graph projection must not append handled trace"
        );
        let graph_batch = GraphMutationBatch {
            mutations: vec![mutation("ack-graph-event-v1", "ack-step")],
            index_jobs: vec![NewIndexJob {
                job_id: "ack-index-job-v1".to_owned(),
                namespace: "docs".to_owned(),
                entity_kind: "node".to_owned(),
                entity_id: "ack-step".to_owned(),
                index_kind: "test-index".to_owned(),
                op: "UPSERT".to_owned(),
                payload_json: None,
                max_retries: 3,
            }],
        };
        let applied = store
            .apply_claimed_recorded_worker_effect_with_graph(
                worker_handoff.clone(),
                effect.clone(),
                graph_batch.clone(),
            )
            .unwrap();
        let lane = block_on(store.projected_lane_message("msg:provider-event-ack"))
            .unwrap()
            .unwrap();
        assert_eq!(lane.status, "completed");
        assert!(lane.claimed_by.is_none());
        let current =
            block_on(store.named_projection(RUNTIME_CURRENT_STATE_NAMESPACE, "memory-run"))
                .unwrap()
                .unwrap();
        assert!(current.payload["state"]["agent_event_claim"].is_null());
        assert_eq!(current.payload["state"]["agent_event_route"], "done");
        let handled = block_on(store.server_run_events("memory-run", 0, 20))
            .unwrap()
            .into_iter()
            .filter(|event| event.event_type == "workflow.provider_event.handled.v1")
            .collect::<Vec<_>>();
        assert_eq!(handled.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&handled[0].payload_json).unwrap()["event_id"],
            "provider-event-ack"
        );

        assert_eq!(
            block_on(store.graph_projection_records(GraphProjectionRead {
                scope: graph_scope,
                table: "gke_nodes".to_owned(),
                ids: Some(vec!["ack-step".to_owned()]),
                metadata: Default::default(),
                limit: 10,
            }))
            .unwrap()
            .len(),
            1
        );
        assert_eq!(
            block_on(store.index_jobs(None, None, None, None, None, 10))
                .unwrap()
                .iter()
                .filter(|job| job.job_id == "ack-index-job-v1")
                .count(),
            1
        );
        let replay = store
            .apply_claimed_recorded_worker_effect_with_graph(worker_handoff, effect, graph_batch)
            .unwrap();
        assert!(replay.idempotent);
        assert_eq!(replay.event_seq, applied.event_seq);
        assert_eq!(
            block_on(store.server_run_events("memory-run", 0, 20))
                .unwrap()
                .iter()
                .filter(|event| event.event_type == "workflow.provider_event.handled.v1")
                .count(),
            1
        );
    }

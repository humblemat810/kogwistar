use super::*;

impl InMemoryStore {
    /// Atomically publishes a provider event to graph, inbox, and run trace.
    /// This is process-local atomicity only; InMemoryStore is not durable.
    pub fn persist_provider_event_publication(
        &self,
        publication: ProviderEventPublicationCommit,
    ) -> StoreResult<bool> {
        let ProviderEventPublicationCommit {
            run_id,
            owner_id,
            conversation_id,
            namespace,
            provider_event_json,
            graph_mutations,
            index_jobs,
            lane,
            run_event_type,
            run_event_payload_json,
        } = publication;
        let batch = GraphMutationBatch {
            mutations: graph_mutations,
            index_jobs,
        };
        let provider_event: kogwistar_contracts::DurableProviderEventV1 =
            serde_json::from_str(&provider_event_json).map_err(json_error)?;
        provider_event.event.validate().map_err(runtime_error)?;
        let event_id = provider_event.event_id;
        validate_graph_mutation_batch(&batch)?;
        if run_id.trim().is_empty()
            || owner_id.trim().is_empty()
            || conversation_id.trim().is_empty()
            || namespace.trim().is_empty()
            || event_id.trim().is_empty()
            || run_event_type != "workflow.provider_event.v1"
            || batch.mutations.iter().any(|mutation| {
                mutation.scope.namespace != namespace
                    || mutation.scope.graph_space.as_deref() != Some("conversation")
            })
            || lane.message_id != format!("msg:{event_id}")
            || lane.namespace != namespace
            || lane.purpose != "agent_event"
            || lane.inbox_id != "agent-provider-events"
            || lane.conversation_id != conversation_id
            || lane.recipient_id != "agent-event-consumer"
            || lane.sender_id != "agent-runtime"
            || lane.msg_type != "agent.provider_event"
            || lane.status != "pending"
            || lane.run_id.as_deref() != Some(run_id.as_str())
            || lane.correlation_id.as_deref() != Some(event_id.as_str())
            || provider_event.trace.run_id != run_id
            || provider_event.trace.turn_id.trim().is_empty()
            || provider_event.trace.workflow_node_id.trim().is_empty()
            || provider_event.trace.step_id.trim().is_empty()
            || provider_event.trace.provider_id.trim().is_empty()
            || provider_event.trace.attempt <= 0
            || lane.payload_json.as_deref() != Some(provider_event_json.as_str())
        {
            return Err(runtime_conflict(
                "provider-event publication fields do not match its graph, lane, or run scope",
            ));
        }
        let run_trace: Value = serde_json::from_str(&run_event_payload_json).map_err(json_error)?;
        if run_trace.get("event_id").and_then(Value::as_str) != Some(event_id.as_str()) {
            return Err(runtime_conflict(
                "provider-event run trace must identify the published event",
            ));
        }
        let now = now_ms();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let run = state
            .server_runs
            .get(&run_id)
            .ok_or_else(|| runtime_conflict("provider-event run does not exist"))?;
        if run.user_id.as_deref() != Some(owner_id.as_str())
            || run.conversation_id != conversation_id
            || run.cancel_requested
        {
            return Err(runtime_conflict(
                "provider-event owner, conversation, or run state changed",
            ));
        }

        let existing_lane = state.lane_messages.get(&lane.message_id);
        let existing_run_event = state.server_run_events.get(&run_id).and_then(|events| {
            events.iter().find(|event| {
                event.event_type == run_event_type
                    && serde_json::from_str::<Value>(&event.payload_json)
                        .ok()
                        .is_some_and(|payload| payload["event_id"] == event_id)
            })
        });
        if existing_lane.is_some() || existing_run_event.is_some() {
            let lane_matches = existing_lane.is_some_and(|stored| {
                stored.namespace == lane.namespace
                    && stored.purpose == lane.purpose
                    && stored.inbox_id == lane.inbox_id
                    && stored.conversation_id == lane.conversation_id
                    && stored.recipient_id == lane.recipient_id
                    && stored.sender_id == lane.sender_id
                    && stored.msg_type == lane.msg_type
                    && stored.run_id == lane.run_id
                    && stored.step_id == lane.step_id
                    && stored.correlation_id == lane.correlation_id
                    && stored.payload_json == lane.payload_json
            });
            let trace_matches = existing_run_event
                .is_some_and(|stored| stored.payload_json == run_event_payload_json);
            if !lane_matches || !trace_matches {
                return Err(runtime_conflict(
                    "provider-event replay conflicts with stored lane or trace",
                ));
            }
            for mutation in &batch.mutations {
                let event = state
                    .namespaces
                    .get(&namespace)
                    .and_then(|scope| {
                        scope
                            .event_seq_by_id
                            .get(&mutation.event_id)
                            .and_then(|seq| scope.events.iter().find(|event| event.seq == *seq))
                    })
                    .ok_or_else(|| {
                        runtime_conflict("provider-event replay is missing graph projection")
                    })?;
                validate_graph_mutation_replay(mutation, event)?;
            }
            return Ok(false);
        }
        if state.server_run_events.get(&run_id).is_some_and(|events| {
            events.iter().any(|event| {
                event.event_type == run_event_type
                    && serde_json::from_str::<Value>(&event.payload_json)
                        .ok()
                        .is_some_and(|payload| payload["event_id"] == event_id)
            })
        }) {
            return Err(runtime_conflict("provider-event run trace already exists"));
        }
        let mut new_mutations = Vec::new();
        for mutation in batch.mutations {
            let existing = state.namespaces.get(&namespace).and_then(|scope| {
                scope
                    .event_seq_by_id
                    .get(&mutation.event_id)
                    .and_then(|seq| scope.events.iter().find(|event| event.seq == *seq))
            });
            if let Some(existing) = existing {
                validate_graph_mutation_replay(&mutation, existing)?;
            } else {
                new_mutations.push(mutation);
            }
        }

        for mutation in new_mutations {
            let scope = InMemoryStore::scope_mut(&mut state, &namespace);
            let seq = scope.next_event_seq + 1;
            let event = EntityEvent {
                namespace: namespace.clone(),
                seq,
                event_id: mutation.event_id.clone(),
                entity_kind: mutation.entity_kind,
                entity_id: mutation.record.id.clone(),
                op: mutation.op,
                payload: mutation.payload,
            };
            scope.next_event_seq = seq;
            scope.event_seq_by_id.insert(event.event_id.clone(), seq);
            scope.events.push(event);
            let projection = state.graph_projections.entry(mutation.scope).or_default();
            let key = (mutation.table, mutation.record.id.clone());
            if !projection.records.contains_key(&key) {
                projection.record_order.push(key.clone());
            }
            projection.records.insert(key, mutation.record);
        }
        for job in batch.index_jobs {
            super::super::enqueue_index_job_into_state(&mut state, job);
        }
        insert_initial_lane(&mut state, lane);
        let events = state.server_run_events.entry(run_id.clone()).or_default();
        events.push(ServerRunEvent {
            seq: events.last().map_or(1, |event| event.seq + 1),
            run_id,
            event_type: run_event_type,
            payload_json: run_event_payload_json,
            created_at_ms: now,
        });
        Ok(true)
    }
}

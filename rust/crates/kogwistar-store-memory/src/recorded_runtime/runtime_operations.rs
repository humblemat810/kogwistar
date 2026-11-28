use super::*;

// PYTHON_REFERENCE_V1: rust=rust/crates/kogwistar-store-memory/src/recorded_runtime/runtime_operations.rs#apply_recorded_runtime_transition; python=kogwistar/engine_core/in_memory_meta.py#append_server_run_event+update_server_run; rust_test=rust/crates/kogwistar-store-memory/src/recorded_runtime/tests/admission.rs#recorded_transition_is_atomic_replayable_and_projected_in_memory; python_test=tests/core/test_recorded_transition_identity.py#test_metadata_stores_reject_duplicate_recorded_transition_ids; note=Rust adds an atomic reducer transaction; Python remains primitive append/update and rejects duplicate IDs.
// PYTHON_REFERENCE_V1: rust=rust/crates/kogwistar-store-memory/src/recorded_runtime/runtime_operations.rs#admit_server_run_with_start; python=kogwistar/engine_core/in_memory_meta.py#create_server_run+append_server_run_event,kogwistar/messaging/service.py#project_lane_message; rust_test=rust/crates/kogwistar-store-memory/src/recorded_runtime/tests/admission.rs#runtime_admission_atomically_records_start_and_first_lane; python_test=tests/core/test_in_memory_meta_store.py#test_in_memory_meta_retry_and_run_cancel_contract,tests/core/test_lane_message_meta_store_contract.py#test_lane_message_projection_contract; note=Rust admission is one process-local atomic write; Python's in-memory primitives remain separately callable.
impl InMemoryStore {
    /// Atomically admits a run, records its admission event and
    /// start transition, and queues its first worker step under one writer lock.
    pub fn admit_server_run_with_start(
        &self,
        run: ServerRunCreate,
        admission_payload: Value,
        transition: RecordedRuntimeTransition,
        lane: NewProjectedLaneMessage,
    ) -> StoreResult<RecordedTransitionResult> {
        validate_runtime_admission(&run, &transition, &lane)?;
        validate_runtime_admission_payload(&run, &admission_payload)?;
        let admission_payload_json =
            serde_json::to_string(&admission_payload).map_err(json_error)?;
        let transition_digest = transition_digest(&transition).map_err(runtime_error)?;
        let now = now_ms();

        let make_run = |created_at_ms| ServerRun {
            run_id: run.run_id.clone(),
            conversation_id: run.conversation_id.clone(),
            workflow_id: run.workflow_id.clone(),
            user_id: run.user_id.clone(),
            user_turn_node_id: Some(run.user_turn_node_id.clone()),
            assistant_turn_node_id: None,
            status: "queued".to_owned(),
            cancel_requested: false,
            result_json: None,
            error_json: None,
            created_at_ms,
            updated_at_ms: created_at_ms,
            started_at_ms: None,
            finished_at_ms: None,
        };

        // Preflight reducer and serialization before touching shared state.
        let mut preflight = State::default();
        preflight
            .server_runs
            .insert(run.run_id.clone(), make_run(now));
        preflight.server_run_events.insert(
            run.run_id.clone(),
            vec![ServerRunEvent {
                seq: 1,
                run_id: run.run_id.clone(),
                event_type: "run.created".to_owned(),
                payload_json: admission_payload_json.clone(),
                created_at_ms: now,
            }],
        );
        apply_transition(&mut preflight, transition.clone(), None, false)?;

        let mut state = self.state.write().expect("in-memory store lock poisoned");
        if let Some(existing) = state.server_runs.get(&run.run_id) {
            let replay = recorded_transition_by_id(&state, &transition.transition_id)?;
            let admission_event_matches = state
                .server_run_events
                .get(&run.run_id)
                .and_then(|events| events.first())
                .is_some_and(|event| {
                    event.event_type == "run.created"
                        && event.payload_json == admission_payload_json
                });
            let lane_matches = state
                .lane_messages
                .get(&lane.message_id)
                .is_some_and(|stored| {
                    stored.namespace == lane.namespace
                        && stored.purpose
                            == if lane.purpose.is_empty() {
                                "user_visible"
                            } else {
                                lane.purpose.as_str()
                            }
                        && stored.inbox_id == lane.inbox_id
                        && stored.conversation_id == lane.conversation_id
                        && stored.recipient_id == lane.recipient_id
                        && stored.sender_id == lane.sender_id
                        && stored.msg_type == lane.msg_type
                        && stored.run_id.as_deref() == Some(run.run_id.as_str())
                        && stored.payload_json == lane.payload_json
                        && stored.step_id == lane.step_id
                        && stored.correlation_id == lane.correlation_id
                        && stored.created_at == lane.created_at
                        && stored.available_at == lane.available_at
                });
            if existing.conversation_id != run.conversation_id
                || existing.workflow_id != run.workflow_id
                || existing.user_id != run.user_id
                || existing.user_turn_node_id.as_deref() != Some(&run.user_turn_node_id)
                || !admission_event_matches
                || !lane_matches
                || replay
                    .as_ref()
                    .is_none_or(|(stored, _)| stored.request_digest != transition_digest)
            {
                return Err(runtime_conflict(
                    "runtime admission replay conflicts with existing run, transition, or lane",
                ));
            }
            return apply_transition(&mut state, transition, None, false);
        }
        if state.lane_messages.contains_key(&lane.message_id) {
            return Err(runtime_conflict(
                "runtime admission lane message ID already exists",
            ));
        }
        if state.server_run_events.contains_key(&run.run_id)
            || recorded_transition_by_id(&state, &transition.transition_id)?.is_some()
        {
            return Err(runtime_conflict(
                "runtime admission found orphaned run events or a reused transition ID",
            ));
        }

        state.server_runs.insert(run.run_id.clone(), make_run(now));
        state.server_run_events.insert(
            run.run_id.clone(),
            vec![ServerRunEvent {
                seq: 1,
                run_id: run.run_id.clone(),
                event_type: "run.created".to_owned(),
                payload_json: admission_payload_json,
                created_at_ms: now,
            }],
        );
        let started = apply_transition(&mut state, transition, None, false)?;
        insert_initial_lane(&mut state, lane);
        Ok(started)
    }

    // PYTHON_REFERENCE_V1: rust=rust/crates/kogwistar-store-memory/src/recorded_runtime/runtime_operations.rs#admit_server_run_with_graph_and_start; python=kogwistar/server/chat_service_run_execution.py#submit_turn_for_answer; rust_test=rust/crates/kogwistar-store-memory/src/recorded_runtime/tests/admission.rs#runtime_admission_commits_graph_and_run_as_one_unit; python_test=tests/server/test_chat_service.py#test_submit_turn_for_answer_is_transactional
    /// Atomically commits initial graph/index effects and run/start/lane state
    /// under the same in-process writer lock, matching Python's conversation
    /// unit-of-work boundary. This is volatile memory atomicity, not durability.
    pub fn admit_server_run_with_graph_and_start(
        &self,
        graph_batch: GraphMutationBatch,
        run: ServerRunCreate,
        admission_payload: Value,
        transition: RecordedRuntimeTransition,
        lane: NewProjectedLaneMessage,
    ) -> StoreResult<RecordedTransitionResult> {
        self.admit_server_run_with_graph_and_start_if_unchanged(
            graph_batch,
            &[],
            run,
            admission_payload,
            transition,
            lane,
        )
    }

    /// Atomically admits graph effects and runtime state only if each supplied
    /// projection snapshot still matches under the writer lock.
    pub fn admit_server_run_with_graph_and_start_if_unchanged(
        &self,
        graph_batch: GraphMutationBatch,
        expected_projections: &[GraphProjectionExpectation],
        run: ServerRunCreate,
        admission_payload: Value,
        transition: RecordedRuntimeTransition,
        lane: NewProjectedLaneMessage,
    ) -> StoreResult<RecordedTransitionResult> {
        validate_graph_mutation_batch(&graph_batch)?;

        let mut committed = self.state.write().expect("in-memory store lock poisoned");
        let replaying_existing_run = committed.server_runs.contains_key(&run.run_id);
        if replaying_existing_run {
            for mutation in &graph_batch.mutations {
                let existing = committed
                    .namespaces
                    .get(&mutation.scope.namespace)
                    .and_then(|namespace| {
                        namespace
                            .event_seq_by_id
                            .get(&mutation.event_id)
                            .and_then(|seq| namespace.events.iter().find(|event| event.seq == *seq))
                    })
                    .ok_or_else(|| {
                        runtime_conflict(
                            "runtime admission replay is missing its committed graph events",
                        )
                    })?;
                validate_graph_mutation_replay(mutation, existing)?;
            }
            for job in &graph_batch.index_jobs {
                let existing = committed.index_jobs.get(&job.job_id).ok_or_else(|| {
                    runtime_conflict(
                        "runtime admission replay is missing its committed index intents",
                    )
                })?;
                if existing.namespace != job.namespace
                    || existing.entity_kind != job.entity_kind
                    || existing.entity_id != job.entity_id
                    || existing.index_kind != job.index_kind
                    || existing.op != job.op
                    || existing.max_retries != job.max_retries
                    || existing.payload_json != job.payload_json
                {
                    return Err(runtime_conflict(
                        "runtime admission replay changed its graph index intent",
                    ));
                }
            }
        }

        if !replaying_existing_run {
            for expectation in expected_projections {
                let read = &expectation.read;
                let mut rows = committed
                    .graph_projections
                    .get(&read.scope)
                    .map(|projection| {
                        projection
                            .record_order
                            .iter()
                            .filter(|(table, _)| table == &read.table)
                            .filter_map(|key| projection.records.get(key))
                            .filter(|record| read.metadata.matches(&record.metadata))
                            .cloned()
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                if let Some(ids) = &read.ids {
                    rows.retain(|record| ids.contains(&record.id));
                }
                rows.truncate(read.limit);
                if rows != expectation.records {
                    return Err(runtime_conflict(
                        "graph projection changed during runtime admission",
                    ));
                }
            }
        }

        // Stage against a private copy. The original store lock remains held,
        // so readers cannot observe graph effects without the run admission.
        let staged_store = InMemoryStore {
            state: Arc::new(RwLock::new(committed.clone())),
        };
        if !replaying_existing_run {
            let mut staged = staged_store
                .state
                .write()
                .expect("staged in-memory store lock poisoned");
            super::super::apply_graph_mutation_batch_to_state(&mut staged, graph_batch)?;
        }
        let result =
            staged_store.admit_server_run_with_start(run, admission_payload, transition, lane)?;
        *committed = staged_store
            .state
            .read()
            .expect("staged in-memory store lock poisoned")
            .clone();
        Ok(result)
    }

    /// Atomically records a Rust/Python-compatible runtime transition in the
    /// process-local store. One write lock is the transaction boundary; no
    /// resolver, provider, or graph callback runs while that lock is held.
    pub fn apply_recorded_runtime_transition(
        &self,
        transition: RecordedRuntimeTransition,
        abort_after_writes: bool,
    ) -> StoreResult<RecordedTransitionResult> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        apply_transition(&mut state, transition, None, abort_after_writes)
    }

    /// Atomically resumes a suspended token and queues its Rust-native worker
    /// continuation under the same process-local write lock.
    pub fn resume_recorded_runtime_token(
        &self,
        run_id: &str,
        workflow_id: &str,
        conversation_id: &str,
        node_id: &str,
        token_id: &str,
        resume_payload: Option<Value>,
    ) -> StoreResult<RecordedTransitionResult> {
        let mut committed = self.state.write().expect("in-memory store lock poisoned");
        let mut staged = committed.clone();
        let current = recorded_state_for(&staged, run_id, workflow_id, conversation_id)?
            .ok_or_else(|| {
                runtime_conflict(format!("run {run_id:?} has no recorded runtime state"))
            })?;
        let parent = current
            .frontier
            .suspended
            .iter()
            .find(|(node, _, token, _)| node == node_id && token == token_id)
            .and_then(|(_, _, _, parent)| parent.clone());
        let frontier =
            frontier_after_worker_resume(&current.frontier, node_id, token_id, parent.as_deref())
                .map_err(runtime_error)?;
        let expected_event_seq = staged
            .server_run_events
            .get(run_id)
            .and_then(|events| events.last())
            .map_or(0, |event| event.seq);
        let result = apply_transition(
            &mut staged,
            RecordedRuntimeTransition {
                contract_version: RECORDED_RUNTIME_CONTRACT_VERSION,
                transition_id: format!("resume-{run_id}-{token_id}-{expected_event_seq}"),
                expected_event_seq,
                kind: RecordedTransitionKind::ResumeResult,
                run_id: run_id.to_owned(),
                workflow_id: workflow_id.to_owned(),
                conversation_id: conversation_id.to_owned(),
                user_id: None,
                user_turn_node_id: None,
                step_seq: current.last_step_seq.saturating_add(1),
                node_id: Some(node_id.to_owned()),
                token_id: Some(token_id.to_owned()),
                parent_token_id: parent.clone(),
                initial_state: None,
                state_update: Vec::new(),
                update: None,
                state_schema: Map::new(),
                frontier: Some(frontier),
                result: None,
                wait_reason: None,
                resume_payload,
                errors: Vec::new(),
            },
            None,
            false,
        )?;
        let step_seq = result.reduced.state.last_step_seq.saturating_add(1);
        let message_id = format!(
            "lane|{}",
            stable_id(
                "runtime.worker.request",
                &[
                    run_id.to_owned(),
                    token_id.to_owned(),
                    node_id.to_owned(),
                    step_seq.to_string(),
                ],
            )
        );
        let op = result
            .reduced
            .state
            .state
            .get("_rt_node_ops")
            .and_then(Value::as_object)
            .and_then(|ops| ops.get(node_id))
            .cloned()
            .unwrap_or_else(|| Value::String("noop".to_owned()));
        let join_mask = result
            .reduced
            .state
            .frontier
            .pending
            .iter()
            .find(|(_, _, token, _)| token == token_id)
            .map_or(0, |(_, mask, _, _)| *mask);
        let payload = RuntimeStepExecutePayload::from_recorded_state(
            &result.reduced.state,
            RuntimeStepExecuteRequest {
                node_id: node_id.to_owned(),
                op,
                join_mask,
                token_id: token_id.to_owned(),
                parent_token_id: parent,
                step_seq,
                expected_event_seq: result.event_seq,
                resume_effect: result.reduced.state.resume_payload.clone(),
            },
        );
        let now = now_seconds();
        insert_initial_lane(
            &mut staged,
            NewProjectedLaneMessage {
                message_id,
                namespace: "workflow".to_owned(),
                purpose: "system".to_owned(),
                inbox_id: "workflow-runtime".to_owned(),
                conversation_id: conversation_id.to_owned(),
                recipient_id: "rust-native-worker".to_owned(),
                sender_id: "rust-scheduler".to_owned(),
                msg_type: "workflow.step.execute".to_owned(),
                status: "pending".to_owned(),
                created_at: now,
                available_at: now,
                run_id: Some(run_id.to_owned()),
                step_id: Some(node_id.to_owned()),
                correlation_id: Some(run_id.to_owned()),
                payload_json: Some(serde_json::to_string(&payload).map_err(json_error)?),
                error_json: None,
            },
        );
        *committed = staged;
        Ok(result)
    }

    /// Atomically cancels recorded runtime state and all outstanding run lanes.
    pub fn cancel_recorded_runtime_run(&self, run_id: &str) -> StoreResult<()> {
        let mut committed = self.state.write().expect("in-memory store lock poisoned");
        let mut staged = committed.clone();
        let Some(run) = staged.server_runs.get(run_id).cloned() else {
            return Ok(());
        };
        let current = recorded_state_for(&staged, run_id, &run.workflow_id, &run.conversation_id)?;
        if let Some(runtime) = current.filter(|state| !state.status.is_terminal()) {
            let expected_event_seq = staged
                .server_run_events
                .get(run_id)
                .and_then(|events| events.last())
                .map_or(0, |event| event.seq);
            apply_transition(
                &mut staged,
                RecordedRuntimeTransition {
                    contract_version: RECORDED_RUNTIME_CONTRACT_VERSION,
                    transition_id: format!("cancel-{run_id}-{expected_event_seq}"),
                    expected_event_seq,
                    kind: RecordedTransitionKind::Cancel,
                    run_id: run_id.to_owned(),
                    workflow_id: run.workflow_id,
                    conversation_id: run.conversation_id,
                    user_id: None,
                    user_turn_node_id: None,
                    step_seq: runtime.last_step_seq.max(0),
                    node_id: runtime.last_node_id,
                    token_id: runtime.last_token_id,
                    parent_token_id: runtime.last_parent_token_id,
                    initial_state: None,
                    state_update: Vec::new(),
                    update: None,
                    state_schema: Map::new(),
                    frontier: None,
                    result: None,
                    wait_reason: None,
                    resume_payload: None,
                    errors: Vec::new(),
                },
                None,
                false,
            )?;
        } else if let Some(run) = staged.server_runs.get_mut(run_id) {
            run.cancel_requested = true;
            if !matches!(run.status.as_str(), "cancelled" | "failed" | "succeeded") {
                run.status = "cancelling".to_owned();
            }
            run.updated_at_ms = now_ms();
        }
        for lane in staged.lane_messages.values_mut().filter(|lane| {
            lane.run_id.as_deref() == Some(run_id)
                && !matches!(
                    lane.status.as_str(),
                    "completed" | "failed" | "cancelled" | "dead-letter"
                )
        }) {
            lane.status = "cancelled".to_owned();
            lane.claimed_by = None;
            lane.lease_until = None;
        }
        *committed = staged;
        Ok(())
    }

    // PYTHON_REFERENCE_V1: rust=rust/crates/kogwistar-store-memory/src/recorded_runtime/runtime_operations.rs#apply_claimed_recorded_worker_effect; python=kogwistar/agent/event_journal.py#acknowledge,kogwistar/messaging/service.py#ack; fixture=contracts/golden/agent-durable-provider-event-v1.json; rust_test=rust/crates/kogwistar-store-memory/src/recorded_runtime/tests/publication_effects.rs#provider_event_acknowledgement_and_run_trace_are_atomic_and_idempotent; python_test=tests/agent/test_agent_event_journal.py#test_event_journal_persists_semantic_event_then_acknowledges_after_handler; note=claim identity, successful state transition, run handled event, and lane completion commit under one in-memory writer lock.
    /// Applies one claimed worker effect and acknowledges its lane in the same
    /// write-lock transaction. Retries require the original handoff and digest.
    pub fn apply_claimed_recorded_worker_effect(
        &self,
        handoff: RecordedWorkerHandoff,
        effect: RecordedWorkerSuccessEffect,
    ) -> StoreResult<RecordedTransitionResult> {
        self.apply_claimed_recorded_worker_effect_inner(handoff, effect, false)
    }

    fn apply_claimed_recorded_worker_effect_inner(
        &self,
        handoff: RecordedWorkerHandoff,
        effect: RecordedWorkerSuccessEffect,
        allow_graph_effect: bool,
    ) -> StoreResult<RecordedTransitionResult> {
        validate_handoff(&handoff)?;
        if effect.contract_version != RECORDED_RUNTIME_CONTRACT_VERSION
            || effect.effect_id.is_empty()
        {
            return Err(runtime_conflict(
                "worker effect contract_version/effect_id is invalid",
            ));
        }
        if ((!allow_graph_effect)
            && (effect.graph_mutation_batch.is_some() || effect.graph_mutation_batch_v2.is_some()))
            || !effect.provider_event_publications.is_empty()
            || effect.provider_event_acknowledgements.len() > 1
            || (!effect.provider_event_acknowledgements.is_empty()
                && effect.status != RuntimeWorkerEffectStatus::Success)
        {
            return Err(runtime_conflict(
                "in-memory worker result has unsupported graph/publication effects or provider-event acknowledgements",
            ));
        }
        let effect_digest = worker_effect_digest(&effect).map_err(runtime_error)?;
        let trace_events = effect.trace_events.clone();
        let usage = effect.usage.clone();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let lane = state
            .lane_messages
            .get(&handoff.message_id)
            .cloned()
            .ok_or_else(|| runtime_conflict("worker lane message does not exist"))?;
        if lane.run_id.as_deref() != Some(handoff.run_id.as_str())
            || lane.step_id.as_deref() != Some(handoff.step_id.as_str())
            || lane.correlation_id.as_deref() != Some(handoff.correlation_id.as_str())
        {
            return Err(runtime_conflict(
                "worker lane run/step/correlation identity differs",
            ));
        }
        if state
            .server_runs
            .get(&handoff.run_id)
            .is_some_and(|run| run.cancel_requested)
        {
            return Err(runtime_conflict(
                "worker lane belongs to a cancel-requested run",
            ));
        }
        if lane.status == "completed" {
            if let Some((persisted, event_seq)) =
                recorded_transition_by_id(&state, &effect.effect_id)?
                && persisted.worker_handoff.as_ref().is_some_and(|stored| {
                    stored == &handoff || stored.message_id == handoff.message_id
                })
            {
                if persisted.worker_effect_digest.as_deref() != Some(effect_digest.as_str()) {
                    return Err(runtime_conflict(
                        "worker handoff retried with different effect",
                    ));
                }
                if let Some((completed, completed_seq)) =
                    recorded_transition_by_id(&state, &format!("complete-{}", effect.effect_id))?
                    && completed.reduced.state.run_id == handoff.run_id
                {
                    return Ok(completed.result(completed_seq, true));
                }
                return Ok(persisted.result(event_seq, true));
            }
            return Err(runtime_conflict(
                "completed worker lane has no matching recorded effect",
            ));
        }
        if lane.status != "claimed"
            || lane.claimed_by.as_deref() != Some(handoff.claimed_by.as_str())
            || lane
                .lease_until
                .as_ref()
                .is_none_or(|lease_until| timestamp_i64(lease_until) < now_seconds())
        {
            return Err(runtime_conflict(
                "worker lane is not actively claimed by this handoff",
            ));
        }

        let payload: Value = serde_json::from_str(lane.payload_json.as_deref().unwrap_or("{}"))
            .map_err(json_error)?;
        let workflow_id = payload["workflow_id"].as_str().unwrap_or_default();
        let conversation_id = payload["conversation_id"].as_str().unwrap_or_default();
        let token_id = payload["token_id"]
            .as_str()
            .unwrap_or(handoff.run_id.as_str());
        let parent_token_id = payload["parent_token_id"].as_str();
        let current = recorded_state_for(&state, &handoff.run_id, workflow_id, conversation_id)?
            .ok_or_else(|| runtime_conflict("worker lane has no recorded runtime state"))?;
        if current
            .frontier
            .pending
            .first()
            .is_none_or(|(node, _, token, parent)| {
                node != &handoff.step_id
                    || token != token_id
                    || parent.as_deref() != parent_token_id
            })
        {
            return Err(runtime_conflict(
                "worker result is not next in canonical frontier order",
            ));
        }
        let step_seq = current.last_step_seq.saturating_add(1);
        let acknowledgement =
            if let Some(acknowledgement) = effect.provider_event_acknowledgements.first() {
                let lane = state
                    .lane_messages
                    .get(&acknowledgement.message_id)
                    .ok_or_else(|| {
                        runtime_conflict("provider event acknowledgement lane is missing")
                    })?;
                let event: kogwistar_contracts::DurableProviderEventV1 = lane
                    .payload_json
                    .as_deref()
                    .and_then(|payload| serde_json::from_str(payload).ok())
                    .ok_or_else(|| runtime_conflict("provider event payload is invalid"))?;
                let run = state
                    .server_runs
                    .get(&handoff.run_id)
                    .ok_or_else(|| runtime_conflict("provider event run is missing"))?;
                let claimed_state = current.state.get("agent_event_claim");
                let current_event = current.state.get("agent_event_current");
                let handler_step_seq = current
                    .state
                    .get("agent_event_handling_step_seq")
                    .and_then(Value::as_i64)
                    .filter(|seq| *seq >= 0)
                    .ok_or_else(|| {
                        runtime_conflict("provider event handler step sequence is invalid")
                    })?;
                let storage_namespace = current
                    .state
                    .get("_rt_graph_scope")
                    .and_then(|scope| scope.get("storage_namespace"))
                    .and_then(Value::as_str);
                if acknowledgement.message_id != format!("msg:{}", acknowledgement.event_id)
                    || lane.namespace != storage_namespace.unwrap_or_default()
                    || lane.purpose != "agent_event"
                    || lane.inbox_id != "agent-provider-events"
                    || lane.recipient_id != "agent-event-consumer"
                    || lane.sender_id != "agent-runtime"
                    || lane.msg_type != "agent.provider_event"
                    || lane.status != "claimed"
                    || lane.claimed_by.as_deref() != Some(acknowledgement.claimed_by.as_str())
                    || lane.run_id.as_deref() != Some(handoff.run_id.as_str())
                    || lane.conversation_id != current.conversation_id
                    || lane.step_id.as_deref() != Some(event.trace.step_id.as_str())
                    || lane.correlation_id.as_deref() != Some(acknowledgement.event_id.as_str())
                    || event.event_id != acknowledgement.event_id
                    || event.trace.run_id != handoff.run_id
                    || run.user_id.as_deref()
                        != current
                            .state
                            .get("_rt_run_owner_id")
                            .and_then(Value::as_str)
                    || event
                        .trace
                        .producer_step_seq
                        .is_some_and(|seq| seq < 0 || seq >= step_seq)
                    || handler_step_seq >= step_seq
                    || current_event != Some(&serde_json::to_value(&event).map_err(json_error)?)
                    || claimed_state
                        .and_then(|claim| claim.get("message_id"))
                        .and_then(Value::as_str)
                        != Some(acknowledgement.message_id.as_str())
                    || claimed_state
                        .and_then(|claim| claim.get("claimed_by"))
                        .and_then(Value::as_str)
                        != Some(acknowledgement.claimed_by.as_str())
                    || claimed_state
                        .and_then(|claim| claim.get("event_id"))
                        .and_then(Value::as_str)
                        != Some(acknowledgement.event_id.as_str())
                {
                    return Err(runtime_conflict(
                        "provider event acknowledgement is not bound to the active run claim",
                    ));
                }
                Some((
                    acknowledgement.message_id.clone(),
                    serde_json::to_string(&serde_json::json!({
                        "event_id": acknowledgement.event_id,
                        "message_id": acknowledgement.message_id,
                        "workflow_node_id": handoff.step_id,
                        "step_seq": step_seq,
                        "effect_id": effect.effect_id,
                    }))
                    .map_err(json_error)?,
                ))
            } else {
                None
            };
        let successors = match effect.status {
            RuntimeWorkerEffectStatus::Success => authoritative_runtime_successors_for_result(
                &current.static_routes,
                &handoff.step_id,
                &effect.successors,
                &effect.route_next,
                false,
            ),
            RuntimeWorkerEffectStatus::Suspended => Ok(Vec::new()),
            RuntimeWorkerEffectStatus::Failed => authoritative_runtime_successors_for_result(
                &current.static_routes,
                &handoff.step_id,
                &effect.successors,
                &effect.route_next,
                true,
            ),
        }
        .map_err(runtime_error)?;
        let terminal_failure =
            effect.status == RuntimeWorkerEffectStatus::Failed && successors.is_empty();
        let frontier = match effect.status {
            RuntimeWorkerEffectStatus::Success => frontier_after_worker_success(
                &current.frontier,
                &handoff.step_id,
                token_id,
                parent_token_id,
                step_seq,
                &RuntimeWorkerSuccessEffect { successors },
            ),
            RuntimeWorkerEffectStatus::Suspended => frontier_after_worker_suspend(
                &current.frontier,
                &handoff.step_id,
                token_id,
                parent_token_id,
            ),
            RuntimeWorkerEffectStatus::Failed if terminal_failure => {
                Ok(kogwistar_runtime::RuntimeFrontier::default())
            }
            RuntimeWorkerEffectStatus::Failed => frontier_after_worker_success(
                &current.frontier,
                &handoff.step_id,
                token_id,
                parent_token_id,
                step_seq,
                &RuntimeWorkerSuccessEffect { successors },
            ),
        }
        .map_err(runtime_error)?;
        let transition = RecordedRuntimeTransition {
            contract_version: RECORDED_RUNTIME_CONTRACT_VERSION,
            transition_id: effect.effect_id.clone(),
            expected_event_seq: state
                .server_run_events
                .get(&handoff.run_id)
                .and_then(|events| events.last())
                .map_or(0, |event| event.seq),
            kind: match effect.status {
                RuntimeWorkerEffectStatus::Success => RecordedTransitionKind::RecordedStepSuccess,
                RuntimeWorkerEffectStatus::Suspended => RecordedTransitionKind::Suspend,
                RuntimeWorkerEffectStatus::Failed if terminal_failure => {
                    RecordedTransitionKind::Fail
                }
                RuntimeWorkerEffectStatus::Failed => RecordedTransitionKind::RecordedStepSuccess,
            },
            run_id: handoff.run_id.clone(),
            workflow_id: workflow_id.to_owned(),
            conversation_id: conversation_id.to_owned(),
            user_id: None,
            user_turn_node_id: None,
            step_seq,
            node_id: Some(handoff.step_id.clone()),
            token_id: Some(token_id.to_owned()),
            parent_token_id: parent_token_id.map(str::to_owned),
            initial_state: None,
            state_update: effect.state_update,
            update: effect.update,
            state_schema: effect.state_schema,
            frontier: Some(frontier),
            result: effect.result.clone(),
            wait_reason: effect.wait_reason,
            resume_payload: effect.resume_payload,
            errors: effect.errors,
        };
        if acknowledgement.is_some() {
            let reduced =
                reduce_recorded_transition(Some(&current), &transition).map_err(runtime_error)?;
            if reduced
                .state
                .state
                .get("agent_event_claim")
                .is_none_or(|claim| !claim.is_null())
            {
                return Err(runtime_conflict(
                    "provider event acknowledgement must clear the persisted claim",
                ));
            }
        }
        let mut telemetry_events = Vec::new();
        if let Some(usage) = usage {
            telemetry_events.push((
                "workflow.usage.v1",
                serde_json::to_string(&serde_json::json!({
                    "run_id": handoff.run_id,
                    "step_id": handoff.step_id,
                    "token_id": token_id,
                    "effect_id": effect.effect_id,
                    "usage": usage,
                }))
                .map_err(json_error)?,
            ));
        }
        for (trace_index, trace) in trace_events.into_iter().enumerate() {
            telemetry_events.push((
                "workflow.trace.v1",
                serde_json::to_string(&serde_json::json!({
                    "run_id": handoff.run_id,
                    "step_id": handoff.step_id,
                    "token_id": token_id,
                    "effect_id": effect.effect_id,
                    "trace_index": trace_index,
                    "trace": trace,
                }))
                .map_err(json_error)?,
            ));
        }
        let mut staged = state.clone();
        let applied = apply_transition(
            &mut staged,
            transition,
            Some((handoff.clone(), effect_digest)),
            false,
        )?;
        let current_frontier = &applied.reduced.state.frontier;
        let unfinished = !current_frontier.pending.is_empty()
            || !current_frontier.suspended.is_empty()
            || current_frontier
                .join_outstanding
                .iter()
                .any(|value| *value != 0)
            || current_frontier
                .join_waiters
                .values()
                .any(|waiters| !waiters.is_empty());
        if unfinished {
            enqueue_pending_runtime_lanes(&mut staged, &applied.reduced.state, applied.event_seq)?;
        }
        let result = if unfinished || applied.reduced.state.status.is_terminal() {
            applied
        } else {
            let completed_state = &applied.reduced.state;
            let expected_event_seq = staged
                .server_run_events
                .get(&handoff.run_id)
                .and_then(|events| events.last())
                .map_or(0, |event| event.seq);
            apply_transition(
                &mut staged,
                RecordedRuntimeTransition {
                    contract_version: RECORDED_RUNTIME_CONTRACT_VERSION,
                    transition_id: format!("complete-{}", effect.effect_id),
                    expected_event_seq,
                    kind: RecordedTransitionKind::Complete,
                    run_id: handoff.run_id.clone(),
                    workflow_id: completed_state.workflow_id.clone(),
                    conversation_id: completed_state.conversation_id.clone(),
                    user_id: None,
                    user_turn_node_id: None,
                    step_seq: completed_state.last_step_seq,
                    node_id: completed_state.last_node_id.clone(),
                    token_id: completed_state.last_token_id.clone(),
                    parent_token_id: completed_state.last_parent_token_id.clone(),
                    initial_state: None,
                    state_update: Vec::new(),
                    update: None,
                    state_schema: Default::default(),
                    frontier: Some(kogwistar_runtime::RuntimeFrontier::default()),
                    result: effect.result.clone(),
                    wait_reason: None,
                    resume_payload: None,
                    errors: Vec::new(),
                },
                None,
                false,
            )?
        };
        let mut next_seq = result.event_seq;
        if let Some((message_id, payload_json)) = acknowledgement {
            next_seq += 1;
            staged
                .server_run_events
                .entry(handoff.run_id.clone())
                .or_default()
                .push(ServerRunEvent {
                    seq: next_seq,
                    run_id: handoff.run_id.clone(),
                    event_type: "workflow.provider_event.handled.v1".to_owned(),
                    payload_json,
                    created_at_ms: now_ms(),
                });
            let lane = staged
                .lane_messages
                .get_mut(&message_id)
                .expect("validated provider event lane remains present under write lock");
            lane.status = "completed".to_owned();
            lane.claimed_by = None;
            lane.lease_until = None;
        }
        for (event_type, payload_json) in telemetry_events {
            next_seq += 1;
            staged
                .server_run_events
                .entry(handoff.run_id.clone())
                .or_default()
                .push(ServerRunEvent {
                    seq: next_seq,
                    run_id: handoff.run_id.clone(),
                    event_type: event_type.to_owned(),
                    payload_json,
                    created_at_ms: now_ms(),
                });
        }
        let lane = staged
            .lane_messages
            .get_mut(&handoff.message_id)
            .expect("validated worker lane remains present under write lock");
        lane.status = "completed".to_owned();
        lane.claimed_by = None;
        lane.lease_until = None;
        *state = staged;
        Ok(result)
    }

    /// Commit ACK-derived graph projections and the worker ACK as one
    /// process-local transaction. The staged copy is published only after
    /// both operations validate, so failures cannot consume the event or lane.
    pub fn apply_claimed_recorded_worker_effect_with_graph(
        &self,
        handoff: RecordedWorkerHandoff,
        effect: RecordedWorkerSuccessEffect,
        graph_batch: GraphMutationBatch,
    ) -> StoreResult<RecordedTransitionResult> {
        if effect.provider_event_acknowledgements.len() != 1 {
            return Err(runtime_conflict(
                "causal graph commit requires exactly one successful provider-event acknowledgement",
            ));
        }
        self.apply_claimed_recorded_worker_effect_with_graph_effects(
            handoff,
            effect,
            graph_batch,
            None,
        )
    }

    /// Commit a declared worker graph effect (or provider ACK projection) with
    /// its runtime transition and lane acknowledgement under one write lock.
    /// Optional ACL snapshots prevent applying defaults derived from stale ACL
    /// truth when another writer changed a target during preparation.
    pub fn apply_claimed_recorded_worker_effect_with_graph_effects(
        &self,
        handoff: RecordedWorkerHandoff,
        effect: RecordedWorkerSuccessEffect,
        graph_batch: GraphMutationBatch,
        acl_snapshot: Option<super::super::GraphAclSnapshot>,
    ) -> StoreResult<RecordedTransitionResult> {
        let has_graph_effect =
            effect.graph_mutation_batch.is_some() || effect.graph_mutation_batch_v2.is_some();
        if effect.status != RuntimeWorkerEffectStatus::Success
            || (effect.graph_mutation_batch.is_some() && effect.graph_mutation_batch_v2.is_some())
            || (effect.provider_event_acknowledgements.is_empty() && !has_graph_effect)
            || (has_graph_effect && !effect.provider_event_acknowledgements.is_empty())
        {
            return Err(runtime_conflict(
                "atomic graph commit requires a successful declared graph effect or provider-event acknowledgement",
            ));
        }
        validate_graph_mutation_batch(&graph_batch)?;
        validate_declared_graph_effect(&effect, &graph_batch)?;
        if acl_snapshot.as_ref().is_some_and(|snapshot| {
            graph_batch
                .mutations
                .first()
                .is_none_or(|mutation| mutation.scope != snapshot.scope)
        }) {
            return Err(runtime_conflict(
                "ACL snapshot scope differs from the worker graph batch",
            ));
        }
        match (&effect.graph_mutation_batch_v2, &acl_snapshot) {
            (Some(batch), Some(snapshot))
                if batch.default_acl.truth_graph == snapshot.truth_graph
                    && declared_acl_snapshot_targets(batch, snapshot) => {}
            (Some(_), Some(_)) => {
                return Err(runtime_conflict(
                    "ACL snapshot scope, targets, or truth graph differs from worker intent",
                ));
            }
            (Some(_), None) => {
                return Err(runtime_conflict(
                    "ACL-aware worker graph effect requires an ACL snapshot",
                ));
            }
            (None, Some(_)) => {
                return Err(runtime_conflict(
                    "ACL snapshot is only valid for an ACL-aware graph effect",
                ));
            }
            (None, None) => {}
        }
        let mut committed = self.state.write().expect("in-memory store lock poisoned");
        if let Some(snapshot) = acl_snapshot.as_ref() {
            validate_acl_snapshot(&committed, snapshot)?;
        }
        let staged_store = InMemoryStore {
            state: std::sync::Arc::new(std::sync::RwLock::new(committed.clone())),
        };
        let result =
            staged_store.apply_claimed_recorded_worker_effect_inner(handoff, effect, true)?;
        if result.idempotent {
            return Ok(result);
        }
        {
            let mut staged = staged_store
                .state
                .write()
                .expect("in-memory staged store lock poisoned");
            super::super::apply_graph_mutation_batch_to_state(&mut staged, graph_batch)?;
        }
        *committed = staged_store
            .state
            .read()
            .expect("in-memory staged store lock poisoned")
            .clone();
        Ok(result)
    }
}

use super::{
    InMemoryStore, NamedProjection, ServerRun, ServerRunEvent, State, now_ms, now_seconds,
};
use kogwistar_contracts::stable_id;
use kogwistar_runtime::{
    PersistedRecordedTransition, RECORDED_RUNTIME_CONTRACT_VERSION, RecordedRunStatus,
    RecordedRuntimeState, RecordedRuntimeTransition, RecordedTransitionKind,
    RecordedTransitionResult, RecordedWorkerHandoff, RecordedWorkerSuccessEffect,
    RuntimeStepExecutePayload, RuntimeStepExecuteRequest, RuntimeWorkerEffectStatus,
    RuntimeWorkerSuccessEffect, authoritative_runtime_successors_for_result,
    frontier_after_worker_resume, frontier_after_worker_success, frontier_after_worker_suspend,
    reduce_recorded_transition, transition_digest, worker_effect_digest,
};
use kogwistar_store::{
    EntityEvent, GraphMutation, GraphMutationBatch, GraphProjectionRead, GraphRecord, NewIndexJob,
    NewProjectedLaneMessage, ProjectedLaneMessage, RUNTIME_CURRENT_STATE_NAMESPACE,
    ServerRunCreate, StoreError, StoreResult, runtime_checkpoint_namespace,
    runtime_projection_write, runtime_status_namespace, timestamp_i64,
    validate_graph_mutation_batch, validate_graph_mutation_replay,
};
use serde_json::{Map, Value};
use std::sync::{Arc, RwLock};

const RECORDED_RUNTIME_EVENT_TYPE: &str = "workflow.recorded_transition.v1";

/// Projection rows that must remain unchanged when graph effects and a new
/// runtime are admitted together.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphProjectionExpectation {
    pub read: GraphProjectionRead,
    pub records: Vec<GraphRecord>,
}

// PYTHON_REFERENCE_V1: rust=rust/crates/kogwistar-store-memory/src/recorded_runtime/provider_publication.rs#persist_provider_event_publication; python=kogwistar/engine_core/in_memory_meta.py#append_server_run_event,kogwistar/messaging/service.py#project_lane_message; fixture=contracts/golden/agent-durable-provider-event-v1.json; rust_test=rust/crates/kogwistar-store-memory/src/recorded_runtime/tests/publication_effects.rs#provider_event_publication_commits_graph_lane_and_trace_atomically_and_idempotently; python_test=tests/agent/test_provider_event_cross_language_contract.py; note=Rust memory backend atomically publishes graph projection, inbox record, and trace under one process-local lock; Python components remain independently callable.
/// One provider event and every graph/runtime projection derived from it.
/// The in-memory backend commits this bundle under one process-local lock.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderEventPublicationCommit {
    pub run_id: String,
    pub owner_id: String,
    pub conversation_id: String,
    pub namespace: String,
    pub provider_event_json: String,
    pub graph_mutations: Vec<GraphMutation>,
    pub index_jobs: Vec<NewIndexJob>,
    pub lane: NewProjectedLaneMessage,
    pub run_event_type: String,
    pub run_event_payload_json: String,
}

mod provider_publication;
mod runtime_operations;

fn validate_declared_graph_effect(
    effect: &RecordedWorkerSuccessEffect,
    batch: &GraphMutationBatch,
) -> StoreResult<()> {
    let (mutations, jobs): (
        &[kogwistar_contracts::GraphMutationV1],
        &[kogwistar_contracts::GraphIndexJobV1],
    ) = if let Some(declared) = effect.graph_mutation_batch.as_ref() {
        declared.validate().map_err(runtime_error)?;
        (&declared.mutations, &declared.index_jobs)
    } else if let Some(declared) = effect.graph_mutation_batch_v2.as_ref() {
        declared.validate().map_err(runtime_error)?;
        (&declared.mutations, &declared.index_jobs)
    } else {
        return Ok(());
    };

    let is_acl_aware = effect.graph_mutation_batch_v2.is_some();
    if batch.mutations.len() < mutations.len()
        || !mutations
            .iter()
            .zip(&batch.mutations)
            .all(|(declared, actual)| graph_mutation_matches_wire(declared, actual))
        || batch.index_jobs.len() < jobs.len()
        || !jobs
            .iter()
            .zip(&batch.index_jobs)
            .all(|(declared, actual)| {
                actual.job_id == declared.job_id
                    && actual.namespace == declared.namespace
                    && actual.entity_kind == declared.entity_kind
                    && actual.entity_id == declared.entity_id
                    && actual.index_kind == declared.index_kind
                    && actual.op == declared.op
                    && actual.payload_json == declared.payload_json
                    && actual.max_retries == declared.max_retries
            })
        || (!is_acl_aware
            && (batch.mutations.len() != mutations.len() || batch.index_jobs.len() != jobs.len()))
        || (is_acl_aware
            && !valid_host_acl_effects(
                effect
                    .graph_mutation_batch_v2
                    .as_ref()
                    .expect("ACL-aware batch was checked"),
                &batch.mutations[mutations.len()..],
                &batch.index_jobs[jobs.len()..],
            ))
    {
        return Err(runtime_conflict(
            "prepared graph batch differs from worker-declared graph effect",
        ));
    }
    Ok(())
}

fn valid_host_acl_effects(
    declared: &kogwistar_contracts::GraphMutationBatchV2,
    extra_mutations: &[GraphMutation],
    extra_jobs: &[NewIndexJob],
) -> bool {
    let target_ids = declared
        .mutations
        .iter()
        .map(|mutation| mutation.record.id.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    let mut acl_record_ids = std::collections::BTreeSet::new();
    let mut supersedes_edge_ids = std::collections::BTreeSet::new();
    for mutation in extra_mutations {
        let metadata = &mutation.record.metadata;
        let payload_metadata = mutation.payload.get("metadata").and_then(Value::as_object);
        if metadata.get("acl_truth_graph").and_then(Value::as_str)
            != Some(declared.default_acl.truth_graph.as_str())
            || metadata
                .get("acl_target_entity_id")
                .and_then(Value::as_str)
                .is_none_or(|target| !target_ids.contains(target))
            || payload_metadata.and_then(|payload| payload.get("entity_type"))
                != metadata.get("entity_type")
            || payload_metadata.and_then(|payload| payload.get("acl_truth_graph"))
                != metadata.get("acl_truth_graph")
            || payload_metadata.and_then(|payload| payload.get("acl_target_entity_id"))
                != metadata.get("acl_target_entity_id")
        {
            return false;
        }
        match metadata.get("entity_type").and_then(Value::as_str) {
            Some("acl_record")
                if mutation.entity_kind == "node" && mutation.table == "gke_nodes" =>
            {
                acl_record_ids.insert(mutation.record.id.as_str());
            }
            Some("acl_supersedes")
                if mutation.entity_kind == "edge" && mutation.table == "gke_edges" =>
            {
                supersedes_edge_ids.insert(mutation.record.id.as_str());
            }
            _ => return false,
        }
    }
    extra_jobs.iter().all(|job| {
        job.op == "UPSERT"
            && ((acl_record_ids.contains(job.entity_id.as_str())
                && matches!(job.index_kind.as_str(), "node_docs" | "node_refs"))
                || (supersedes_edge_ids.contains(job.entity_id.as_str())
                    && matches!(job.index_kind.as_str(), "edge_refs" | "edge_endpoints")))
    })
}

fn declared_acl_snapshot_targets(
    declared: &kogwistar_contracts::GraphMutationBatchV2,
    snapshot: &super::GraphAclSnapshot,
) -> bool {
    let expected = declared
        .mutations
        .iter()
        .map(|mutation| mutation.record.id.clone())
        .collect::<std::collections::BTreeSet<_>>();
    let actual = snapshot
        .target_entity_ids
        .iter()
        .cloned()
        .collect::<std::collections::BTreeSet<_>>();
    actual.len() == snapshot.target_entity_ids.len() && actual == expected
}

fn graph_mutation_matches_wire(
    declared: &kogwistar_contracts::GraphMutationV1,
    actual: &GraphMutation,
) -> bool {
    let mut payload = declared.payload.clone();
    let mut metadata = declared.record.metadata.clone();
    if let Some(envelope) = &declared.model_envelope {
        let class_name = envelope.model_class.python_name();
        metadata.insert(
            "_class_name".to_owned(),
            Value::String(class_name.to_owned()),
        );
        if let Some(payload_metadata) = payload.get_mut("metadata").and_then(Value::as_object_mut) {
            payload_metadata.insert(
                "_class_name".to_owned(),
                Value::String(class_name.to_owned()),
            );
        }
    }
    actual.scope.namespace == declared.scope.namespace
        && actual.scope.workspace_id == declared.scope.workspace_id
        && actual.scope.graph_space == declared.scope.graph_space
        && actual.table == declared.table
        && actual.entity_kind == declared.entity_kind
        && actual.event_id == declared.event_id
        && actual.op == declared.op
        && actual.payload == payload
        && actual.record.id == declared.record.id
        && actual.record.document == declared.record.document
        && actual.record.metadata == metadata
        && actual.record.embedding == declared.record.embedding
        && actual.embedding_dim == declared.embedding_dim
}

fn validate_acl_snapshot(
    state: &super::State,
    snapshot: &super::GraphAclSnapshot,
) -> StoreResult<()> {
    if snapshot.truth_graph.trim().is_empty()
        || snapshot
            .target_entity_ids
            .iter()
            .any(|id| id.trim().is_empty())
    {
        return Err(runtime_conflict("ACL snapshot identity is invalid"));
    }
    let targets = snapshot
        .target_entity_ids
        .iter()
        .map(String::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    if targets.len() != snapshot.target_entity_ids.len() {
        return Err(runtime_conflict("ACL snapshot targets contain duplicates"));
    }
    let mut expected = snapshot.records.clone();
    if expected.iter().any(|record| {
        record.metadata.get("entity_type").and_then(Value::as_str) != Some("acl_record")
            || record
                .metadata
                .get("acl_truth_graph")
                .and_then(Value::as_str)
                != Some(snapshot.truth_graph.as_str())
            || record
                .metadata
                .get("acl_target_entity_id")
                .and_then(Value::as_str)
                .is_none_or(|target| !targets.contains(target))
    }) {
        return Err(runtime_conflict(
            "ACL snapshot contains an unrelated record",
        ));
    }
    expected.sort_by(|left, right| left.id.cmp(&right.id));
    let mut current = state
        .graph_projections
        .get(&snapshot.scope)
        .into_iter()
        .flat_map(|projection| projection.records.iter())
        .filter(|((table, _), record)| {
            table == "gke_nodes"
                && record.metadata.get("entity_type").and_then(Value::as_str) == Some("acl_record")
                && record
                    .metadata
                    .get("acl_truth_graph")
                    .and_then(Value::as_str)
                    == Some(snapshot.truth_graph.as_str())
                && record
                    .metadata
                    .get("acl_target_entity_id")
                    .and_then(Value::as_str)
                    .is_some_and(|target| targets.contains(target))
        })
        .map(|(_, record)| record.clone())
        .collect::<Vec<_>>();
    current.sort_by(|left, right| left.id.cmp(&right.id));
    if current != expected {
        return Err(runtime_conflict(
            "ACL truth changed while worker graph effect was being prepared",
        ));
    }
    Ok(())
}

fn validate_runtime_admission(
    run: &ServerRunCreate,
    transition: &RecordedRuntimeTransition,
    lane: &NewProjectedLaneMessage,
) -> StoreResult<()> {
    if run.run_id.trim().is_empty()
        || run.workflow_id.trim().is_empty()
        || run.conversation_id.trim().is_empty()
        || run.user_turn_node_id.trim().is_empty()
        || run.status != "queued"
        || transition.kind != RecordedTransitionKind::Start
        || transition.run_id != run.run_id
        || transition.workflow_id != run.workflow_id
        || transition.conversation_id != run.conversation_id
        || transition.user_id != run.user_id
        || transition.user_turn_node_id.as_deref() != Some(&run.user_turn_node_id)
        || transition.expected_event_seq != 1
        || lane.message_id.trim().is_empty()
        || lane.run_id.as_deref() != Some(run.run_id.as_str())
        || lane.conversation_id != run.conversation_id
        || lane.msg_type != "workflow.step.execute"
        || lane.status != "pending"
        || lane.correlation_id.as_deref() != Some(run.run_id.as_str())
        || lane.step_id.as_deref() != transition.node_id.as_deref()
    {
        return Err(runtime_conflict(
            "runtime admission identity, start transition, or initial lane is invalid",
        ));
    }
    super::namespace(&lane.namespace)?;
    let lane_payload: Value =
        serde_json::from_str(lane.payload_json.as_deref().unwrap_or("{}")).map_err(json_error)?;
    if lane_payload["workflow_id"].as_str() != Some(run.workflow_id.as_str())
        || lane_payload["conversation_id"].as_str() != Some(run.conversation_id.as_str())
        || lane_payload["expected_event_seq"].as_i64() != Some(2)
    {
        return Err(runtime_conflict(
            "runtime admission lane payload does not match the started run sequence",
        ));
    }
    if lane.namespace.trim().is_empty()
        || lane.inbox_id.trim().is_empty()
        || lane.step_id.as_deref().is_none_or(str::is_empty)
    {
        return Err(runtime_conflict(
            "runtime admission initial lane is missing its namespace, inbox, or step",
        ));
    }
    Ok(())
}

fn validate_runtime_admission_payload(run: &ServerRunCreate, payload: &Value) -> StoreResult<()> {
    if payload["run_id"].as_str() != Some(run.run_id.as_str())
        || payload["run_kind"].as_str() != Some("workflow_runtime")
        || payload["conversation_id"].as_str() != Some(run.conversation_id.as_str())
        || payload["workflow_id"].as_str() != Some(run.workflow_id.as_str())
        || payload["status"].as_str() != Some("queued")
        || payload["turn_node_id"].as_str() != Some(run.user_turn_node_id.as_str())
    {
        return Err(runtime_conflict(
            "runtime admission event does not match the admitted run identity",
        ));
    }
    Ok(())
}

fn insert_initial_lane(state: &mut State, row: NewProjectedLaneMessage) {
    let inbox_tail = state
        .lane_messages
        .values()
        .filter(|stored| stored.namespace == row.namespace && stored.inbox_id == row.inbox_id)
        .max_by_key(|stored| (stored.seq, stored.created_at))
        .cloned();
    let conversation_tail = state
        .lane_messages
        .values()
        .filter(|stored| {
            stored.namespace == row.namespace && stored.conversation_id == row.conversation_id
        })
        .max_by_key(|stored| (stored.conversation_seq, stored.created_at))
        .cloned();
    let seq = inbox_tail.as_ref().map_or(1, |stored| stored.seq + 1);
    let conversation_seq = conversation_tail
        .as_ref()
        .map_or(1, |stored| stored.conversation_seq + 1);
    let message_id = row.message_id.clone();
    state.lane_messages.insert(
        message_id.clone(),
        ProjectedLaneMessage {
            message_id: message_id.clone(),
            namespace: row.namespace,
            purpose: if row.purpose.is_empty() {
                "user_visible".to_owned()
            } else {
                row.purpose
            },
            inbox_id: row.inbox_id,
            conversation_id: row.conversation_id,
            recipient_id: row.recipient_id,
            sender_id: row.sender_id,
            msg_type: row.msg_type,
            status: row.status,
            seq,
            conversation_seq,
            claimed_by: None,
            lease_until: None,
            retry_count: 0,
            created_at: row.created_at,
            available_at: row.available_at,
            run_id: row.run_id,
            step_id: row.step_id,
            correlation_id: row.correlation_id,
            payload_json: row.payload_json,
            error_json: row.error_json,
            prev_message_id: inbox_tail.map(|stored| stored.message_id),
            next_message_id: None,
            inbox_tail_message_id: Some(message_id.clone()),
            conversation_tail_message_id: Some(message_id),
        },
    );
}

fn enqueue_pending_runtime_lanes(
    state: &mut State,
    runtime: &RecordedRuntimeState,
    expected_event_seq: i64,
) -> StoreResult<()> {
    for (node_id, join_mask, token_id, parent_token_id) in &runtime.frontier.pending {
        let already_active = state.lane_messages.values().any(|lane| {
            lane.run_id.as_deref() == Some(runtime.run_id.as_str())
                && matches!(lane.status.as_str(), "pending" | "claimed")
                && lane
                    .payload_json
                    .as_deref()
                    .and_then(|payload| serde_json::from_str::<Value>(payload).ok())
                    .is_some_and(|payload| {
                        payload["token_id"].as_str() == Some(token_id.as_str())
                            && payload["node_id"].as_str() == Some(node_id.as_str())
                    })
        });
        if already_active {
            continue;
        }
        let step_seq = runtime.last_step_seq.saturating_add(1);
        let message_id = format!(
            "lane|{}",
            stable_id(
                "runtime.worker.request",
                &[
                    runtime.run_id.clone(),
                    token_id.clone(),
                    node_id.clone(),
                    step_seq.to_string(),
                ],
            )
        );
        if state.lane_messages.contains_key(&message_id) {
            return Err(runtime_conflict(
                "runtime successor lane ID already exists outside the active frontier",
            ));
        }
        let op = runtime
            .state
            .get("_rt_node_ops")
            .and_then(Value::as_object)
            .and_then(|operations| operations.get(node_id))
            .cloned()
            .unwrap_or_else(|| Value::String("noop".to_owned()));
        let payload = RuntimeStepExecutePayload::from_recorded_state(
            runtime,
            RuntimeStepExecuteRequest {
                node_id: node_id.clone(),
                op,
                join_mask: *join_mask,
                token_id: token_id.clone(),
                parent_token_id: parent_token_id.clone(),
                step_seq,
                expected_event_seq,
                resume_effect: None,
            },
        );
        let payload_json = serde_json::to_string(&payload).map_err(json_error)?;
        let now = now_seconds();
        insert_initial_lane(
            state,
            NewProjectedLaneMessage {
                message_id,
                namespace: "workflow".to_owned(),
                purpose: "system".to_owned(),
                inbox_id: "workflow-runtime".to_owned(),
                conversation_id: runtime.conversation_id.clone(),
                recipient_id: "rust-native-worker".to_owned(),
                sender_id: "rust-scheduler".to_owned(),
                msg_type: "workflow.step.execute".to_owned(),
                status: "pending".to_owned(),
                created_at: now,
                available_at: now,
                run_id: Some(runtime.run_id.clone()),
                step_id: Some(node_id.clone()),
                correlation_id: Some(runtime.run_id.clone()),
                payload_json: Some(payload_json),
                error_json: None,
            },
        );
    }
    Ok(())
}

fn apply_transition(
    state: &mut State,
    transition: RecordedRuntimeTransition,
    worker: Option<(RecordedWorkerHandoff, String)>,
    abort_after_writes: bool,
) -> StoreResult<RecordedTransitionResult> {
    let request_digest = transition_digest(&transition).map_err(runtime_error)?;

    if let Some((persisted, event_seq)) =
        recorded_transition_by_id(state, &transition.transition_id)?
    {
        if persisted.request_digest != request_digest
            || match &worker {
                Some((handoff, digest)) => {
                    persisted.worker_handoff.as_ref() != Some(handoff)
                        || persisted.worker_effect_digest.as_deref() != Some(digest.as_str())
                }
                None => persisted.worker_handoff.is_some(),
            }
        {
            return Err(runtime_conflict(format!(
                "transition_id {:?} reused with different payload",
                transition.transition_id
            )));
        }
        return Ok(persisted.result(event_seq, true));
    }

    let prior_run = state.server_runs.get(&transition.run_id).cloned();
    if let Some(run) = &prior_run
        && (run.workflow_id != transition.workflow_id
            || run.conversation_id != transition.conversation_id)
    {
        return Err(runtime_conflict(format!(
            "run identity differs for {:?}",
            transition.run_id
        )));
    }

    let current = recorded_state(state, &transition)?;
    let current_event_seq = state
        .server_run_events
        .get(&transition.run_id)
        .and_then(|events| events.last())
        .map_or(0, |event| event.seq);
    if current_event_seq != transition.expected_event_seq {
        return Err(runtime_conflict(format!(
            "expected_event_seq {}, current {}",
            transition.expected_event_seq, current_event_seq
        )));
    }

    let reduced =
        reduce_recorded_transition(current.as_ref(), &transition).map_err(runtime_error)?;
    let new_user_turn_node_id = if current.is_none() && prior_run.is_none() {
        Some(
            transition
                .user_turn_node_id
                .clone()
                .ok_or_else(|| runtime_conflict("start transition requires user_turn_node_id"))?,
        )
    } else {
        None
    };
    let event_seq = current_event_seq + 1;
    let persisted = PersistedRecordedTransition {
        contract_version: RECORDED_RUNTIME_CONTRACT_VERSION,
        transition_id: transition.transition_id.clone(),
        request_digest,
        worker_handoff: worker.as_ref().map(|(handoff, _)| handoff.clone()),
        worker_effect_digest: worker.map(|(_, digest)| digest),
        reduced: reduced.clone(),
    };
    let payload_json = serde_json::to_string(&persisted).map_err(json_error)?;
    let result_json = reduced
        .result
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(json_error)?;
    let error_json = if reduced.errors.is_empty() {
        prior_run.as_ref().and_then(|run| run.error_json.clone())
    } else {
        Some(serde_json::to_string(&reduced.errors).map_err(json_error)?)
    };
    let state_payload = serde_json::to_value(&reduced.state)
        .map_err(json_error)?
        .as_object()
        .cloned()
        .ok_or_else(|| runtime_conflict("runtime state projection is not an object"))?;
    let server_status = reduced.server_status.clone();
    let status_materialization = match reduced.state.status {
        RecordedRunStatus::Completed => "completed",
        RecordedRunStatus::Failed => "failed",
        RecordedRunStatus::Cancelled => "cancelled",
        RecordedRunStatus::Suspended => "suspended",
        RecordedRunStatus::Running => "running",
    };
    let assistant_turn_node_id = (reduced.state.status == RecordedRunStatus::Completed)
        .then(|| {
            reduced
                .state
                .state
                .get("agentic_answering_result")
                .and_then(|result| result.get("assistant_turn_node_id"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .flatten()
        .or_else(|| {
            prior_run
                .as_ref()
                .and_then(|run| run.assistant_turn_node_id.clone())
        });
    let now = now_ms();

    if abort_after_writes {
        return Err(runtime_conflict(
            "in-memory runtime transition aborted before atomic commit",
        ));
    }

    if let Some(user_turn_node_id) = new_user_turn_node_id {
        state.server_runs.insert(
            transition.run_id.clone(),
            ServerRun {
                run_id: transition.run_id.clone(),
                conversation_id: transition.conversation_id.clone(),
                workflow_id: transition.workflow_id.clone(),
                user_id: transition.user_id.clone(),
                user_turn_node_id: Some(user_turn_node_id),
                assistant_turn_node_id: None,
                status: server_status.clone(),
                cancel_requested: false,
                result_json: None,
                error_json: None,
                created_at_ms: now,
                updated_at_ms: now,
                started_at_ms: None,
                finished_at_ms: None,
            },
        );
    }

    state
        .server_run_events
        .entry(transition.run_id.clone())
        .or_default()
        .push(ServerRunEvent {
            seq: event_seq,
            run_id: transition.run_id.clone(),
            event_type: RECORDED_RUNTIME_EVENT_TYPE.to_owned(),
            payload_json,
            created_at_ms: now,
        });

    put_projection(
        state,
        RUNTIME_CURRENT_STATE_NAMESPACE,
        &transition.run_id,
        runtime_projection_write(state_payload, event_seq, "ready"),
        now,
    );
    put_projection(
        state,
        &runtime_checkpoint_namespace(&transition.conversation_id),
        &transition.run_id,
        runtime_projection_write(reduced.checkpoint.clone(), event_seq, server_status.clone()),
        now,
    );
    put_projection(
        state,
        &runtime_status_namespace(&transition.conversation_id),
        &transition.run_id,
        runtime_projection_write(
            reduced.run_status.clone(),
            event_seq,
            status_materialization,
        ),
        now,
    );

    let run = state
        .server_runs
        .entry(transition.run_id.clone())
        .or_insert_with(|| {
            prior_run
                .clone()
                .expect("existing run checked before reduction")
        });
    run.status = server_status;
    run.assistant_turn_node_id = assistant_turn_node_id;
    run.result_json =
        result_json.or_else(|| prior_run.as_ref().and_then(|row| row.result_json.clone()));
    run.error_json = error_json;
    run.started_at_ms = prior_run
        .as_ref()
        .and_then(|row| row.started_at_ms)
        .or_else(|| (transition.kind == RecordedTransitionKind::Start).then_some(now));
    run.finished_at_ms = if reduced.state.status.is_terminal() {
        Some(now)
    } else {
        prior_run.as_ref().and_then(|row| row.finished_at_ms)
    };
    run.cancel_requested = reduced.state.status == RecordedRunStatus::Cancelled;
    run.updated_at_ms = now;

    Ok(persisted.result(event_seq, false))
}

fn recorded_transition_by_id(
    state: &State,
    transition_id: &str,
) -> StoreResult<Option<(PersistedRecordedTransition, i64)>> {
    for events in state.server_run_events.values() {
        for event in events {
            if event.event_type != RECORDED_RUNTIME_EVENT_TYPE {
                continue;
            }
            let Ok(persisted) =
                serde_json::from_str::<PersistedRecordedTransition>(&event.payload_json)
            else {
                continue;
            };
            if persisted.transition_id == transition_id {
                return Ok(Some((persisted, event.seq)));
            }
        }
    }
    Ok(None)
}

fn recorded_state(
    state: &State,
    transition: &RecordedRuntimeTransition,
) -> StoreResult<Option<RecordedRuntimeState>> {
    recorded_state_for(
        state,
        &transition.run_id,
        &transition.workflow_id,
        &transition.conversation_id,
    )
}

fn recorded_state_for(
    state: &State,
    run_id: &str,
    workflow_id: &str,
    conversation_id: &str,
) -> StoreResult<Option<RecordedRuntimeState>> {
    let mut latest = None;
    if let Some(events) = state.server_run_events.get(run_id) {
        for event in events {
            if event.event_type != RECORDED_RUNTIME_EVENT_TYPE {
                continue;
            }
            let Ok(persisted) =
                serde_json::from_str::<PersistedRecordedTransition>(&event.payload_json)
            else {
                continue;
            };
            if persisted.contract_version != RECORDED_RUNTIME_CONTRACT_VERSION {
                continue;
            }
            let runtime = persisted.reduced.state;
            if runtime.run_id == run_id
                && runtime.workflow_id == workflow_id
                && runtime.conversation_id == conversation_id
            {
                latest = Some(runtime);
            }
        }
    }
    Ok(latest)
}

fn validate_handoff(handoff: &RecordedWorkerHandoff) -> StoreResult<()> {
    for (field, value) in [
        ("message_id", handoff.message_id.as_str()),
        ("claimed_by", handoff.claimed_by.as_str()),
        ("run_id", handoff.run_id.as_str()),
        ("step_id", handoff.step_id.as_str()),
        ("correlation_id", handoff.correlation_id.as_str()),
    ] {
        if value.is_empty() {
            return Err(runtime_conflict(format!(
                "worker handoff {field} must not be empty"
            )));
        }
    }
    Ok(())
}

fn put_projection(
    state: &mut State,
    namespace: &str,
    key: &str,
    projection: kogwistar_store::NamedProjectionWrite,
    updated_at_ms: i64,
) {
    InMemoryStore::scope_mut(state, namespace)
        .projections
        .insert(
            key.to_owned(),
            NamedProjection {
                namespace: namespace.to_owned(),
                key: key.to_owned(),
                payload: projection.payload,
                last_authoritative_seq: projection.last_authoritative_seq,
                last_materialized_seq: projection.last_materialized_seq,
                projection_schema_version: projection.projection_schema_version,
                materialization_status: projection.materialization_status,
                updated_at_ms,
            },
        );
}

fn runtime_error(error: impl std::fmt::Display) -> StoreError {
    runtime_conflict(error.to_string())
}

fn json_error(error: serde_json::Error) -> StoreError {
    runtime_conflict(format!(
        "cannot encode recorded runtime transition: {error}"
    ))
}

fn runtime_conflict(message: impl Into<String>) -> StoreError {
    StoreError::Backend {
        backend: "in-memory runtime".to_owned(),
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kogwistar_store::{
        GraphMutationStore, GraphProjectionRead, GraphRecord, GraphScope, IndexJobReadStore,
        LaneMessageClaimFilter, LaneMessageReadStore, LaneMessageWriteStore, MetadataFilter,
        NewProjectedLaneMessage, ProjectionReadStore, ServerRunReadStore,
    };
    use serde_json::json;
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);
        let mut future = pin!(future);
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(value) => return value,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    fn start(transition_id: &str) -> RecordedRuntimeTransition {
        serde_json::from_value(json!({
            "contract_version": 1,
            "transition_id": transition_id,
            "expected_event_seq": 0,
            "kind": "start",
            "run_id": "memory-run",
            "workflow_id": "memory-workflow",
            "conversation_id": "memory-conversation",
            "user_id": "user-1",
            "user_turn_node_id": "turn-1",
            "step_seq": 0,
            "initial_state": {"seed": 1},
            "frontier": {"pending": [], "suspended": [], "join_node_ids": [], "join_outstanding": [], "join_waiters": {}}
        }))
        .unwrap()
    }

    fn pending_start() -> RecordedRuntimeTransition {
        let mut transition = start("start-worker-run");
        transition.frontier = Some(
            serde_json::from_value(json!({
                "pending": [["noop", 0, "token-1", null]],
                "suspended": [],
                "join_node_ids": [],
                "join_outstanding": [],
                "join_waiters": {}
            }))
            .unwrap(),
        );
        transition
    }

    fn noop_effect() -> RecordedWorkerSuccessEffect {
        serde_json::from_value(json!({
            "contract_version": 1,
            "effect_id": "native-noop-effect",
            "status": "success",
            "state_update": [],
            "successors": [],
            "route_next": [],
            "result": {"workflow_status": "succeeded", "final_state": {"seed": 1}},
            "trace_events": [{"event": "runtime.native.step.completed", "operation": "noop"}]
        }))
        .unwrap()
    }

    fn worker_lane() -> NewProjectedLaneMessage {
        NewProjectedLaneMessage {
            message_id: "lane-noop-1".to_owned(),
            namespace: "workflow".to_owned(),
            purpose: "system".to_owned(),
            inbox_id: "workflow-runtime".to_owned(),
            conversation_id: "memory-conversation".to_owned(),
            recipient_id: "rust-native-worker".to_owned(),
            sender_id: "rust-scheduler".to_owned(),
            msg_type: "workflow.step.execute".to_owned(),
            status: "pending".to_owned(),
            created_at: now_seconds(),
            available_at: now_seconds(),
            run_id: Some("memory-run".to_owned()),
            step_id: Some("noop".to_owned()),
            correlation_id: Some("memory-run".to_owned()),
            payload_json: Some(
                json!({
                    "workflow_id": "memory-workflow",
                    "conversation_id": "memory-conversation",
                "token_id": "token-1",
                "expected_event_seq": 2
                })
                .to_string(),
            ),
            error_json: None,
        }
    }

    fn runtime_admission_payload() -> Value {
        json!({
            "run_id": "memory-run",
            "run_kind": "workflow_runtime",
            "conversation_id": "memory-conversation",
            "workflow_id": "memory-workflow",
            "status": "queued",
            "turn_node_id": "turn-1"
        })
    }

    fn handoff(claimed_by: &str) -> RecordedWorkerHandoff {
        RecordedWorkerHandoff {
            message_id: "lane-noop-1".to_owned(),
            claimed_by: claimed_by.to_owned(),
            run_id: "memory-run".to_owned(),
            step_id: "noop".to_owned(),
            correlation_id: "memory-run".to_owned(),
        }
    }

    fn provider_publication(event_id: &str) -> ProviderEventPublicationCommit {
        let namespace = "docs".to_owned();
        let conversation_id = "memory-conversation".to_owned();
        let scope = GraphScope {
            namespace: namespace.clone(),
            workspace_id: Some("workspace-1".to_owned()),
            graph_space: Some("conversation".to_owned()),
        };
        let mut metadata = serde_json::Map::new();
        metadata.insert("namespace".to_owned(), json!(namespace));
        metadata.insert("workspace_id".to_owned(), json!("workspace-1"));
        metadata.insert("graph_space".to_owned(), json!("conversation"));
        let trace_payload = json!({"event_id": event_id, "trace_id": "trace-1"}).to_string();
        let provider_event_json = json!({
            "event_id": event_id,
            "trace": {
                "run_id": "memory-run",
                "turn_id": "turn-1",
                "workflow_node_id": "provider-request",
                "step_id": "provider-request",
                "provider_id": "test-provider"
            },
            "event": {"kind": "response_started"}
        })
        .to_string();
        ProviderEventPublicationCommit {
            run_id: "memory-run".to_owned(),
            owner_id: "user-1".to_owned(),
            conversation_id: conversation_id.clone(),
            namespace: namespace.clone(),
            provider_event_json: provider_event_json.clone(),
            graph_mutations: vec![GraphMutation {
                scope,
                table: "gke_nodes".to_owned(),
                entity_kind: "node".to_owned(),
                event_id: format!("graph-{event_id}"),
                op: "ADD".to_owned(),
                payload: json!({"id": format!("event-node-{event_id}")}),
                record: GraphRecord {
                    id: format!("event-node-{event_id}"),
                    document: None,
                    metadata,
                    embedding: None,
                },
                embedding_dim: 0,
            }],
            index_jobs: Vec::new(),
            lane: NewProjectedLaneMessage {
                message_id: format!("msg:{event_id}"),
                namespace,
                purpose: "agent_event".to_owned(),
                inbox_id: "agent-provider-events".to_owned(),
                conversation_id,
                recipient_id: "agent-event-consumer".to_owned(),
                sender_id: "agent-runtime".to_owned(),
                msg_type: "agent.provider_event".to_owned(),
                status: "pending".to_owned(),
                created_at: now_seconds(),
                available_at: now_seconds(),
                run_id: Some("memory-run".to_owned()),
                step_id: Some("provider-request".to_owned()),
                correlation_id: Some(event_id.to_owned()),
                payload_json: Some(provider_event_json),
                error_json: None,
            },
            run_event_type: "workflow.provider_event.v1".to_owned(),
            run_event_payload_json: trace_payload,
        }
    }

    fn admitted_store() -> InMemoryStore {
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
        store
            .admit_server_run_with_start(
                run,
                runtime_admission_payload(),
                transition,
                worker_lane(),
            )
            .unwrap();
        store
    }

    include!("recorded_runtime/tests/admission.rs");
    include!("recorded_runtime/tests/publication_effects.rs");
}

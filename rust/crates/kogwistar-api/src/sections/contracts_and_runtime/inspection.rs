fn failed_native_result(
    handoff: RecordedWorkerHandoff,
    request: &kogwistar_runtime::RuntimeNativeStepRequest,
    code: &str,
    message: &str,
) -> RuntimeWorkerResultRequest {
    let mut trace = json!({
        "schema_version": kogwistar_runtime::RUST_NATIVE_OPERATION_SCHEMA_VERSION,
        "event": "runtime.native.step.failed",
        "executor_target": kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET,
        "operation": request.operation,
        "op_version": request.op_version,
        "run_id": request.run_id,
        "workflow_id": request.workflow_id,
        "conversation_id": request.conversation_id,
        "turn_node_id": request.turn_node_id,
        "node_id": request.node_id,
        "token_id": request.token_id,
        "parent_token_id": request.parent_token_id,
        "step_seq": request.step_seq,
        "error_code": code,
    });
    if let Some(fields) = trace.as_object_mut() {
        fields.extend(kogwistar_runtime::native_trace_context_fields(request));
    }
    attach_rust_native_seam_attestation(&mut trace);
    RuntimeWorkerResultRequest {
        handoff,
        transition: None,
        effect: Some(RecordedWorkerSuccessEffect {
            contract_version: RECORDED_RUNTIME_CONTRACT_VERSION,
            effect_id: format!(
                "native-step|{}|{}|{}|{}",
                request.run_id, request.node_id, request.token_id, request.step_seq
            ),
            status: kogwistar_runtime::RuntimeWorkerEffectStatus::Failed,
            state_update: Vec::new(),
            update: None,
            state_schema: Map::new(),
            successors: Vec::new(),
            route_next: Vec::new(),
            result: Some(json!({"code": code})),
            errors: vec![message.to_owned()],
            wait_reason: None,
            resume_payload: None,
            usage: None,
            trace_events: vec![trace],
            graph_mutation_batch: None,
            graph_mutation_batch_v2: None,
            provider_event_publications: Vec::new(),
            provider_event_acknowledgements: Vec::new(),
        }),
    }
}

#[derive(Default)]
pub struct UnavailableApplicationService;

impl ApplicationService for UnavailableApplicationService {
    fn supports_mcp_tool(&self, _surface: &str, _name: &str) -> bool {
        false
    }

    fn execute(
        &self,
        request: ApiEffectRequest,
    ) -> Pin<Box<dyn Future<Output = ApiEffectResponse> + Send + '_>> {
        Box::pin(async move { unavailable_effect(request) })
    }
}

fn unavailable_effect(request: ApiEffectRequest) -> ApiEffectResponse {
    ApiEffectResponse {
        status: StatusCode::NOT_IMPLEMENTED.as_u16(),
        content_type: "application/json".to_owned(),
        body: serde_json::to_vec(&json!({
            "code": "KOGWISTAR_API_CAPABILITY_NOT_CUT_OVER",
            "message": "Rust application capability is not cut over",
            "method": request.method,
            "path": request.path_and_query,
            "contract_version": request.contract_version,
        }))
        .unwrap(),
    }
}

fn decoded_json(raw: Option<String>) -> Value {
    raw.as_deref()
        .filter(|value| !value.is_empty())
        .and_then(|value| serde_json::from_str(value).ok())
        .unwrap_or(Value::Null)
}

fn server_run_value(run: ServerRun) -> Value {
    let terminal = matches!(run.status.as_str(), "succeeded" | "failed" | "cancelled");
    json!({
        "run_id": run.run_id,
        "conversation_id": run.conversation_id,
        "workflow_id": run.workflow_id,
        "user_id": run.user_id,
        "user_turn_node_id": run.user_turn_node_id,
        "assistant_turn_node_id": run.assistant_turn_node_id,
        "status": run.status,
        "cancel_requested": run.cancel_requested,
        "result": decoded_json(run.result_json),
        "error": decoded_json(run.error_json),
        "created_at_ms": run.created_at_ms,
        "updated_at_ms": run.updated_at_ms,
        "started_at_ms": run.started_at_ms,
        "finished_at_ms": run.finished_at_ms,
        "terminal": terminal,
    })
}

fn resumed_run_result(
    run: ServerRun,
    state: Option<kogwistar_runtime::RecordedRuntimeState>,
) -> Value {
    let mut final_state = state
        .map(|state| Value::Object(state.state))
        .unwrap_or_else(|| json!({}));
    if let Some(fields) = final_state.as_object_mut() {
        fields.remove("_deps");
    }
    let budget = final_state
        .get("budget")
        .cloned()
        .unwrap_or_else(|| json!({}));
    json!({
        "workflow_status": run.status,
        "final_state": final_state,
        "budget": budget,
    })
}

fn server_run_event_value(event: ServerRunEvent) -> Value {
    json!({
        "seq": event.seq,
        "run_id": event.run_id,
        "event_type": event.event_type,
        "payload": serde_json::from_str::<Value>(&event.payload_json).unwrap_or_else(|_| json!({})),
        "created_at_ms": event.created_at_ms,
    })
}

#[derive(Clone, Debug)]
struct RecordedInspectionSnapshot {
    event_seq: i64,
    created_at_ms: i64,
    #[allow(dead_code)] // Required event field is validated and asserted by contract tests.
    transition_id: String,
    transition_kind: String,
    step_seq: i64,
    workflow_id: String,
    workflow_node_id: String,
    state: Value,
    state_update: Value,
    update: Value,
    next_step_names: Vec<String>,
    result: Value,
    errors: Vec<Value>,
    server_status: String,
    trace_context: Option<Value>,
    operation: Option<String>,
    duration_ms: Option<u64>,
}

fn recorded_inspection_snapshots(events: Vec<ServerRunEvent>) -> Vec<RecordedInspectionSnapshot> {
    events
        .into_iter()
        .filter(|event| event.event_type == "workflow.recorded_transition.v1")
        .filter_map(|event| {
            let payload: Value = serde_json::from_str(&event.payload_json).ok()?;
            let reduced = payload.get("reduced")?;
            let state = reduced.get("state")?;
            Some(RecordedInspectionSnapshot {
                event_seq: event.seq,
                created_at_ms: event.created_at_ms,
                transition_id: payload["transition_id"].as_str()?.to_owned(),
                transition_kind: reduced
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("recorded_step_success")
                    .to_owned(),
                step_seq: state["last_step_seq"].as_i64()?,
                workflow_id: state["workflow_id"].as_str()?.to_owned(),
                workflow_node_id: state["last_node_id"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                state: state.get("state").cloned().unwrap_or_else(|| json!({})),
                state_update: reduced
                    .get("state_update")
                    .cloned()
                    .unwrap_or_else(|| json!([])),
                update: reduced.get("update").cloned().unwrap_or(Value::Null),
                next_step_names: state["frontier"]["pending"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|pending| pending.as_array()?.first()?.as_str())
                    .map(str::to_owned)
                    .collect(),
                result: reduced.get("result").cloned().unwrap_or(Value::Null),
                errors: reduced["errors"].as_array().cloned().unwrap_or_default(),
                server_status: reduced["server_status"]
                    .as_str()
                    .unwrap_or_default()
                    .to_owned(),
                trace_context: None,
                operation: None,
                duration_ms: None,
            })
        })
        .collect()
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/contracts_and_runtime.rs#runtime_inspection_effect; python=kogwistar/server/chat_service_run_inspection.py#_RunInspectionService.list_steps; fixture=contracts/golden/workflow-step-inspection-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/workflow_run_access.rs#in_memory_run_steps_route_matches_shared_python_projection; python_test=tests/server/test_chat_server_api_run_inspection.py#test_run_steps_matches_shared_rust_projection_fixture
fn recorded_step_snapshots(events: Vec<ServerRunEvent>) -> Vec<RecordedInspectionSnapshot> {
    let trace_events = events
        .iter()
        .filter(|event| event.event_type == "workflow.trace.v1")
        .filter_map(|event| {
            let payload: Value = serde_json::from_str(&event.payload_json).ok()?;
            let trace = payload.get("trace")?;
            let trace_event = trace.get("event")?.as_str()?;
            if !matches!(
                trace_event,
                "runtime.native.step.completed" | "step_attempt_completed"
            ) {
                return None;
            }
            let step_seq = trace.get("step_seq")?.as_i64()?;
            let node_id = trace.get("node_id")?.as_str()?.to_owned();
            let trace_context = json!({
                "trace_id": trace.get("trace_id"),
                "span_id": trace.get("span_id"),
                "parent_span_id": trace.get("parent_span_id"),
                "attempt": trace.get("attempt"),
            });
            Some((
                event.seq,
                step_seq,
                node_id,
                trace_context,
                trace
                    .get("operation")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                trace.get("duration_ms").and_then(Value::as_u64),
            ))
        })
        .collect::<Vec<_>>();
    let mut steps = Vec::<RecordedInspectionSnapshot>::new();
    for snapshot in recorded_inspection_snapshots(events) {
        if snapshot.step_seq < 0 || snapshot.transition_kind == "complete" {
            continue;
        }
        let mut snapshot = snapshot;
        snapshot.operation = snapshot
            .state
            .get("_rt_node_ops")
            .and_then(Value::as_object)
            .and_then(|node_ops| node_ops.get(&snapshot.workflow_node_id))
            .and_then(Value::as_str)
            .map(str::to_owned);
        snapshot.trace_context = trace_events
            .iter()
            .filter(|(_, step_seq, node_id, _, _, _)| {
                *step_seq == snapshot.step_seq && node_id == &snapshot.workflow_node_id
            })
            .max_by_key(|(event_seq, _, _, _, _, _)| event_seq)
            .map(|(_, _, _, trace_context, operation, duration_ms)| {
                if operation.is_some() {
                    snapshot.operation.clone_from(operation);
                }
                if duration_ms.is_some() {
                    snapshot.duration_ms = *duration_ms;
                }
                trace_context.clone()
            });
        if steps.last().is_some_and(|previous| {
            previous.step_seq == snapshot.step_seq
                && previous.workflow_node_id == snapshot.workflow_node_id
        }) {
            steps.pop();
            steps.push(snapshot);
            continue;
        }
        steps.push(snapshot);
    }
    steps
}

fn python_step_result(snapshot: &RecordedInspectionSnapshot) -> Value {
    let status = if !snapshot.errors.is_empty() {
        "failure"
    } else if snapshot.server_status == "suspended" {
        "suspended"
    } else {
        "success"
    };
    let mut result = json!({
        "conversation_node_id": null,
        "state_update": snapshot.state_update,
        "update": snapshot.update,
        "next_step_names": snapshot.next_step_names,
        "workflow_invocations": [],
        "status": status,
    });
    if !snapshot.errors.is_empty() {
        result["errors"] = json!(snapshot.errors);
    }
    if let Some(fields) = snapshot.result.as_object() {
        let projected = result.as_object_mut().expect("result is an object");
        for (key, value) in fields {
            projected
                .entry(key.clone())
                .or_insert_with(|| value.clone());
        }
    } else if !snapshot.result.is_null() {
        result["result"] = snapshot.result.clone();
    }
    result
}

fn runtime_inspection_effect(
    request: &ApiEffectRequest,
    run_id: &str,
    tail: &[&str],
    events: Vec<ServerRunEvent>,
) -> ApiEffectResponse {
    let steps = recorded_step_snapshots(events);
    match tail {
        ["steps"] => {
            let steps = if query_parameter_present(&request.path_and_query, "limit") {
                let limit =
                    query_integer(&request.path_and_query, "limit", 200).clamp(1, 1000) as usize;
                steps.into_iter().take(limit).collect::<Vec<_>>()
            } else {
                steps
            };
            let steps = steps
                .into_iter()
                .map(|step| {
                    let result = python_step_result(&step);
                    let mut value = json!({
                        "node_id": format!("wf_step|{}|{}", run_id, step.step_seq),
                        "step_seq": step.step_seq,
                        "workflow_id": step.workflow_id,
                        "workflow_node_id": step.workflow_node_id,
                        "op": step.operation.unwrap_or_else(|| step.workflow_node_id.clone()),
                        "status": if step.errors.is_empty() { "ok" } else { "error" },
                        "duration_ms": step.duration_ms.unwrap_or(0),
                        "result": result,
                    });
                    if let Some(trace_context) = step.trace_context {
                        value["trace_context"] = trace_context;
                    }
                    value
                })
                .collect::<Vec<_>>();
            json_effect(
                StatusCode::OK,
                json!({
                    "run_id": run_id,
                    "steps": steps,
                }),
            )
        }
        ["checkpoints"] => json_effect(
            StatusCode::OK,
            json!({
                "run_id": run_id,
                "checkpoints": steps.into_iter().map(|step| json!({
                    "node_id": format!("wf_ckpt|{}|{}", run_id, step.step_seq),
                    "step_seq": step.step_seq,
                    "workflow_id": step.workflow_id,
                    "state": step.state,
                    "event_seq": step.event_seq,
                    "created_at_ms": step.created_at_ms,
                    "status": step.server_status,
                })).collect::<Vec<_>>(),
            }),
        ),
        ["checkpoints", raw_step_seq] => {
            let Ok(step_seq) = raw_step_seq.parse::<i64>() else {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    "step_seq must be an integer",
                );
            };
            match steps.into_iter().find(|step| step.step_seq == step_seq) {
                Some(step) => json_effect(
                    StatusCode::OK,
                    json!({"run_id": run_id, "step_seq": step_seq, "state": step.state}),
                ),
                None => effect_error(
                    StatusCode::NOT_FOUND,
                    "KOGWISTAR_CHECKPOINT_NOT_FOUND",
                    format!("No checkpoint for {run_id} at step {step_seq}"),
                ),
            }
        }
        ["replay"] => {
            let target_step_seq =
                query_integer(&request.path_and_query, "target_step_seq", i64::MIN);
            if target_step_seq == i64::MIN {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    "target_step_seq is required and must be an integer",
                );
            }
            match steps
                .into_iter()
                .find(|step| step.step_seq == target_step_seq)
            {
                Some(step) => json_effect(
                    StatusCode::OK,
                    json!({
                        "run_id": run_id,
                        "target_step_seq": target_step_seq,
                        "state": step.state,
                    }),
                ),
                None => effect_error(
                    StatusCode::NOT_FOUND,
                    "KOGWISTAR_CHECKPOINT_NOT_FOUND",
                    format!("No checkpoint for {run_id} at step {target_step_seq}"),
                ),
            }
        }
        _ => unreachable!("runtime inspection called with unsupported route"),
    }
}

fn is_runtime_inspection_tail(tail: &[&str]) -> bool {
    matches!(
        tail,
        ["steps"] | ["checkpoints"] | ["checkpoints", _] | ["replay"]
    )
}

fn resume_contract_value(state: Option<RecordedRuntimeState>, run_id: &str) -> Value {
    const PERSISTED_KEYS: [&str; 5] = [
        "run_id",
        "workflow_id",
        "step_seq",
        "state_json",
        "checkpoint_schema_version",
    ];
    const EPHEMERAL_KEYS: [&str; 3] = ["_deps", "_rt_join", "_rt"];
    const SUPPORTED_WAIT_REASONS: [&str; 6] = [
        "approval",
        "message",
        "schedule_delay",
        "external_callback",
        "dependency",
        "rate_window",
    ];

    let has_checkpoint = state.as_ref().is_some_and(|state| state.last_step_seq >= 0);
    let mut state_keys = state
        .as_ref()
        .map(|state| state.state.keys().cloned().collect::<Vec<_>>())
        .unwrap_or_default();
    state_keys.sort();
    let resume_options = state
        .as_ref()
        .map(|state| {
            state
                .frontier
                .suspended
                .iter()
                .map(|(node_id, _, token_id, _)| {
                    json!({
                        "suspended_node_id": node_id,
                        "suspended_token_id": token_id,
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let latest_wait_reason = state.as_ref().and_then(|state| {
        state
            .state
            .get("wait_reason")
            .cloned()
            .or_else(|| state.wait_reason.clone().map(Value::String))
    });
    let mut contract = json!({
        "run_id": run_id,
        "latest_checkpoint_step_seq": state.as_ref().filter(|_| has_checkpoint).map(|state| state.last_step_seq),
        "latest_wait_reason": latest_wait_reason,
        "checkpoint_schema_version": if has_checkpoint { Value::from(1) } else { Value::Null },
        "persisted_keys": PERSISTED_KEYS,
        "ephemeral_keys": EPHEMERAL_KEYS,
        "supported_wait_reasons": SUPPORTED_WAIT_REASONS,
        "compatible": has_checkpoint,
        "state_keys": state_keys,
        "resume_options": resume_options,
    });
    if let Some(state) = state {
        let node_ops = state
            .state
            .get("_rt_node_ops")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let node_versions = state
            .state
            .get("_rt_node_versions")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let node_environment_ids = state
            .state
            .get("_rt_node_environment_ids")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let node_worker_identities = state
            .state
            .get("_rt_node_worker_identities")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let node_executor_targets = state
            .state
            .get("_rt_node_executor_targets")
            .cloned()
            .unwrap_or_else(|| json!({}));
        contract["status"] = json!(state.status);
        contract["wait_reason"] = json!(state.wait_reason);
        contract["resume_payload"] = json!(state.resume_payload);
        contract["suspended"] = json!(state.frontier.suspended);
        contract["last_step_seq"] = json!(state.last_step_seq);
        contract["runtime_routes"] = json!(state.static_routes);
        contract["node_ops"] = node_ops;
        contract["node_versions"] = node_versions;
        contract["node_environment_ids"] = node_environment_ids;
        contract["node_worker_identities"] = node_worker_identities;
        if node_executor_targets
            .as_object()
            .is_some_and(|targets| !targets.is_empty())
        {
            contract["node_executor_targets"] = node_executor_targets;
        }
    }
    contract
}

fn active_runtime_lane_covers_token(lanes: &[ProjectedLaneMessage], token_id: &str) -> bool {
    lanes.iter().any(|lane| {
        matches!(lane.status.as_str(), "pending" | "claimed")
            && lane
                .payload_json
                .as_deref()
                .and_then(|payload| serde_json::from_str::<Value>(payload).ok())
                .and_then(|payload| payload["token_id"].as_str().map(str::to_owned))
                .is_some_and(|candidate| candidate == token_id)
    })
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct RuntimeGraphPlan {
    start_node_id: String,
    join_node_ids: Vec<String>,
    start_join_mask: i64,
    routes: Vec<kogwistar_runtime::RuntimeStaticRoute>,
    node_ops: std::collections::BTreeMap<String, String>,
    node_versions: std::collections::BTreeMap<String, String>,
    node_environment_ids: std::collections::BTreeMap<String, String>,
    node_worker_identities: std::collections::BTreeMap<String, Value>,
    node_executor_targets: std::collections::BTreeMap<String, String>,
}

fn is_answer_workflow_id(workflow_id: &str) -> bool {
    matches!(workflow_id, "agentic_answering.v2" | "debug.rag.v1")
}

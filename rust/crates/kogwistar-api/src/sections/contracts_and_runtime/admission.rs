fn answer_workflow_admission_ready(
    workflow_id: &str,
    plan: Option<&RuntimeGraphPlan>,
    native_operations: &kogwistar_runtime::NativeOperationRegistry,
) -> bool {
    !is_answer_workflow_id(workflow_id)
        || plan.is_some_and(|value| {
            answer_workflow_plan_is_executable(workflow_id, value, native_operations)
        })
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/contracts_and_runtime.rs#answer_workflow_plan_is_executable; python=kogwistar/conversation/agentic_answering_design.py#build_agentic_answering_workflow_design; fixture=contracts/golden/answer-workflow-runtime-contract-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/answer_workflow_admission.rs#answer_workflow_admission_supports_per_node_python_and_registered_rust_executors; python_test=tests/workflow/test_agentic_answering_workflow_design_spec.py#test_answer_designs_match_shared_runtime_admission_contract
fn answer_workflow_plan_is_executable(
    workflow_id: &str,
    plan: &RuntimeGraphPlan,
    native_operations: &kogwistar_runtime::NativeOperationRegistry,
) -> bool {
    let contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/answer-workflow-runtime-contract-v1.json"
    ))
    .expect("answer workflow runtime contract fixture is valid JSON");
    if contract["schema_version"].as_u64() != Some(1) {
        return false;
    }
    let Some(workflow) = contract["workflows"].get(workflow_id) else {
        return false;
    };
    let required_ops = workflow["required_ops"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    let required_predicates = workflow["required_predicates"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    let python_executor_ops = workflow["python_executor_ops"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    let python_op_version = workflow["python_op_version"].as_str();
    let Some(required_routes) = workflow["required_routes"].as_array() else {
        return false;
    };
    let Some(required_fanout_ops) = workflow["required_fanout_ops"].as_array() else {
        return false;
    };
    let required_fanout_ops = required_fanout_ops
        .iter()
        .filter_map(Value::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    let Some(required_join_ops) = workflow["required_join_ops"].as_array() else {
        return false;
    };
    let required_join_ops = required_join_ops
        .iter()
        .filter_map(Value::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    if required_ops.is_empty()
        || !python_executor_ops.is_subset(&required_ops)
        || (!python_executor_ops.is_empty() && python_op_version.is_none())
        || required_routes.is_empty()
    {
        return false;
    }
    let Some(start_op) = plan.node_ops.get(&plan.start_node_id) else {
        return false;
    };
    let plan_ops = plan
        .node_ops
        .values()
        .map(String::as_str)
        .collect::<std::collections::BTreeSet<_>>();
    let plan_predicates = plan
        .routes
        .iter()
        .filter_map(|route| route.predicate.as_deref())
        .collect::<std::collections::BTreeSet<_>>();
    let mut plan_fanout_ops = std::collections::BTreeSet::new();
    for route in plan.routes.iter().filter(|route| route.source_fanout) {
        let Some(source_op) = plan.node_ops.get(&route.source_node_id) else {
            return false;
        };
        plan_fanout_ops.insert(source_op.as_str());
    }
    let plan_join_ops = plan
        .join_node_ids
        .iter()
        .filter_map(|node_id| plan.node_ops.get(node_id).map(String::as_str))
        .collect::<std::collections::BTreeSet<_>>();
    let requires_default_route = workflow["requires_default_route"].as_bool() == Some(true);
    let mut expected_route_semantics = Vec::with_capacity(required_routes.len());
    for route in required_routes {
        let (Some(source), Some(target), Some(is_default), Some(priority), Some(multiplicity)) = (
            route["from"].as_str(),
            route["to"].as_str(),
            route["default"].as_bool(),
            route["priority"].as_i64(),
            route["multiplicity"].as_str(),
        ) else {
            return false;
        };
        let predicate = match &route["predicate"] {
            Value::Null => None,
            Value::String(value) if !value.is_empty() => Some(value.clone()),
            _ => return false,
        };
        expected_route_semantics.push((
            source.to_owned(),
            target.to_owned(),
            predicate,
            is_default,
            priority,
            multiplicity.to_owned(),
        ));
    }
    let mut actual_route_semantics = Vec::with_capacity(plan.routes.len());
    for route in &plan.routes {
        let (Some(source), Some(target)) = (
            plan.node_ops.get(&route.source_node_id),
            plan.node_ops.get(&route.target_node_id),
        ) else {
            return false;
        };
        actual_route_semantics.push((
            source.clone(),
            target.clone(),
            route.predicate.clone(),
            route.is_default,
            route.priority,
            route.multiplicity.clone(),
        ));
    }
    expected_route_semantics.sort();
    actual_route_semantics.sort();
    if start_op != "start"
        || plan.node_ops.len() != required_ops.len()
        || plan.node_versions.len() != required_ops.len()
        || plan_ops != required_ops
        || plan_predicates != required_predicates
        || plan_fanout_ops != required_fanout_ops
        || plan_join_ops != required_join_ops
        || actual_route_semantics != expected_route_semantics
        || (requires_default_route && !plan.routes.iter().any(|route| route.is_default))
    {
        return false;
    }
    plan.node_ops.iter().all(|(node_id, op)| {
        let Some(version) = plan.node_versions.get(node_id).map(String::as_str) else {
            return false;
        };
        match plan
            .node_executor_targets
            .get(node_id)
            .map(String::as_str)
            .unwrap_or(kogwistar_runtime::PYTHON_EXECUTOR_TARGET)
        {
            kogwistar_runtime::PYTHON_EXECUTOR_TARGET => {
                python_executor_ops.contains(op.as_str()) && Some(version) == python_op_version
            }
            kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET => {
                native_operations.supports(op, version)
            }
            _ => false,
        }
    })
}

fn submitted_runtime_graph_conflicts(
    graph_plan: &RuntimeGraphPlan,
    input: &RuntimeSubmitRun,
) -> bool {
    let Some(start_node_id) = input
        .start_node_id
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
    else {
        return false;
    };
    if input.node_ops.is_empty() {
        return false;
    }
    let canonical_routes = |routes: &[kogwistar_runtime::RuntimeStaticRoute]| {
        let mut values = routes
            .iter()
            .cloned()
            .map(|mut route| {
                route.aliases.sort();
                route.aliases.dedup();
                serde_json::to_string(&route).expect("runtime route serializes")
            })
            .collect::<Vec<_>>();
        values.sort();
        values
    };
    let submitted_versions = if input.node_versions.is_empty() {
        input
            .node_ops
            .keys()
            .map(|node_id| (node_id.clone(), "v1".to_owned()))
            .collect()
    } else {
        input.node_versions.clone()
    };
    let submitted_environment_ids = input.node_environment_ids.clone();
    graph_plan.start_node_id != start_node_id
        || graph_plan.join_node_ids != input.join_node_ids
        || graph_plan.start_join_mask != input.start_join_mask
        || canonical_routes(&graph_plan.routes) != canonical_routes(&input.runtime_routes)
        || graph_plan.node_ops != input.node_ops
        || graph_plan.node_versions != submitted_versions
        || graph_plan.node_environment_ids != submitted_environment_ids
        || graph_plan.node_worker_identities != input.node_worker_identities
        || graph_plan.node_executor_targets != input.node_executor_targets
}

fn runtime_worker_identity_map_is_valid(
    identities: &BTreeMap<String, Value>,
    environment_ids: &BTreeMap<String, String>,
    executor_targets: &BTreeMap<String, String>,
) -> bool {
    identities.iter().all(|(node_id, raw_identity)| {
        if node_id.trim().is_empty() {
            return false;
        }
        let Ok(identity) =
            kogwistar_contracts::worker_identity_attestation_from_str(&raw_identity.to_string())
        else {
            return false;
        };
        environment_ids.get(node_id) == Some(&identity.environment_id)
            && executor_targets
                .get(node_id)
                .map(String::as_str)
                .unwrap_or(kogwistar_runtime::PYTHON_EXECUTOR_TARGET)
                == kogwistar_runtime::PYTHON_EXECUTOR_TARGET
    })
}

fn runtime_join_outstanding(join_count: usize, start_join_mask: i64) -> Vec<i64> {
    (0..join_count)
        .map(|index| i64::from(start_join_mask & (1_i64 << index) != 0))
        .collect()
}

fn default_runtime_priority_class() -> String {
    "foreground".to_owned()
}

fn native_operation_name(operation: &str) -> Option<&str> {
    kogwistar_runtime::native_operation_name(operation)
}

fn validate_native_operation_registry(
    operations: &std::collections::BTreeMap<String, String>,
    versions: &std::collections::BTreeMap<String, String>,
    executor_targets: &std::collections::BTreeMap<String, String>,
    registry: &kogwistar_runtime::NativeOperationRegistry,
) -> Result<(), (&'static str, String)> {
    for (node_id, target) in executor_targets {
        let Some(operation) = operations.get(node_id) else {
            return Err((
                "KOGWISTAR_INVALID_EXECUTOR_TARGET",
                format!("executor target references unknown workflow node {node_id:?}"),
            ));
        };
        if !matches!(
            target.as_str(),
            kogwistar_runtime::PYTHON_EXECUTOR_TARGET
                | kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET
        ) {
            return Err((
                "KOGWISTAR_INVALID_EXECUTOR_TARGET",
                format!("workflow node {node_id:?} has unsupported executor target {target:?}"),
            ));
        }
        if target == kogwistar_runtime::PYTHON_EXECUTOR_TARGET
            && native_operation_name(operation).is_some()
        {
            return Err((
                "KOGWISTAR_INVALID_EXECUTOR_TARGET",
                format!("Rust-native operation for workflow node {node_id:?} cannot target Python"),
            ));
        }
    }
    for (node_id, operation) in operations {
        let target = executor_targets.get(node_id).map(String::as_str);
        let rust_targeted = target == Some(kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET);
        let legacy_native_name = target.is_none() && operation.starts_with("rust-native/");
        let Some(name) = kogwistar_runtime::native_operation_for_target(operation, target) else {
            if (rust_targeted || legacy_native_name)
                && (operation.trim().is_empty()
                    || (operation.starts_with("rust-native/")
                        && native_operation_name(operation).is_none()))
            {
                return Err((
                    "KOGWISTAR_INVALID_NATIVE_OPERATION",
                    format!("node {node_id:?} has an empty Rust-native operation name"),
                ));
            }
            continue;
        };
        let version = versions.get(node_id).map(String::as_str).unwrap_or("v1");
        if !registry.supports(name, version) {
            return Err((
                "KOGWISTAR_NATIVE_OPERATION_UNREGISTERED",
                format!(
                    "Rust-native operation {name:?} version {version:?} for node {node_id:?} is not registered"
                ),
            ));
        }
    }
    Ok(())
}

fn add_executor_target(payload: &mut Value, operation: &str, executor_target: Option<&str>) {
    if let Some(target) = executor_target.or_else(|| {
        native_operation_name(operation).map(|_| kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET)
    }) {
        payload["executor_target"] = json!(target);
    }
}

fn runtime_worker_recipient_for_operation(
    operation: &str,
    environment_id: Option<&str>,
    executor_target: Option<&str>,
    worker_identity: Option<&Value>,
) -> String {
    let target = executor_target.or_else(|| {
        native_operation_name(operation).map(|_| kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET)
    });
    if target == Some(kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET) {
        kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_owned() + "-worker"
    } else if let Some(identity) = worker_identity {
        let Some(environment_id) = identity["environment_id"].as_str() else {
            return "python-worker-identity-invalid".to_owned();
        };
        let Some(artifact_sha256) = identity["artifact_sha256"].as_str() else {
            return "python-worker-identity-invalid".to_owned();
        };
        let Some(dependency_lock_sha256) = identity["dependency_lock_sha256"].as_str() else {
            return "python-worker-identity-invalid".to_owned();
        };
        runtime_worker_identity_recipient(environment_id, artifact_sha256, dependency_lock_sha256)
    } else {
        runtime_worker_recipient(environment_id)
    }
}

fn runtime_worker_recipient_for_state(state: &RecordedRuntimeState, node_id: &str) -> String {
    let operation = state
        .state
        .get("_rt_node_ops")
        .and_then(Value::as_object)
        .and_then(|ops| ops.get(node_id))
        .and_then(Value::as_str)
        .unwrap_or("noop");
    let environment_id = state
        .state
        .get("_rt_node_environment_ids")
        .and_then(Value::as_object)
        .and_then(|ids| ids.get(node_id))
        .and_then(Value::as_str);
    let executor_target = state
        .state
        .get("_rt_node_executor_targets")
        .and_then(Value::as_object)
        .and_then(|targets| targets.get(node_id))
        .and_then(Value::as_str);
    let worker_identity = state
        .state
        .get("_rt_node_worker_identities")
        .and_then(Value::as_object)
        .and_then(|identities| identities.get(node_id));
    runtime_worker_recipient_for_operation(
        operation,
        environment_id,
        executor_target,
        worker_identity,
    )
}

fn install_authoritative_node_executor_targets(
    state: &mut serde_json::Map<String, Value>,
    targets: &std::collections::BTreeMap<String, String>,
) {
    state.remove("_rt_node_executor_targets");
    if !targets.is_empty() {
        state.insert(
            "_rt_node_executor_targets".to_owned(),
            serde_json::to_value(targets).expect("runtime node executor targets serialize"),
        );
    }
}

fn effective_runtime_claim_recipients(values: &[String]) -> Result<Vec<String>, String> {
    if values.is_empty() {
        return Ok(vec!["python-worker".to_owned()]);
    }
    let mut unique = BTreeSet::new();
    let mut ordered = Vec::with_capacity(values.len());
    for value in values {
        if value.trim().is_empty() || value.trim() != value || value.len() > 256 {
            return Err(
                "recipient_ids must contain canonical non-empty values up to 256 bytes".to_owned(),
            );
        }
        if !unique.insert(value.clone()) {
            return Err("recipient_ids must not contain duplicates".to_owned());
        }
        ordered.push(value.clone());
    }
    Ok(ordered)
}

const REGISTERED_WORKER_IDENTITY_CLAIM: &str = "kogwistar_worker_identity";

fn runtime_claim_identity_registration_matches(
    principal: &Value,
    recipient_ids: &[String],
) -> Result<(), &'static str> {
    let identity_recipients = recipient_ids
        .iter()
        .filter(|recipient| recipient.starts_with("python-worker-identity-"))
        .collect::<Vec<_>>();
    if identity_recipients.is_empty() {
        return Ok(());
    }
    if identity_recipients.len() != 1 {
        return Err("one registered worker identity recipient is allowed per claim");
    }

    let registered = principal
        .get(REGISTERED_WORKER_IDENTITY_CLAIM)
        .ok_or("authenticated principal has no registered worker identity")?;
    let identity = worker_identity_attestation_from_str(&registered.to_string())
        .map_err(|_| "authenticated worker identity registration is invalid")?;
    let expected_recipient = runtime_worker_identity_recipient(
        &identity.environment_id,
        &identity.artifact_sha256,
        &identity.dependency_lock_sha256,
    );
    if identity_recipients[0] != &expected_recipient {
        return Err("requested worker identity is not registered to this principal");
    }
    Ok(())
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RuntimeSubmitRun {
    #[serde(default)]
    run_id: Option<String>,
    workflow_id: String,
    conversation_id: String,
    #[serde(default)]
    turn_node_id: Option<String>,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expected_run_owner_id: Option<String>,
    #[serde(default)]
    initial_state: serde_json::Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    trace_context: Option<kogwistar_runtime::RuntimeTraceContextV1>,
    #[serde(default = "default_runtime_priority_class")]
    priority_class: String,
    #[serde(default)]
    token_budget: Option<i64>,
    #[serde(default)]
    time_budget_ms: Option<i64>,
    #[serde(default = "default_runtime_kind")]
    runtime_kind: String,
    #[serde(default)]
    join_node_ids: Vec<String>,
    #[serde(default)]
    start_join_mask: i64,
    #[serde(default)]
    runtime_routes: Vec<kogwistar_runtime::RuntimeStaticRoute>,
    #[serde(default)]
    start_node_id: Option<String>,
    #[serde(default)]
    node_ops: BTreeMap<String, String>,
    #[serde(default)]
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    node_versions: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    node_environment_ids: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    node_worker_identities: BTreeMap<String, Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    node_executor_targets: BTreeMap<String, String>,
}

fn expected_run_owner_matches(expected: Option<&str>, authenticated: Option<&str>) -> bool {
    expected.is_none_or(|expected| authenticated == Some(expected.trim()))
}

fn install_runtime_trace_context(
    state: &mut serde_json::Map<String, Value>,
    trace_context: Option<&kogwistar_runtime::RuntimeTraceContextV1>,
) -> Result<(), &'static str> {
    // The caller cannot smuggle reserved trace state through initial_state.
    state.remove("_rt_trace_context");
    let Some(trace_context) = trace_context else {
        return Ok(());
    };
    if !trace_context.is_valid() {
        return Err("trace_context contains invalid or oversized identifiers");
    }
    state.insert(
        "_rt_trace_context".to_owned(),
        serde_json::to_value(trace_context).expect("runtime trace context serializes"),
    );
    Ok(())
}

fn default_runtime_claim_limit() -> usize {
    1
}

fn default_runtime_claim_lease() -> i64 {
    60
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RuntimeClaimRequest {
    claimed_by: String,
    #[serde(default = "default_runtime_claim_limit")]
    limit: usize,
    #[serde(default = "default_runtime_claim_lease")]
    lease_seconds: i64,
    #[serde(default)]
    run_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    recipient_ids: Vec<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RuntimeWorkerResultRequest {
    handoff: RecordedWorkerHandoff,
    #[serde(default)]
    transition: Option<RecordedRuntimeTransition>,
    #[serde(default)]
    effect: Option<RecordedWorkerSuccessEffect>,
}

fn runtime_worker_result_from_body(
    body: &[u8],
) -> Result<RuntimeWorkerResultRequest, ApiEffectResponse> {
    if body.len() > MAX_RUNTIME_WORKER_RESULT_BYTES {
        return Err(effect_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "KOGWISTAR_REQUEST_TOO_LARGE",
            "Runtime worker result exceeds the 2 MiB request limit",
        ));
    }
    serde_json::from_slice(body).map_err(|error| {
        effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            error.to_string(),
        )
    })
}

fn validate_runtime_lane_executor(
    lane: &ProjectedLaneMessage,
    requested_executor_target: &str,
) -> Result<(), &'static str> {
    let recipient_target = (lane.recipient_id == "rust-native-worker")
        .then_some(kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET);
    let payload = match lane.payload_json.as_deref() {
        Some(payload_json) => Some(
            serde_json::from_str::<Value>(payload_json)
                .map_err(|_| "claimed runtime lane payload is not valid JSON")?,
        ),
        None => None,
    };
    let operation_target = payload
        .as_ref()
        .and_then(|value| value.get("op"))
        .and_then(Value::as_str)
        .and_then(kogwistar_runtime::native_operation_name)
        .map(|_| kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET);
    let explicit_target = match payload
        .as_ref()
        .and_then(|value| value.get("executor_target"))
    {
        Some(Value::String(target)) => Some(target.as_str()),
        Some(Value::Null) | None => None,
        Some(_) => return Err("claimed runtime lane has an invalid executor target"),
    };
    if explicit_target.is_some_and(|target| {
        recipient_target.is_some_and(|recipient| recipient != target)
            || operation_target.is_some_and(|operation| operation != target)
    }) {
        return Err("claimed runtime lane executor metadata is inconsistent");
    }
    let actual_target = explicit_target
        .or(operation_target)
        .or(recipient_target)
        .unwrap_or("python-worker");
    if actual_target != requested_executor_target {
        return Err("worker result route does not match the claimed lane executor target");
    }
    Ok(())
}

fn validate_python_worker_submission_trace_binding(
    trace_events: &[Value],
    handoff: &RecordedWorkerHandoff,
) -> Result<(), &'static str> {
    let expected_fields = [
        ("message_id", handoff.message_id.as_str()),
        ("run_id", handoff.run_id.as_str()),
        ("step_id", handoff.step_id.as_str()),
        ("correlation_id", handoff.correlation_id.as_str()),
    ];
    let mut prepared_count = 0;
    let mut submitted_events = Vec::new();
    for event in trace_events {
        let kind = event.get("event").and_then(Value::as_str);
        if !matches!(
            kind,
            Some("runtime.python_worker.result_prepared")
                | Some("runtime.python_worker.result_submitted")
        ) {
            continue;
        }
        if event
            .get("schema_version")
            .is_some_and(|value| value.as_u64() != Some(1))
            || event
                .get("executor_target")
                .is_some_and(|value| value.as_str() != Some("python-worker"))
            || event
                .get("identity_source")
                .is_some_and(|value| value.as_str() != Some("worker_configuration"))
            || event
                .get("worker_id")
                .and_then(Value::as_str)
                .is_some_and(str::is_empty)
        {
            return Err("Python worker trace event has an invalid identity envelope");
        }
        for (field, expected) in expected_fields {
            if event
                .get(field)
                .and_then(Value::as_str)
                .is_some_and(|actual| actual != expected)
            {
                return Err("Python worker trace event does not match the claimed handoff");
            }
        }
        match kind {
            Some("runtime.python_worker.result_prepared") => prepared_count += 1,
            Some("runtime.python_worker.result_submitted") => submitted_events.push(event),
            _ => unreachable!("filtered to known Python worker trace events"),
        }
    }
    if prepared_count > 1 {
        return Err("multiple Python worker result-prepared trace events");
    }
    let Some(event) = submitted_events.first() else {
        return Ok(());
    };
    if submitted_events.len() > 1 {
        return Err("multiple Python worker result-submitted trace events");
    }

    let lease_claim_id = handoff.claimed_by.as_str();
    let Some((worker_id, lease_nonce)) = lease_claim_id.rsplit_once('#') else {
        return Err("Python worker submission lease claim ID is malformed");
    };
    if worker_id.is_empty() || lease_nonce.is_empty() {
        return Err("Python worker submission lease claim ID is malformed");
    }
    if event.get("schema_version").and_then(Value::as_u64) != Some(1)
        || event.get("executor_target").and_then(Value::as_str) != Some("python-worker")
        || event.get("worker_id").and_then(Value::as_str) != Some(worker_id)
        || event.get("identity_source").and_then(Value::as_str) != Some("worker_configuration")
        || event.get("lease_claim_id").and_then(Value::as_str) != Some(lease_claim_id)
    {
        return Err("Python worker submission trace does not match the claimed lease");
    }
    Ok(())
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RuntimeNativeExecuteRequest {
    handoff: RecordedWorkerHandoff,
    payload: Value,
}

fn native_step_request_from_payload(
    handoff: &RecordedWorkerHandoff,
    payload: Value,
) -> Result<kogwistar_runtime::RuntimeNativeStepRequest, String> {
    if handoff.claimed_by != "rust-native-worker"
        && !handoff.claimed_by.starts_with("rust-native-worker#")
    {
        return Err("native execution requires the rust-native worker claim".to_owned());
    }
    if payload["kind"] == "workflow.run.execute" {
        if payload["executor_target"]
            .as_str()
            .is_some_and(|target| target != kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET)
        {
            return Err("native run payload has a conflicting executor target".to_owned());
        }
        let run_id = payload["run_id"]
            .as_str()
            .ok_or_else(|| "native run payload lacks run_id".to_owned())?;
        let workflow_id = payload["workflow_id"]
            .as_str()
            .ok_or_else(|| "native run payload lacks workflow_id".to_owned())?;
        let conversation_id = payload["conversation_id"]
            .as_str()
            .ok_or_else(|| "native run payload lacks conversation_id".to_owned())?;
        let node_id = payload["start_node_id"]
            .as_str()
            .ok_or_else(|| "native run payload lacks start_node_id".to_owned())?;
        let executor_target = payload["executor_target"].as_str();
        let operation = payload["op"]
            .as_str()
            .and_then(|operation| {
                kogwistar_runtime::native_operation_for_target(operation, executor_target)
            })
            .ok_or_else(|| {
                "native run payload must resolve to a registered Rust operation".to_owned()
            })?;
        let runtime_routes = serde_json::from_value(payload["runtime_routes"].clone())
            .map_err(|error| format!("invalid native runtime routes: {error}"))?;
        if handoff.run_id != run_id || handoff.step_id != node_id {
            return Err("native run payload does not match the claimed handoff".to_owned());
        }
        let op_version = match payload.get("op_version") {
            None => "v1".to_owned(),
            Some(Value::String(version)) => version.clone(),
            Some(_) => return Err("native run payload has an invalid op_version".to_owned()),
        };
        return Ok(kogwistar_runtime::RuntimeNativeStepRequest {
            executor_target: kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_owned(),
            operation: operation.to_owned(),
            op_version,
            run_id: run_id.to_owned(),
            workflow_id: workflow_id.to_owned(),
            node_id: node_id.to_owned(),
            conversation_id: conversation_id.to_owned(),
            turn_node_id: payload["turn_node_id"].as_str().map(str::to_owned),
            token_id: run_id.to_owned(),
            parent_token_id: None,
            step_seq: 0,
            state: serde_json::from_value(payload["initial_state"].clone())
                .map_err(|error| format!("invalid native initial state: {error}"))?,
            runtime_routes,
            ephemeral_context: Map::new(),
        });
    }

    let payload: kogwistar_runtime::RuntimeStepExecutePayload = serde_json::from_value(payload)
        .map_err(|error| format!("invalid native step payload: {error}"))?;
    let operation = payload
        .op
        .as_str()
        .and_then(|operation| {
            kogwistar_runtime::native_operation_for_target(
                operation,
                payload.executor_target.as_deref(),
            )
        })
        .ok_or_else(|| {
            "native step payload must resolve to a registered Rust operation".to_owned()
        })?;
    if payload
        .executor_target
        .as_deref()
        .is_some_and(|target| target != kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET)
    {
        return Err("native step payload has a conflicting executor target".to_owned());
    }
    if handoff.run_id != payload.run_id || handoff.step_id != payload.node_id {
        return Err("native step payload does not match the claimed handoff".to_owned());
    }
    Ok(kogwistar_runtime::RuntimeNativeStepRequest {
        executor_target: kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_owned(),
        operation: operation.to_owned(),
        op_version: payload.op_version,
        run_id: payload.run_id,
        workflow_id: payload.workflow_id,
        node_id: payload.node_id,
        conversation_id: payload.conversation_id,
        turn_node_id: payload.turn_node_id,
        token_id: payload.token_id,
        parent_token_id: payload.parent_token_id,
        step_seq: payload.step_seq,
        state: payload.state,
        runtime_routes: payload.runtime_routes,
        ephemeral_context: Map::new(),
    })
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RuntimeResumeRequest {
    suspended_node_id: String,
    suspended_token_id: String,
    #[serde(default)]
    client_result: Value,
    workflow_id: String,
    conversation_id: String,
    #[serde(default)]
    turn_node_id: Option<String>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct RuntimeClaimedWork {
    message_id: String,
    claimed_by: String,
    run_id: String,
    step_id: Option<String>,
    correlation_id: Option<String>,
    payload: Value,
    expected_event_seq: i64,
    lease_until: Option<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    worker_effect_capabilities: Vec<String>,
    #[serde(skip)]
    attempt_number: u64,
}

fn runtime_claimed_work(
    lane: ProjectedLaneMessage,
    claimed_by: &str,
    run_id: String,
    payload: Value,
    expected_event_seq: i64,
) -> RuntimeClaimedWork {
    let attempt_number = lane.retry_count.max(0).saturating_add(1) as u64;
    let payload = if lane.recipient_id.starts_with("python-worker") && attempt_number > 1 {
        let mut payload = payload;
        if let Some(fields) = payload.as_object_mut() {
            fields.insert("attempt".to_owned(), Value::from(attempt_number));
        }
        payload
    } else {
        payload
    };
    RuntimeClaimedWork {
        message_id: lane.message_id,
        claimed_by: claimed_by.to_owned(),
        run_id,
        step_id: lane.step_id,
        correlation_id: lane.correlation_id,
        payload,
        expected_event_seq,
        lease_until: lane.lease_until,
        worker_effect_capabilities: Vec::new(),
        attempt_number,
    }
}

fn runtime_start_transition(payload: &Value, run_id: &str) -> RecordedRuntimeTransition {
    let start_node_id = payload["start_node_id"].as_str().unwrap_or("start");
    let join_node_ids = string_list(&payload["join_node_ids"]);
    let start_join_mask = payload["start_join_mask"].as_i64().unwrap_or_default();
    RecordedRuntimeTransition {
        contract_version: RECORDED_RUNTIME_CONTRACT_VERSION,
        transition_id: format!("start-{run_id}"),
        expected_event_seq: payload["expected_event_seq"].as_i64().unwrap_or_default(),
        kind: RecordedTransitionKind::Start,
        run_id: run_id.to_owned(),
        workflow_id: payload["workflow_id"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        conversation_id: payload["conversation_id"]
            .as_str()
            .unwrap_or_default()
            .to_owned(),
        user_id: payload["user_id"].as_str().map(str::to_owned),
        user_turn_node_id: payload["turn_node_id"].as_str().map(str::to_owned),
        step_seq: 0,
        node_id: Some(start_node_id.to_owned()),
        token_id: Some(run_id.to_owned()),
        parent_token_id: None,
        initial_state: Some(
            payload["initial_state"]
                .as_object()
                .cloned()
                .unwrap_or_default(),
        ),
        state_update: Vec::new(),
        update: None,
        state_schema: serde_json::Map::new(),
        frontier: Some(RuntimeFrontier {
            pending: vec![(
                start_node_id.to_owned(),
                start_join_mask,
                run_id.to_owned(),
                None,
            )],
            join_outstanding: runtime_join_outstanding(join_node_ids.len(), start_join_mask),
            join_waiters: join_node_ids
                .iter()
                .cloned()
                .map(|node_id| (node_id, Vec::new()))
                .collect(),
            join_node_ids,
            ..RuntimeFrontier::default()
        }),
        result: None,
        wait_reason: None,
        resume_payload: None,
        errors: Vec::new(),
    }
}

fn runtime_submit_retry_response(
    existing: &ServerRun,
    lanes: &[ProjectedLaneMessage],
    expected_worker_payload: &Value,
) -> Result<Option<Value>, String> {
    let Some(lane) = lanes.iter().find(|lane| {
        lane.run_id.as_deref() == Some(existing.run_id.as_str())
            && lane.msg_type == "workflow.run.execute"
    }) else {
        return Ok(None);
    };
    let mut persisted: Value =
        serde_json::from_str(lane.payload_json.as_deref().unwrap_or("{}"))
            .map_err(|error| format!("existing runtime admission payload is invalid: {error}"))?;
    if let Some(object) = persisted.as_object_mut() {
        object.remove("expected_event_seq");
        object.remove("runtime_started");
    }
    if &persisted != expected_worker_payload {
        return Err(format!(
            "run_id {:?} already belongs to a different runtime admission",
            existing.run_id
        ));
    }
    Ok(Some(json!({
        "run_id": existing.run_id,
        "conversation_id": existing.conversation_id,
        "workflow_id": existing.workflow_id,
        "turn_node_id": existing.user_turn_node_id,
        "status": existing.status,
        "priority_class": expected_worker_payload["priority_class"],
        "token_budget": expected_worker_payload["token_budget"],
        "time_budget_ms": expected_worker_payload["time_budget_ms"],
        "admission": "accepted",
        "idempotent": true,
        "lane_message_id": lane.message_id,
    })))
}

fn string_list(value: &Value) -> Vec<String> {
    value
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect()
}

fn runtime_graph_plan_from_snapshot(payload_json: &str) -> Option<RuntimeGraphPlan> {
    let payload: Value = serde_json::from_str(payload_json).ok()?;
    let nodes = payload["nodes"].as_array()?;
    let edges = payload["edges"].as_array()?;
    let node_ids = nodes
        .iter()
        .map(|node| node["id"].as_str().map(str::to_owned))
        .collect::<Option<Vec<_>>>()?;
    let node_id_set = node_ids
        .iter()
        .cloned()
        .collect::<std::collections::BTreeSet<_>>();
    if node_id_set.len() != node_ids.len() {
        return None;
    }
    let start_nodes = nodes
        .iter()
        .filter(|node| node["metadata"]["wf_start"].as_bool() == Some(true))
        .collect::<Vec<_>>();
    if start_nodes.len() != 1 {
        return None;
    }
    let start_node_id = start_nodes[0]["id"].as_str()?.to_owned();
    let node_ops = nodes
        .iter()
        .filter_map(|node| {
            let node_id = node["id"].as_str()?;
            let op = node["metadata"]["wf_op"]
                .as_str()
                .or_else(|| node["metadata"]["op"].as_str())
                .unwrap_or("noop");
            Some((node_id.to_owned(), op.to_owned()))
        })
        .collect();
    let node_versions = nodes
        .iter()
        .filter_map(|node| {
            let node_id = node["id"].as_str()?;
            let version = node["metadata"]["wf_version"]
                .as_str()
                .or_else(|| node["metadata"]["wf.version"].as_str())
                .unwrap_or("v1");
            Some((node_id.to_owned(), version.to_owned()))
        })
        .collect();
    let node_environment_ids: std::collections::BTreeMap<String, String> = nodes
        .iter()
        .filter_map(|node| {
            let node_id = node["id"].as_str()?;
            let environment_id = node["metadata"]["wf_environment_id"]
                .as_str()
                .or_else(|| node["metadata"]["wf.environment_id"].as_str())?
                .trim();
            if environment_id.is_empty() {
                return None;
            }
            Some((node_id.to_owned(), environment_id.to_owned()))
        })
        .collect();
    let mut node_executor_targets = std::collections::BTreeMap::new();
    for node in nodes {
        let Some(raw_target) = node["metadata"].get("wf_executor_target") else {
            continue;
        };
        let node_id = node["id"].as_str()?;
        let target = raw_target.as_str()?;
        if !matches!(
            target,
            kogwistar_runtime::PYTHON_EXECUTOR_TARGET
                | kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET
        ) {
            return None;
        }
        node_executor_targets.insert(node_id.to_owned(), target.to_owned());
    }
    let mut node_worker_identities = std::collections::BTreeMap::new();
    for node in nodes {
        let Some(raw_identity) = node["metadata"].get("wf_worker_identity") else {
            continue;
        };
        if raw_identity.is_null() {
            continue;
        }
        let node_id = node["id"].as_str()?;
        let identity =
            kogwistar_contracts::worker_identity_attestation_from_str(&raw_identity.to_string())
                .ok()?;
        let environment_id = node_environment_ids.get(node_id)?;
        if environment_id != &identity.environment_id
            || node_executor_targets
                .get(node_id)
                .map(String::as_str)
                .unwrap_or(kogwistar_runtime::PYTHON_EXECUTOR_TARGET)
                != kogwistar_runtime::PYTHON_EXECUTOR_TARGET
        {
            return None;
        }
        node_worker_identities.insert(node_id.to_owned(), serde_json::to_value(identity).ok()?);
    }
    let node_aliases = nodes
        .iter()
        .filter_map(|node| {
            let node_id = node["id"].as_str()?;
            let mut aliases = vec![
                node_id.to_owned(),
                node_id.split('|').next_back().unwrap_or(node_id).to_owned(),
            ];
            for alias in [node["label"].as_str(), node["metadata"]["wf_op"].as_str()] {
                if let Some(alias) = alias.filter(|value| !value.is_empty()) {
                    aliases.push(alias.to_owned());
                }
            }
            aliases.sort();
            aliases.dedup();
            Some((node_id.to_owned(), aliases))
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let mut join_node_ids = nodes
        .iter()
        .filter(|node| node["metadata"]["wf_join"].as_bool() == Some(true))
        .filter_map(|node| node["id"].as_str().map(str::to_owned))
        .collect::<Vec<_>>();
    join_node_ids.sort();
    if join_node_ids.len() >= i64::BITS as usize {
        return None;
    }
    let fanout_nodes = nodes
        .iter()
        .filter(|node| node["metadata"]["wf_fanout"].as_bool() == Some(true))
        .filter_map(|node| node["id"].as_str().map(str::to_owned))
        .collect::<std::collections::BTreeSet<_>>();
    let mut topology_edges = Vec::new();
    let mut route_metadata = Vec::new();
    let mut adjacency = std::collections::BTreeMap::<String, Vec<String>>::new();
    for edge in edges {
        let edge_id = edge["id"].as_str().unwrap_or_default().to_owned();
        let edge_label = edge["label"]
            .as_str()
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
        let predicate = edge["metadata"]["wf_predicate"]
            .as_str()
            .filter(|predicate| !predicate.is_empty())
            .map(str::to_owned);
        let multiplicity = edge["metadata"]["wf_multiplicity"]
            .as_str()
            .unwrap_or("one")
            .to_owned();
        let is_default = edge["metadata"]["wf_is_default"].as_bool().unwrap_or(false);
        let priority = edge["metadata"]["wf_priority"].as_i64().unwrap_or(100);
        // Python's workflow loader treats each design edge as a single transition
        // using its first source and first target. Keep Rust routing identical.
        let source = edge["source_ids"].as_array()?.first()?.as_str()?.to_owned();
        let target = edge["target_ids"].as_array()?.first()?.as_str()?.to_owned();
        if !node_id_set.contains(&source) || !node_id_set.contains(&target) {
            return None;
        }
        topology_edges.push([source.clone(), target.clone()]);
        adjacency
            .entry(source.clone())
            .or_default()
            .push(target.clone());
        let mut aliases = node_aliases.get(&target).cloned().unwrap_or_else(|| {
            vec![
                target.clone(),
                target.split('|').next_back().unwrap_or(&target).to_owned(),
            ]
        });
        if let Some(label) = edge_label.as_ref()
            && !aliases.contains(label)
        {
            aliases.push(label.clone());
        }
        aliases.sort();
        aliases.dedup();
        route_metadata.push((
            edge_id,
            source.clone(),
            target,
            aliases,
            predicate,
            multiplicity,
            is_default,
            priority,
            fanout_nodes.contains(&source),
        ));
    }
    let reachable = {
        let mut visited = std::collections::BTreeSet::new();
        let mut pending = vec![start_node_id.clone()];
        while let Some(node_id) = pending.pop() {
            if visited.insert(node_id.clone()) {
                pending.extend(adjacency.get(&node_id).into_iter().flatten().cloned());
            }
        }
        visited
    };
    let terminal_reachable = nodes.iter().any(|node| {
        let Some(node_id) = node["id"].as_str() else {
            return false;
        };
        let explicit_terminal = node["metadata"]["wf_terminal"].as_bool() == Some(true)
            || node["metadata"]["terminal"].as_bool() == Some(true);
        let sink = adjacency.get(node_id).is_none_or(Vec::is_empty);
        (explicit_terminal || sink) && reachable.contains(node_id)
    });
    if !terminal_reachable {
        return None;
    }
    let may_reach_json = kogwistar_contracts::workflow_may_reach_join_from_str(
        &serde_json::to_string(&json!({
            "node_ids": node_ids,
            "edges": topology_edges,
            "join_ids": join_node_ids,
        }))
        .ok()?,
    )
    .ok()?;
    let may_reach: Value = serde_json::from_str(&may_reach_json).ok()?;
    let mask = |node_id: &str| -> i64 {
        may_reach[node_id]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
            .filter(|bit| *bit < i64::BITS as u64)
            .fold(0_i64, |value, bit| value | (1_i64 << bit))
    };
    let routes = route_metadata
        .into_iter()
        .map(
            |(
                edge_id,
                source_node_id,
                target_node_id,
                target_aliases,
                predicate,
                multiplicity,
                is_default,
                priority,
                source_fanout,
            )| {
                kogwistar_runtime::RuntimeStaticRoute {
                    edge_id,
                    source_node_id,
                    join_mask: mask(&target_node_id),
                    target_node_id,
                    aliases: target_aliases,
                    predicate,
                    multiplicity,
                    is_default,
                    priority,
                    source_fanout,
                }
            },
        )
        .collect();
    Some(RuntimeGraphPlan {
        start_join_mask: mask(&start_node_id),
        start_node_id,
        join_node_ids,
        routes,
        node_ops,
        node_versions,
        node_environment_ids,
        node_worker_identities,
        node_executor_targets,
    })
}

fn exact_runtime_graph_plan(
    projection: Option<NamedProjection>,
    snapshot: Option<WorkflowDesignSnapshot>,
) -> Option<RuntimeGraphPlan> {
    let projection = projection?;
    let snapshot = snapshot?;
    if !matches!(
        projection.materialization_status.as_str(),
        "ready" | "rust_event_only"
    ) || projection.payload["current_version"].as_i64()? != snapshot.version
        || projection.payload["snapshot_schema_version"]
            .as_i64()
            .is_some_and(|version| version != snapshot.schema_version)
    {
        return None;
    }
    runtime_graph_plan_from_snapshot(&snapshot.payload_json)
}

fn runtime_snapshot_declares_worker_identity(snapshot: Option<&WorkflowDesignSnapshot>) -> bool {
    let Some(snapshot) = snapshot else {
        return false;
    };
    let Ok(payload) = serde_json::from_str::<Value>(&snapshot.payload_json) else {
        return false;
    };
    payload["nodes"].as_array().is_some_and(|nodes| {
        nodes
            .iter()
            .any(|node| !node["metadata"]["wf_worker_identity"].is_null())
    })
}

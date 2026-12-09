fn operational_effect(
    request: &ApiEffectRequest,
    path: &str,
    runs: Vec<ServerRun>,
    lanes: Vec<ProjectedLaneMessage>,
    events: Vec<ServerRunEvent>,
    services: Vec<Value>,
    service_event_rows: Vec<(i64, String, String, String, String)>,
) -> ApiEffectResponse {
    let limit = query_integer(&request.path_and_query, "limit", 200).clamp(0, 10_000) as usize;
    let usage = usage_history(&events, limit.max(1));
    let storage_usage_bytes = if matches!(
        path,
        "/api/workflow/resources" | "/api/workflow/operator/dashboard"
    ) {
        configured_storage_usage_bytes()
    } else {
        0
    };
    let mut resources = resource_value(&runs, &lanes, &usage, &events, storage_usage_bytes);
    resources["services"] = resource_service_value(&services);
    match path {
        "/api/workflow/process-table" | "/api/workflow/blocked-runs" => {
            process_table_effect(request, runs, services, events, service_event_rows)
        }
        "/api/workflow/catalog/ops" => json_effect(
            StatusCode::OK,
            json!([
                {
                    "op": "start",
                    "label": "Start",
                    "description": "Entry point for workflow execution.",
                    "input_schema": {},
                    "output_schema": {"type": "object"},
                    "config_schema": {"type": "object"},
                },
                {
                    "op": "llm_call",
                    "label": "LLM Call",
                    "description": "Calls an LLM and returns structured output.",
                    "input_schema": {
                        "type": "object",
                        "properties": {"prompt": {"type": "string"}},
                        "required": ["prompt"],
                    },
                    "output_schema": {
                        "type": "object",
                        "properties": {"answer": {"type": "string"}},
                        "required": ["answer"],
                    },
                    "config_schema": {
                        "type": "object",
                        "properties": {
                            "model": {"type": "string"},
                            "temperature": {"type": "number"},
                        },
                    },
                },
            ]),
        ),
        // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#operational_effect; python=kogwistar/server/chat_service.py#ChatRunService.resource_snapshot; fixture=contracts/golden/workflow-resources-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/workflow_monitoring.rs#sqlite_resources_route_matches_python_contract_and_requires_scope_capabilities; python_test=tests/server/test_chat_server_api_runtime_workflow.py#test_runtime_resource_snapshot_reports_pressure
        "/api/workflow/resources" => json_effect(StatusCode::OK, resources),
        // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#operational_effect; python=kogwistar/server/chat_service.py#ChatRunService.budget_snapshot; fixture=contracts/golden/workflow-budget-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/sqlite_visibility_acl.rs#sqlite_visibility_and_capabilities_enforce_claims_across_rest_and_mcp; python_test=tests/server/test_capability_kernel_contract.py#test_workflow_budget_route_matches_contract_and_requires_security_scope
        "/api/workflow/budget" => json_effect(
            StatusCode::OK,
            json!({
                "cost_ledger": resources["cost_ledger"],
                "budget_model": resources["budget_model"],
            }),
        ),
        "/api/workflow/budget/history" => json_effect(
            StatusCode::OK,
            json!({"cost_ledger": resources["cost_ledger"], "events": usage}),
        ),
        "/api/workflow/scheduler/timeline" => {
            let run_id = query_string(&request.path_and_query, "run_id");
            let mut timeline = events
                .iter()
                .filter(|event| run_id.as_ref().is_none_or(|id| id == &event.run_id))
                .cloned()
                .map(server_run_event_value)
                .collect::<Vec<_>>();
            let keep_from = timeline.len().saturating_sub(limit);
            timeline.drain(0..keep_from);
            json_effect(
                StatusCode::OK,
                json!({"run_id": run_id, "events": timeline}),
            )
        }
        "/api/workflow/dead-letters" => json_effect(
            StatusCode::OK,
            json!({
                "runs": lanes.iter()
                    .filter(|lane| lane.status == "dead-letter")
                    .take(limit)
                    .map(lane_progress_value)
                    .collect::<Vec<_>>(),
                "limit": limit,
            }),
        ),
        // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#operational_effect; python=kogwistar/server/runtime_api.py#create_runtime_router.get_lane_message_progress; python_service=kogwistar/server/chat_service.py#ChatRunService.lane_message_progress; fixture=contracts/golden/workflow-lane-progress-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/sqlite_run_service.rs#sqlite_run_service_handles_get_events_and_cancel; python_test=tests/server/test_chat_server_api_workflow_design.py#test_workflow_lane_progress_matches_shared_contract
        "/api/workflow/lane/progress" => {
            let run_id = query_string(&request.path_and_query, "run_id");
            let conversation_id = query_string(&request.path_and_query, "conversation_id");
            let mut items = events
                .iter()
                .filter(|event| run_id.as_ref().is_some_and(|id| id == &event.run_id))
                .map(|event| {
                    let mut value = server_run_event_value(event.clone());
                    if let Some(object) = value.as_object_mut() {
                        object.insert("event_type".to_owned(), json!(event.event_type));
                    }
                    value
                })
                .collect::<Vec<_>>();
            if conversation_id.is_some() {
                items.extend(
                    lanes
                        .iter()
                        .filter(|lane| {
                            run_id
                                .as_ref()
                                .is_none_or(|id| lane.run_id.as_ref() == Some(id))
                                && conversation_id
                                    .as_ref()
                                    .is_none_or(|id| &lane.conversation_id == id)
                        })
                        .map(lane_progress_value),
                );
            }
            items.truncate(limit);
            json_effect(
                StatusCode::OK,
                json!({"total": items.len(), "items": items}),
            )
        }
        "/api/workflow/operator/dashboard" => {
            let process_table_response = process_table_effect(
                request,
                runs.clone(),
                services.clone(),
                events.clone(),
                service_event_rows.clone(),
            );
            let process_table_payload =
                serde_json::from_slice::<Value>(&process_table_response.body)
                    .unwrap_or_else(|_| json!({}));
            let process_table = process_table_payload["processes"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            let blocked_runs = process_table
                .iter()
                .filter(|process| {
                    matches!(
                        process["status"].as_str(),
                        Some("blocked" | "waiting" | "suspended" | "cancelling")
                    )
                })
                .take(limit)
                .cloned()
                .collect::<Vec<_>>();
            let blocked_flow_nodes = blocked_runs
                .iter()
                .map(|process| {
                    json!({
                        "id": process["process_id"],
                        "kind": process["process_kind"],
                        "status": process["status"],
                        "workflow_id": process["workflow_id"],
                        "conversation_id": process["conversation_id"],
                    })
                })
                .collect::<Vec<_>>();
            let blocked_count = blocked_flow_nodes.len();
            let dead_letters = lanes
                .iter()
                .filter(|lane| lane.status == "dead-letter")
                .take(limit)
                .map(lane_progress_value)
                .collect::<Vec<_>>();
            let message_queue = message_queue_snapshot_value(&lanes);
            json_effect(
                StatusCode::OK,
                json!({
                    "process_table": process_table,
                    "operator_inbox": [],
                    "blocked_runs": blocked_runs,
                    "blocked_flow_graph": {"nodes": blocked_flow_nodes, "edges": [], "blocked_count": blocked_count},
                    "message_queue": message_queue,
                    "dead_letters": {"runs": dead_letters, "limit": limit},
                    "capabilities": {},
                    "resources": resources,
                }),
            )
        }
        _ => unreachable!("unsupported operational path"),
    }
}

fn operator_dashboard_with_inbox(
    mut dashboard: ApiEffectResponse,
    messages: Vec<Value>,
) -> ApiEffectResponse {
    let Ok(mut value) = serde_json::from_slice::<Value>(&dashboard.body) else {
        return dashboard;
    };
    let Some(object) = value.as_object_mut() else {
        return dashboard;
    };
    object.insert("operator_inbox".to_owned(), json!(messages));
    dashboard.body = serde_json::to_vec(&value).expect("JSON value always serializes");
    dashboard
}

fn operator_dashboard_with_capabilities(
    mut dashboard: ApiEffectResponse,
    capabilities: Value,
) -> ApiEffectResponse {
    let Ok(mut value) = serde_json::from_slice::<Value>(&dashboard.body) else {
        return dashboard;
    };
    let Some(object) = value.as_object_mut() else {
        return dashboard;
    };
    object.insert("capabilities".to_owned(), capabilities);
    dashboard.body = serde_json::to_vec(&value).expect("JSON value always serializes");
    dashboard
}

fn runtime_run_route(path_and_query: &str) -> Option<(String, Vec<String>)> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    for prefix in ["/api/runs/", "/api/workflow/runs/"] {
        if let Some(rest) = path.strip_prefix(prefix) {
            let segments = rest.split('/').collect::<Vec<_>>();
            if let Some((run_id, tail)) = segments.split_first()
                && !run_id.is_empty()
            {
                let run_id = percent_encoding::percent_decode_str(run_id)
                    .decode_utf8()
                    .ok()?
                    .into_owned();
                return Some((
                    run_id,
                    tail.iter().map(|value| (*value).to_owned()).collect(),
                ));
            }
        }
    }
    None
}

// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#runtime_run_namespace; python=kogwistar/server/chat_api.py#create_chat_router.get_run_steps; fixture=contracts/golden/workflow-step-inspection-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/workflow_run_access.rs#in_memory_run_steps_route_matches_shared_python_projection; python_test=tests/server/test_chat_server_api_run_inspection.py#test_run_steps_matches_shared_rust_projection_fixture
fn runtime_run_namespace(path_and_query: &str) -> Option<&'static str> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    if path.starts_with("/api/workflow/runs/")
        || runtime_run_route(path).is_some_and(|(_, tail)| {
            matches!(
                tail.first().map(String::as_str),
                Some(
                    "steps" | "checkpoints" | "evidence" | "replay" | "resume-contract" | "resume"
                )
            )
        })
    {
        Some("workflow")
    } else if path.starts_with("/api/runs/") {
        Some("conversation")
    } else {
        None
    }
}

fn dead_letter_replay_run_id(path_and_query: &str) -> Option<String> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    let rest = path.strip_prefix("/api/workflow/dead-letters/")?;
    let run_id = rest.strip_suffix("/replay")?;
    (!run_id.is_empty() && !run_id.contains('/')).then(|| run_id.to_owned())
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ServiceRoute {
    Get,
    Events,
    Repair,
}

fn service_route(path_and_query: &str) -> Option<(String, ServiceRoute)> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    let rest = path.strip_prefix("/api/workflow/services/")?;
    let mut segments = rest.split('/');
    let service_id = segments.next()?;
    if service_id.is_empty() {
        return None;
    }
    let route = match segments.collect::<Vec<_>>().as_slice() {
        [] => ServiceRoute::Get,
        ["events"] => ServiceRoute::Events,
        ["repair"] => ServiceRoute::Repair,
        _ => return None,
    };
    Some((service_id.to_owned(), route))
}

fn service_repair_route(path_and_query: &str) -> Option<Option<String>> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    if path == "/api/workflow/services/repair" {
        return Some(None);
    }
    let (service_id, route) = service_route(path_and_query)?;
    (route == ServiceRoute::Repair).then_some(Some(service_id))
}

fn service_enabled_route(path_and_query: &str) -> Option<(String, bool)> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    let rest = path.strip_prefix("/api/workflow/services/")?;
    let (service_id, action) = rest.split_once('/')?;
    if service_id.is_empty() || action.contains('/') {
        return None;
    }
    match action {
        "enable" => Some((service_id.to_owned(), true)),
        "disable" => Some((service_id.to_owned(), false)),
        _ => None,
    }
}

fn latest_service_definition(
    events: impl IntoIterator<Item = (i64, String, String, String, String)>,
    service_id: &str,
) -> Option<Value> {
    let mut current = BTreeMap::<String, (i64, Value)>::new();
    for (seq, entity_kind, entity_id, op, payload_json) in events {
        if entity_kind != "node" {
            continue;
        }
        match op.to_ascii_uppercase().as_str() {
            "DELETE" | "TOMBSTONE" | "REMOVE" => {
                current.remove(&entity_id);
                continue;
            }
            "ADD" | "REPLACE" | "UPSERT" => {}
            _ => continue,
        }
        let Ok(payload) = serde_json::from_str::<Value>(&payload_json) else {
            continue;
        };
        if payload.is_object() {
            current.insert(entity_id, (seq, payload));
        }
    }
    current
        .into_values()
        .filter(|(_, payload)| {
            payload["metadata"]["entity_type"].as_str() == Some("service_definition")
                && payload["metadata"]["service_id"].as_str() == Some(service_id)
        })
        .max_by_key(|(seq, payload)| {
            (
                payload["metadata"]["updated_at_ms"]
                    .as_i64()
                    .or_else(|| payload["properties"]["updated_at_ms"].as_i64())
                    .unwrap_or_default(),
                *seq,
            )
        })
        .map(|(_, payload)| payload)
}

fn service_enabled_nodes(
    mut definition: Value,
    service_id: &str,
    enabled: bool,
    timestamp: u64,
) -> Result<(String, Value, String, Value), String> {
    let definition_id = format!(
        "service_def:{service_id}:{timestamp}:{}",
        uuid::Uuid::new_v4().simple()
    );
    let definition_object = definition
        .as_object_mut()
        .ok_or_else(|| "service definition must be an object".to_owned())?;
    definition_object.insert("id".to_owned(), json!(definition_id));
    let metadata = definition_object
        .get_mut("metadata")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| "service definition metadata must be an object".to_owned())?;
    metadata.insert("enabled".to_owned(), json!(enabled));
    metadata.insert("updated_at_ms".to_owned(), json!(timestamp));
    let properties = definition_object
        .get_mut("properties")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| "service definition properties must be an object".to_owned())?;
    properties.insert("enabled".to_owned(), json!(enabled));
    properties.insert("updated_at_ms".to_owned(), json!(timestamp));

    let event_type = if enabled {
        "service.enabled"
    } else {
        "service.stopped"
    };
    let event_id = format!(
        "service_evt:{service_id}:{timestamp}:{}",
        uuid::Uuid::new_v4().simple()
    );
    let event = json!({
        "id": event_id,
        "label": format!("service_event:{event_type}"),
        "type": "entity",
        "summary": format!("Service event {event_type} for {service_id}"),
        "mentions": [{"spans": [{
            "collection_page_url": format!("workflow/_wf:{service_id}"),
            "context_after": "",
            "context_before": "",
            "doc_id": format!("_wf:{service_id}"),
            "document_page_url": format!("workflow/_wf:{service_id}"),
            "end_char": 1,
            "excerpt": "",
            "page_number": 1,
            "source_cluster_id": Value::Null,
            "start_char": 0,
        }]}],
        "properties": {
            "payload_json": json!({"enabled": enabled}).to_string(),
            "enabled": enabled,
        },
        "metadata": {
            "entity_type": "service_event",
            "artifact_kind": "service_event",
            "service_id": service_id,
            "service_event_type": event_type,
            "ts_ms": timestamp,
            "in_conversation_chain": false,
            "lifecycle_status": "active",
            "redirect_to_id": Value::Null,
        },
    });
    Ok((definition_id, definition, event_id, event))
}

fn service_event_node(
    service_id: &str,
    event_type: &str,
    payload: &Value,
    timestamp: u64,
) -> (String, Value) {
    let event_id = format!(
        "service_evt:{service_id}:{timestamp}:{}",
        uuid::Uuid::new_v4().simple()
    );
    (
        event_id.clone(),
        json!({
            "id": event_id,
            "label": format!("service_event:{event_type}"),
            "type": "entity",
            "summary": format!("Service event {event_type} for {service_id}"),
            "mentions": [{"spans": [{
                "collection_page_url": format!("workflow/_wf:{service_id}"),
                "context_after": "",
                "context_before": "",
                "doc_id": format!("_wf:{service_id}"),
                "document_page_url": format!("workflow/_wf:{service_id}"),
                "end_char": 1,
                "excerpt": "",
                "page_number": 1,
                "source_cluster_id": Value::Null,
                "start_char": 0,
            }]}],
            "properties": {"payload_json": payload.to_string()},
            "metadata": {
                "entity_type": "service_event",
                "artifact_kind": "service_event",
                "service_id": service_id,
                "service_event_type": event_type,
                "ts_ms": timestamp,
                "in_conversation_chain": false,
                "lifecycle_status": "active",
                "redirect_to_id": Value::Null,
            },
        }),
    )
}

#[derive(Clone, Debug, Deserialize)]
struct ServiceDeclareInput {
    service_id: String,
    #[serde(default = "default_service_kind")]
    service_kind: String,
    #[serde(default = "default_service_target_kind")]
    target_kind: String,
    target_ref: String,
    #[serde(default)]
    target_config: serde_json::Map<String, Value>,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default)]
    autostart: bool,
    #[serde(default)]
    restart_policy: serde_json::Map<String, Value>,
    #[serde(default = "default_heartbeat_ttl_ms")]
    heartbeat_ttl_ms: i64,
    #[serde(default)]
    trigger_specs: Vec<Value>,
}

fn default_service_kind() -> String {
    "daemon".to_owned()
}

fn default_service_target_kind() -> String {
    "workflow".to_owned()
}

fn default_heartbeat_ttl_ms() -> i64 {
    60_000
}

#[derive(Clone, Debug, Deserialize)]
struct ServiceTriggerInput {
    trigger_type: String,
    #[serde(default)]
    payload: serde_json::Map<String, Value>,
}

fn service_trigger_route(path_and_query: &str) -> Option<String> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    let rest = path.strip_prefix("/api/workflow/services/")?;
    let (service_id, action) = rest.split_once('/')?;
    (!service_id.is_empty() && action == "trigger").then(|| service_id.to_owned())
}

fn validate_service_trigger(input: &mut ServiceTriggerInput) -> Result<(), &'static str> {
    input.trigger_type = input.trigger_type.trim().to_ascii_lowercase();
    if matches!(
        input.trigger_type.as_str(),
        "schedule"
            | "message arrival"
            | "graph change"
            | "external event"
            | "autostart"
            | "restart"
    ) {
        Ok(())
    } else {
        Err("unsupported trigger_type")
    }
}

fn service_definition_runtime(definition: &Value) -> Result<(String, Value), &'static str> {
    let properties = definition
        .get("properties")
        .and_then(Value::as_object)
        .ok_or("service definition properties must be an object")?;
    let target_kind = properties
        .get("target_kind")
        .and_then(Value::as_str)
        .unwrap_or("workflow")
        .to_owned();
    let target_config = properties
        .get("target_config_json")
        .and_then(Value::as_str)
        .and_then(|value| serde_json::from_str::<Value>(value).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}));
    Ok((target_kind, target_config))
}

fn service_trigger_is_suppressed(
    definition: &Value,
    projection: &Value,
    trigger_type: &str,
    timestamp_ms: u64,
) -> bool {
    let properties = &definition["properties"];
    if properties["enabled"].as_bool() == Some(false) {
        return true;
    }
    let trigger_specs = properties["trigger_specs_json"]
        .as_str()
        .and_then(|raw| serde_json::from_str::<Vec<Value>>(raw).ok())
        .unwrap_or_default();
    let matching = trigger_specs.into_iter().find(|spec| {
        spec["type"]
            .as_str()
            .is_some_and(|value| value.trim().eq_ignore_ascii_case(trigger_type))
    });
    let Some(spec) = matching else {
        return false;
    };
    if spec["enabled"].as_bool() == Some(false) {
        return true;
    }
    let cooldown_ms = spec["cooldown_ms"].as_u64().unwrap_or_default();
    let debounce_ms = spec["debounce_ms"].as_u64().unwrap_or_default();
    let not_before_ms = cooldown_ms.max(debounce_ms);
    let last_triggered_at_ms = projection["last_triggered_at_ms"]
        .as_u64()
        .unwrap_or_default();
    not_before_ms > 0
        && last_triggered_at_ms > 0
        && timestamp_ms.saturating_sub(last_triggered_at_ms) < not_before_ms
}

fn validate_service_declare(input: &mut ServiceDeclareInput) -> Result<(), &'static str> {
    input.service_id = input.service_id.trim().to_owned();
    input.service_kind = input.service_kind.trim().to_owned();
    input.target_kind = input.target_kind.trim().to_owned();
    input.target_ref = input.target_ref.trim().to_owned();
    if input.service_id.is_empty()
        || input.service_kind.is_empty()
        || input.target_kind.is_empty()
        || input.target_ref.is_empty()
    {
        return Err("service_id, service_kind, target_kind, and target_ref are required");
    }
    input.heartbeat_ttl_ms = input.heartbeat_ttl_ms.max(1);
    for spec in &input.trigger_specs {
        let Some(kind) = spec.get("type").and_then(Value::as_str) else {
            return Err("trigger_specs[].type is required");
        };
        if kind.trim().is_empty() {
            return Err("trigger_specs[].type is required");
        }
    }
    Ok(())
}

fn service_definition_node(input: &ServiceDeclareInput, timestamp: u64) -> (String, Value) {
    let service_id = &input.service_id;
    let entity_id = format!(
        "service_def:{service_id}:{timestamp}:{}",
        uuid::Uuid::new_v4().simple()
    );
    (
        entity_id.clone(),
        json!({
            "id": entity_id,
            "label": format!("service_definition:{service_id}"),
            "type": "entity",
            "summary": format!("Service definition {service_id}"),
            "mentions": [{"spans": [{
                "collection_page_url": format!("workflow/_wf:{service_id}"),
                "context_after": "",
                "context_before": "",
                "doc_id": format!("_wf:{service_id}"),
                "document_page_url": format!("workflow/_wf:{service_id}"),
                "end_char": 1,
                "excerpt": "",
                "page_number": 1,
                "source_cluster_id": Value::Null,
                "start_char": 0,
            }]}],
            "properties": {
                "service_id": service_id,
                "service_kind": input.service_kind,
                "target_kind": input.target_kind,
                "target_ref": input.target_ref,
                "target_config_json": Value::Object(input.target_config.clone()).to_string(),
                "enabled": input.enabled,
                "autostart": input.autostart,
                "restart_policy_json": Value::Object(input.restart_policy.clone()).to_string(),
                "heartbeat_ttl_ms": input.heartbeat_ttl_ms,
                "trigger_specs_json": Value::Array(input.trigger_specs.clone()).to_string(),
                "security_scope": "workflow",
                "storage_namespace": "workflow",
                "execution_namespace": "workflow",
                "created_at_ms": timestamp,
                "updated_at_ms": timestamp,
            },
            "metadata": {
                "entity_type": "service_definition",
                "artifact_kind": "service_definition",
                "service_id": service_id,
                "service_kind": input.service_kind,
                "target_kind": input.target_kind,
                "target_ref": input.target_ref,
                "enabled": input.enabled,
                "updated_at_ms": timestamp,
                "created_at_ms": timestamp,
                "in_conversation_chain": false,
                "lifecycle_status": "active",
                "redirect_to_id": Value::Null,
            },
        }),
    )
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#service_event_values; python=kogwistar/server/service_daemon.py#ServiceSupervisor.list_service_events; fixture=contracts/golden/workflow-service-events-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/sqlite_service_events.rs#sqlite_service_events_fold_authoritative_history_for_rest_and_mcp; python_test=tests/server/test_service_daemon_model.py#test_service_runtime_api_round_trip
fn service_event_values(
    events: impl IntoIterator<Item = (i64, String, String, String, String)>,
    service_id: &str,
    limit: usize,
) -> Vec<Value> {
    let mut current = BTreeMap::<String, (i64, Value)>::new();
    for (seq, entity_kind, entity_id, op, payload_json) in events {
        if entity_kind != "node" {
            continue;
        }
        match op.to_ascii_uppercase().as_str() {
            "DELETE" | "TOMBSTONE" | "REMOVE" => {
                current.remove(&entity_id);
                continue;
            }
            "ADD" | "REPLACE" | "UPSERT" => {}
            _ => continue,
        }
        let Ok(payload) = serde_json::from_str::<Value>(&payload_json) else {
            continue;
        };
        if !payload.is_object() {
            continue;
        }
        current.insert(entity_id, (seq, payload));
    }

    let mut values = current
        .into_iter()
        .filter_map(|(entity_id, (seq, payload))| {
            let metadata = payload.get("metadata")?.as_object()?;
            if metadata.get("entity_type").and_then(Value::as_str) != Some("service_event")
                || metadata.get("service_id").and_then(Value::as_str) != Some(service_id)
            {
                return None;
            }
            let event_type = metadata
                .get("service_event_type")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let ts_ms = metadata
                .get("ts_ms")
                .and_then(Value::as_i64)
                .unwrap_or_default();
            let properties = payload.get("properties").and_then(Value::as_object);
            let event_payload = properties
                .and_then(|value| value.get("payload_json"))
                .and_then(Value::as_str)
                .and_then(|value| serde_json::from_str::<Value>(value).ok())
                .filter(Value::is_object)
                .unwrap_or_else(|| json!({}));
            let event_id = payload
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or(&entity_id)
                .to_owned();
            Some((
                ts_ms,
                seq,
                json!({
                    "event_id": event_id,
                    "service_id": service_id,
                    "event_type": event_type,
                    "ts_ms": ts_ms,
                    "payload": event_payload,
                }),
            ))
        })
        .collect::<Vec<_>>();
    values.sort_by_key(|left| (left.0, left.1));
    values.truncate(limit);
    values.into_iter().map(|(_, _, value)| value).collect()
}

fn service_projection_values(
    events: impl IntoIterator<Item = (i64, String, String, String, String)>,
) -> Result<BTreeMap<String, (i64, Value)>, String> {
    let mut current = BTreeMap::<String, (i64, Value)>::new();
    let mut latest_seq = 0_i64;
    for (seq, entity_kind, entity_id, op, payload_json) in events {
        latest_seq = latest_seq.max(seq);
        if entity_kind != "node" {
            continue;
        }
        match op.to_ascii_uppercase().as_str() {
            "DELETE" | "TOMBSTONE" | "REMOVE" => {
                current.remove(&entity_id);
                continue;
            }
            "ADD" | "REPLACE" | "UPSERT" => {}
            _ => continue,
        }
        let Ok(payload) = serde_json::from_str::<Value>(&payload_json) else {
            continue;
        };
        if payload.is_object() {
            current.insert(entity_id, (seq, payload));
        }
    }

    let mut definitions = BTreeMap::<String, (i64, i64, Value)>::new();
    let mut service_events = BTreeMap::<String, Vec<(i64, Value)>>::new();
    for (_entity_id, (seq, payload)) in current {
        let Some(metadata) = payload.get("metadata").and_then(Value::as_object) else {
            continue;
        };
        let Some(service_id) = metadata.get("service_id").and_then(Value::as_str) else {
            continue;
        };
        match metadata.get("entity_type").and_then(Value::as_str) {
            Some("service_definition") => {
                let updated_at_ms = metadata
                    .get("updated_at_ms")
                    .and_then(Value::as_i64)
                    .unwrap_or_default();
                let replace =
                    definitions
                        .get(service_id)
                        .is_none_or(|(current_updated, current_seq, _)| {
                            (updated_at_ms, seq) > (*current_updated, *current_seq)
                        });
                if replace {
                    definitions.insert(service_id.to_owned(), (updated_at_ms, seq, payload));
                }
            }
            Some("service_event") => service_events
                .entry(service_id.to_owned())
                .or_default()
                .push((seq, payload)),
            _ => {}
        }
    }

    let mut projections = BTreeMap::new();
    for (service_id, (_updated_at_ms, _definition_seq, definition)) in definitions {
        let metadata = definition["metadata"]
            .as_object()
            .ok_or_else(|| "service definition metadata must be an object".to_owned())?;
        let properties = definition["properties"]
            .as_object()
            .ok_or_else(|| "service definition properties must be an object".to_owned())?;
        let json_property = |name: &str, fallback: Value| {
            properties
                .get(name)
                .and_then(Value::as_str)
                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                .unwrap_or(fallback)
        };
        let enabled = properties
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let created_at_ms = properties
            .get("created_at_ms")
            .and_then(Value::as_i64)
            .or_else(|| metadata.get("created_at_ms").and_then(Value::as_i64))
            .unwrap_or_default();
        let updated_at_ms = properties
            .get("updated_at_ms")
            .and_then(Value::as_i64)
            .or_else(|| metadata.get("updated_at_ms").and_then(Value::as_i64))
            .unwrap_or(created_at_ms);
        let mut projection = json!({
            "service_id": service_id,
            "service_kind": properties.get("service_kind").and_then(Value::as_str).unwrap_or("service"),
            "target_kind": properties.get("target_kind").and_then(Value::as_str).unwrap_or("workflow"),
            "target_ref": properties.get("target_ref").and_then(Value::as_str).unwrap_or_default(),
            "enabled": enabled,
            "autostart": properties.get("autostart").and_then(Value::as_bool).unwrap_or(false),
            "storage_namespace": properties.get("storage_namespace").and_then(Value::as_str).unwrap_or("workflow"),
            "execution_namespace": properties.get("execution_namespace").and_then(Value::as_str).unwrap_or("workflow"),
            "security_scope": properties.get("security_scope").and_then(Value::as_str).unwrap_or("workflow"),
            "lifecycle_status": if enabled { "degraded" } else { "stopped" },
            "health_status": if enabled { "degraded" } else { "stopped" },
            "last_heartbeat_ms": Value::Null,
            "restart_count": 0,
            "current_child_run_id": Value::Null,
            "current_child_status": Value::Null,
            "current_child_started_at_ms": Value::Null,
            "last_handled_child_run_id": Value::Null,
            "last_trigger_type": Value::Null,
            "last_triggered_at_ms": Value::Null,
            "heartbeat_ttl_ms": properties.get("heartbeat_ttl_ms").and_then(Value::as_i64).unwrap_or(60_000).max(1),
            "restart_policy": json_property("restart_policy_json", json!({})),
            "trigger_specs": json_property("trigger_specs_json", json!([])),
            "last_message_seen_ms": 0,
            "last_graph_event_seq": 0,
            "next_due_at_ms": Value::Null,
            "restart_not_before_ms": Value::Null,
            "created_at_ms": created_at_ms,
            "updated_at_ms": updated_at_ms,
        });
        let mut history = service_events.remove(&service_id).unwrap_or_default();
        history.sort_by_key(|(seq, _)| *seq);
        for (seq, event) in history {
            let metadata = &event["metadata"];
            let event_type = metadata["service_event_type"].as_str().unwrap_or_default();
            let ts_ms = metadata["ts_ms"].as_i64().unwrap_or_default();
            let payload = event["properties"]["payload_json"]
                .as_str()
                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                .unwrap_or_else(|| json!({}));
            projection["updated_at_ms"] = json!(
                projection["updated_at_ms"]
                    .as_i64()
                    .unwrap_or_default()
                    .max(ts_ms)
            );
            match event_type {
                "service.heartbeat" => projection["last_heartbeat_ms"] = json!(ts_ms),
                "service.enabled" => {
                    projection["enabled"] = json!(payload["enabled"].as_bool().unwrap_or(true));
                }
                "service.triggered" => {
                    projection["last_trigger_type"] = payload["trigger_type"].clone();
                    projection["last_triggered_at_ms"] = json!(ts_ms);
                    projection["lifecycle_status"] = json!("starting");
                }
                "service.starting" => {
                    projection["lifecycle_status"] = json!("starting");
                    projection["health_status"] = json!("healthy");
                }
                "service.healthy" => {
                    projection["lifecycle_status"] = json!("healthy");
                    projection["health_status"] =
                        json!(payload["health_status"].as_str().unwrap_or("healthy"));
                }
                "service.degraded" => {
                    projection["lifecycle_status"] = json!("degraded");
                    projection["health_status"] =
                        json!(payload["health_status"].as_str().unwrap_or("degraded"));
                }
                "service.run_spawned" => {
                    projection["current_child_run_id"] = payload["run_id"].clone();
                    projection["current_child_started_at_ms"] = json!(ts_ms);
                    projection["current_child_status"] = json!("queued");
                    projection["lifecycle_status"] = json!("starting");
                }
                "service.restarting" => {
                    projection["lifecycle_status"] = json!("restarting");
                    projection["health_status"] = json!("degraded");
                    projection["restart_not_before_ms"] = payload["restart_not_before_ms"].clone();
                    projection["restart_count"] =
                        json!(payload["restart_count"].as_i64().unwrap_or_else(|| {
                            projection["restart_count"].as_i64().unwrap_or_default()
                        }));
                }
                "service.stopped" => {
                    let still_enabled = payload["enabled"]
                        .as_bool()
                        .unwrap_or_else(|| projection["enabled"].as_bool().unwrap_or(false));
                    projection["enabled"] = json!(still_enabled);
                    if !still_enabled {
                        projection["lifecycle_status"] = json!("stopped");
                        projection["health_status"] = json!("stopped");
                    }
                }
                "service.run_failed" => {
                    projection["current_child_status"] = payload["status"].clone();
                    projection["last_handled_child_run_id"] = payload["run_id"].clone();
                }
                _ => {}
            }
            let _ = seq;
        }
        projections.insert(service_id, (latest_seq, projection));
    }
    Ok(projections)
}

// PYTHON_REFERENCE_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#service_projection_from_history; python=kogwistar/server/service_daemon.py#ServiceSupervisor.get_service+ServiceSupervisor._rebuild_projection; fixture=contracts/golden/workflow-service-get-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/sqlite_service_events.rs#sqlite_service_get_rebuilds_missing_projection_from_history; python_test=tests/server/test_service_daemon_model.py#test_service_get_rebuilds_missing_projection_from_history; note=canonical raw history rebuilds the disposable serving projection when missing.
fn service_projection_from_history(
    events: impl IntoIterator<Item = (i64, String, String, String, String)>,
    service_id: &str,
) -> Result<Option<(i64, Value)>, String> {
    Ok(service_projection_values(events)?.remove(service_id))
}

fn service_projection_write(last_seq: i64, projection: &Value) -> NamedProjectionWrite {
    NamedProjectionWrite {
        payload: projection.as_object().cloned().unwrap_or_default(),
        last_authoritative_seq: last_seq,
        last_materialized_seq: last_seq,
        projection_schema_version: 1,
        materialization_status: "ready".to_owned(),
    }
}

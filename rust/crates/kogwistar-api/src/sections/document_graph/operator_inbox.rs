fn operational_path(path_and_query: &str) -> Option<&str> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    matches!(
        path,
        "/api/workflow/operator/dashboard"
            | "/api/workflow/operator/inbox"
            | "/api/workflow/process-table"
            | "/api/workflow/blocked-runs"
            | "/api/workflow/lane/progress"
            | "/api/workflow/resources"
            | "/api/workflow/budget"
            | "/api/workflow/budget/history"
            | "/api/workflow/scheduler/timeline"
            | "/api/workflow/dead-letters"
            | "/api/workflow/catalog/ops"
    )
    .then_some(path)
}

// PYTHON_PARITY_NOTE_V1: Preserve Python list-slice limit semantics, including zero/negative limits, after graph ACL filtering; rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#operator_inbox_effect; python=kogwistar/server/chat_service.py#ChatRunService.list_operator_inbox; fixture=contracts/golden/workflow-operator-inbox-limit-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/mcp_run_observability.rs#operator_inbox_filters_graph_visibility_and_security_scope_before_limit; python_test=tests/mcp/test_chat_mcp_workflow_runtime_design.py#test_chat_run_service_operator_inbox_respects_security_scope
fn operator_inbox_effect(
    request: &ApiEffectRequest,
    lanes: &[ProjectedLaneMessage],
    visible_nodes: &[GraphRecord],
) -> ApiEffectResponse {
    let query_value = |name: &str| {
        let query = request
            .path_and_query
            .split_once('?')
            .map(|(_, query)| query)
            .unwrap_or_default();
        url::form_urlencoded::parse(query.as_bytes())
            .find_map(|(key, value)| (key == name && !value.is_empty()).then(|| value.into_owned()))
    };
    let inbox_id = query_value("inbox_id");
    let status = query_value("status");
    let limit = query_integer(&request.path_and_query, "limit", 200).clamp(-10_000, 10_000);
    let scope = security_scope_value(&request.principal);
    let actual_scope = scope["security_scope"]
        .as_str()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let visible = visible_nodes
        .iter()
        .map(|record| (record.id.as_str(), &record.metadata))
        .collect::<std::collections::HashMap<_, _>>();
    let mut messages = Vec::new();
    for lane in lanes {
        if inbox_id
            .as_deref()
            .is_some_and(|value| value != lane.inbox_id)
            || status.as_deref().is_some_and(|value| value != lane.status)
        {
            continue;
        }
        let Some(metadata) = visible.get(lane.message_id.as_str()) else {
            continue;
        };
        let message_scope = metadata
            .get("security_scope")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let normalized_message_scope = message_scope.trim().to_ascii_lowercase();
        let shared = metadata.get("shared_scope").and_then(Value::as_bool) == Some(true)
            || metadata.get("shared_inbox").and_then(Value::as_bool) == Some(true);
        if !shared
            && !normalized_message_scope.is_empty()
            && normalized_message_scope != "*"
            && normalized_message_scope != actual_scope
        {
            continue;
        }
        messages.push(json!({
            "message_id": lane.message_id,
            "inbox_id": lane.inbox_id,
            "conversation_id": lane.conversation_id,
            "recipient_id": lane.recipient_id,
            "sender_id": lane.sender_id,
            "msg_type": lane.msg_type,
            "status": lane.status,
            "seq": lane.seq,
            "conversation_seq": lane.conversation_seq,
            "claimed_by": lane.claimed_by,
            "lease_until": lane.lease_until,
            "retry_count": lane.retry_count,
            "created_at": lane.created_at,
            "available_at": lane.available_at,
            "run_id": lane.run_id,
            "step_id": lane.step_id,
            "correlation_id": lane.correlation_id,
            "message_security_scope": message_scope,
            "visibility": metadata.get("visibility").and_then(Value::as_str).unwrap_or("private"),
            "storage_namespace": scope["storage_namespace"],
            "execution_namespace": scope["execution_namespace"],
            "security_scope": scope["security_scope"],
        }));
    }
    let end = if limit < 0 {
        messages.len().saturating_sub(limit.unsigned_abs() as usize)
    } else {
        messages.len().min(limit as usize)
    };
    messages.truncate(end);
    json_effect(StatusCode::OK, json!({"messages": messages}))
}

fn operator_inbox_authorization_error(
    request: &ApiEffectRequest,
    capabilities: &SharedCapabilityState,
) -> Option<ApiEffectResponse> {
    if !matches!(principal_role(&request.principal).as_str(), "ro" | "rw") {
        return Some(effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_ROLE_FORBIDDEN",
            "Operator inbox reads require a read-capable workflow role",
        ));
    }
    if !principal_strings(&request.principal, "ns")
        .iter()
        .any(|namespace| namespace == "workflow" || namespace == "*")
    {
        return Some(effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_NAMESPACE_FORBIDDEN",
            "Operator inbox reads require workflow namespace",
        ));
    }
    (!capability_allowed(request, capabilities, "project_view", &["project_view"])).then(|| {
        effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_CAPABILITY_FORBIDDEN",
            "Reading operator inbox requires project_view capability",
        )
    })
}

fn lane_progress_value(lane: &ProjectedLaneMessage) -> Value {
    json!({
        "event_type": format!("worker.{}", lane.status),
        "message_id": lane.message_id,
        "conversation_id": lane.conversation_id,
        "inbox_id": lane.inbox_id,
        "recipient_id": lane.recipient_id,
        "sender_id": lane.sender_id,
        "status": lane.status,
        "msg_type": lane.msg_type,
        "seq": lane.seq,
        "conversation_seq": lane.conversation_seq,
        "claimed_by": lane.claimed_by,
        "retry_count": lane.retry_count,
        "run_id": lane.run_id,
        "step_id": lane.step_id,
        "correlation_id": lane.correlation_id,
        "created_at": lane.created_at,
        "available_at": lane.available_at,
    })
}

fn status_counts<'a>(values: impl Iterator<Item = &'a str>) -> serde_json::Map<String, Value> {
    let mut counts = serde_json::Map::new();
    for status in values {
        let count = counts.get(status).and_then(Value::as_u64).unwrap_or(0) + 1;
        counts.insert(status.to_owned(), json!(count));
    }
    counts
}

fn message_queue_snapshot_value(lanes: &[ProjectedLaneMessage]) -> Value {
    let mut by_inbox = serde_json::Map::new();
    for lane in lanes {
        let count = by_inbox
            .get(&lane.inbox_id)
            .and_then(Value::as_u64)
            .unwrap_or(0)
            + 1;
        by_inbox.insert(lane.inbox_id.clone(), json!(count));
    }
    let failed = lanes
        .iter()
        .filter(|lane| lane.status == "failed")
        .take(20)
        .map(|lane| {
            json!({
                "message_id": lane.message_id,
                "inbox_id": lane.inbox_id,
                "conversation_id": lane.conversation_id,
                "correlation_id": lane.correlation_id,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "total": lanes.len(),
        "by_status": status_counts(lanes.iter().map(|lane| lane.status.as_str())),
        "by_inbox": by_inbox,
        "failed": failed,
    })
}

fn usage_history(events: &[ServerRunEvent], limit: usize) -> Vec<Value> {
    let mut values = events
        .iter()
        .filter(|event| event.event_type == "workflow.usage.v1")
        .map(|event| {
            let payload =
                serde_json::from_str::<Value>(&event.payload_json).unwrap_or_else(|_| json!({}));
            json!({
                "workspace_id": "workflow",
                "kind": "usage",
                "amount": payload["usage"]["total_tokens"].as_i64().unwrap_or_else(|| {
                    payload["usage"]["input_tokens"].as_i64().unwrap_or_default()
                        + payload["usage"]["output_tokens"].as_i64().unwrap_or_default()
                }),
                "source": payload["effect_id"],
                "run_id": event.run_id,
                "event_seq": event.seq,
                "created_at_ms": event.created_at_ms,
                "usage": payload["usage"],
            })
        })
        .collect::<Vec<_>>();
    let keep_from = values.len().saturating_sub(limit);
    values.drain(0..keep_from);
    values
}

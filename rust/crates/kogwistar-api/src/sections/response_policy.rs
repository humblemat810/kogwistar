// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-api/src/sections/response_policy.rs; python=kogwistar/server/chat_service.py
const MAX_TRANSIENT_DELTA_PAGE: usize = 65;

fn json_effect(status: StatusCode, value: Value) -> ApiEffectResponse {
    ApiEffectResponse {
        status: status.as_u16(),
        content_type: "application/json".to_owned(),
        body: serde_json::to_vec(&value).expect("JSON value always serializes"),
    }
}

fn syscall_success(version: &str, op: &str, result: Value) -> ApiEffectResponse {
    json_effect(
        StatusCode::OK,
        json!({"version": version, "op": op, "status": "ok", "result": result, "error": null}),
    )
}

fn syscall_step_seq(value: &Value) -> Option<i64> {
    value
        .as_i64()
        .or_else(|| value.as_str().and_then(|raw| raw.trim().parse::<i64>().ok()))
}

fn public_context_snapshot_value(snapshot: ContextSnapshotV1) -> Value {
    let mut payload = serde_json::to_value(snapshot).expect("snapshot serializes");
    payload
        .as_object_mut()
        .expect("typed snapshot serializes as an object")
        .remove("schema_version");
    payload
}

fn public_run_evidence_value(run_id: &str, snapshot: ContextSnapshotV1) -> Value {
    let used_node_ids = snapshot
        .metadata
        .get("used_node_ids")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let digest_raw = snapshot
        .properties
        .get("evidence_pack_digest")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let digest = match digest_raw {
        Value::String(encoded) => serde_json::from_str::<Value>(&encoded)
            .ok()
            .filter(Value::is_object)
            .unwrap_or_else(|| json!({})),
        value if value.is_object() => value,
        _ => json!({}),
    };
    let used_node_count = used_node_ids.len();
    json!({
        "version": "v1",
        "run_id": run_id,
        "conversation_id": snapshot.conversation_id,
        "snapshot_node_id": snapshot.snapshot_node_id,
        "snapshot_metadata": snapshot.metadata,
        "evidence_refs": used_node_ids,
        "source_summary": {
            "used_node_count": used_node_count,
            "evidence_pack_digest": digest,
        },
    })
}

#[cfg(test)]
fn strip_snapshot_implementation_fields(response: &mut ApiEffectResponse) {
    if !(200..300).contains(&response.status) {
        return;
    }
    let Ok(mut payload) = serde_json::from_slice::<Value>(&response.body) else {
        return;
    };
    let Some(object) = payload.as_object_mut() else {
        return;
    };
    object.remove("schema_version");
    object.remove("implementation_authority");
    object.remove("seam_attestation_version");
    object.remove("seam_crossings");
    response.body = serde_json::to_vec(&payload).expect("snapshot response serializes");
}

#[cfg(test)]
fn legacy_receive_message_payload(response: &mut ApiEffectResponse) {
    if !(200..300).contains(&response.status) {
        return;
    }
    let Ok(mut payload) = serde_json::from_slice::<Value>(&response.body) else {
        *response = effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_INVALID_RESPONSE",
            "Transcript service returned an invalid response",
        );
        return;
    };
    if let Some(object) = payload.as_object_mut() {
        object.remove("implementation_authority");
        object.remove("seam_attestation_version");
        object.remove("seam_crossings");
    }
    let Ok(transcript) = serde_json::from_value::<ConversationTranscriptV1>(payload) else {
        *response = effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_INVALID_RESPONSE",
            "Transcript service returned an invalid response",
        );
        return;
    };
    response.body = serde_json::to_vec(&legacy_receive_message_value(transcript))
        .expect("legacy transcript response serializes");
}

fn legacy_receive_message_value(transcript: ConversationTranscriptV1) -> Value {
    let messages = transcript
        .turns
        .into_iter()
        .map(|turn| {
            json!({
                "node_id": turn.node_id,
                "turn_index": turn.turn_index,
                "role": turn.role,
                "content": turn.content,
                "entity_type": turn.entity_type,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "conversation_id": transcript.conversation_id,
        "messages": messages,
    })
}

fn html_effect(body: String) -> ApiEffectResponse {
    ApiEffectResponse {
        status: StatusCode::OK.as_u16(),
        content_type: "text/html; charset=utf-8".to_owned(),
        body: body.into_bytes(),
    }
}

fn html_escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

fn visualization_shell_effect(request: &ApiEffectRequest) -> Option<ApiEffectResponse> {
    if request.method != "GET" {
        return None;
    }
    let path = request.path_and_query.split('?').next()?;
    let template = match path {
        "/viz/cytoscape" => CYTOSCAPE_TEMPLATE,
        "/viz/d3" => D3_TEMPLATE,
        "/viz/go" => GO_TEMPLATE,
        _ => return None,
    };
    let doc_id = query_string(&request.path_and_query, "doc_id").unwrap_or_default();
    let mode = query_string(&request.path_and_query, "mode").unwrap_or_else(|| "reify".to_owned());
    let insertion_method = query_string(&request.path_and_query, "insertion_method");
    if path == "/viz/go" {
        return Some(html_effect(template.to_owned()));
    }
    let doc_html = html_escape(&doc_id);
    let mode_html = html_escape(&mode);
    let insertion_html = html_escape(insertion_method.as_deref().unwrap_or_default());
    let insertion_json = serde_json::to_string(&insertion_method).expect("query value serializes");
    let mut body = template
        .replace("{{ doc_id or '' }}", &doc_html)
        .replace("{{ mode }}", &mode_html)
        .replace("{{ insertion_method or '' }}", &insertion_html)
        .replace("{{ (insertion_method or none) | tojson }}", &insertion_json)
        .replace(
            "{{ insertion_method | tojson if insertion_method is not none else 'null' }}",
            &insertion_json,
        )
        .replace(
            "{% if is_bundle %}&nbsp;|&nbsp;<b>bundle</b>=<code>true</code>{% endif %}",
            "",
        )
        .replace(
            "{{ embedded_data | safe if embedded_data is defined else \"null\" }}",
            "null",
        )
        .replace(
            "{{ bundle_meta | safe if bundle_meta is defined else \"null\" }}",
            "null",
        )
        .replace(
            "{{ bundle_graph_type | safe if bundle_graph_type is defined else \"null\" }}",
            "null",
        )
        .replace(
            "{{ cdc_enabled | safe if cdc_enabled is defined else \"false\" }}",
            "false",
        )
        .replace(
            "{{ cdc_ws_url | safe if cdc_ws_url is defined else \"null\" }}",
            "null",
        );
    // Fail closed if template evolution introduces an unhandled executable
    // expression; never serve raw Jinja into JavaScript.
    if body.contains("{{") || body.contains("{%") {
        return Some(effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_TEMPLATE_DRIFT",
            format!("Unhandled visualization template expression in {path}"),
        ));
    }
    body.shrink_to_fit();
    Some(html_effect(body))
}

fn d3_bundle_html_effect(path_and_query: &str, mut payload: Value) -> ApiEffectResponse {
    let query = path_and_query
        .split_once('?')
        .map(|(_, query)| query)
        .unwrap_or_default();
    let query_value = |name: &str| {
        url::form_urlencoded::parse(query.as_bytes())
            .find_map(|(key, value)| (key == name).then(|| value.into_owned()))
    };
    let doc_id = query_value("doc_id");
    let mode = query_value("mode").unwrap_or_else(|| "reify".to_owned());
    let insertion_method = query_value("insertion_method");
    let graph_type = query_value("graph_type")
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "knowledge".to_owned())
        .to_lowercase();

    if let Some(object) = payload.as_object_mut() {
        for field in [
            "implementation_authority",
            "seam_attestation_version",
            "seam_crossings",
        ] {
            object.remove(field);
        }
    } else {
        return effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_INVALID_RESPONSE",
            "Graph visualization payload must be a JSON object",
        );
    }

    let inline_json = |value: &Value| {
        serde_json::to_string(value)
            .expect("JSON value always serializes")
            .replace('&', "\\u0026")
            .replace('<', "\\u003c")
            .replace('>', "\\u003e")
    };
    let insertion_json = inline_json(&json!(insertion_method));
    let bundle_meta = inline_json(&json!({
        "graph_type": &graph_type,
        "mode": &mode,
        "insertion_method": &insertion_method,
        "doc_id": &doc_id,
    }));
    let bundle_graph_type = inline_json(&json!(&graph_type));
    let mut body = D3_TEMPLATE
        .replace(
            "{{ doc_id or '' }}",
            &html_escape(doc_id.as_deref().unwrap_or_default()),
        )
        .replace("{{ mode }}", &html_escape(&mode))
        .replace(
            "{{ insertion_method or '' }}",
            &html_escape(insertion_method.as_deref().unwrap_or_default()),
        )
        .replace("{{ (insertion_method or none) | tojson }}", &insertion_json)
        .replace(
            "{{ insertion_method | tojson if insertion_method is not none else 'null' }}",
            &insertion_json,
        )
        .replace(
            "{% if is_bundle %}&nbsp;|&nbsp;<b>bundle</b>=<code>true</code>{% endif %}",
            "&nbsp;|&nbsp;<b>bundle</b>=<code>true</code>",
        )
        .replace(
            "{{ embedded_data | safe if embedded_data is defined else \"null\" }}",
            &inline_json(&payload),
        )
        .replace(
            "{{ bundle_meta | safe if bundle_meta is defined else \"null\" }}",
            &bundle_meta,
        )
        .replace(
            "{{ bundle_graph_type | safe if bundle_graph_type is defined else \"null\" }}",
            &bundle_graph_type,
        )
        .replace(
            "{{ cdc_enabled | safe if cdc_enabled is defined else \"false\" }}",
            "false",
        )
        .replace(
            "{{ cdc_ws_url | safe if cdc_ws_url is defined else \"null\" }}",
            "null",
        );
    if body.contains("{{") || body.contains("{%") {
        return effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_TEMPLATE_DRIFT",
            "Unhandled executable expression in D3 bundle template",
        );
    }
    body.shrink_to_fit();
    html_effect(body)
}

fn effect_error(
    status: StatusCode,
    code: &'static str,
    message: impl Into<String>,
) -> ApiEffectResponse {
    json_effect(status, json!({"code": code, "message": message.into()}))
}

fn query_integer(path_and_query: &str, name: &str, default: i64) -> i64 {
    path_and_query
        .split_once('?')
        .map(|(_, query)| query)
        .unwrap_or_default()
        .split('&')
        .find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            (key == name).then(|| value.parse::<i64>().ok()).flatten()
        })
        .unwrap_or(default)
}

fn query_boolean(path_and_query: &str, name: &str, default: bool) -> bool {
    let query = path_and_query
        .split_once('?')
        .map(|(_, query)| query)
        .unwrap_or_default();
    url::form_urlencoded::parse(query.as_bytes())
        .find_map(|(key, value)| (key == name).then(|| value.parse::<bool>().ok()).flatten())
        .unwrap_or(default)
}

fn query_parameter_present(path_and_query: &str, name: &str) -> bool {
    path_and_query
        .split_once('?')
        .map(|(_, query)| query)
        .unwrap_or_default()
        .split('&')
        .filter_map(|pair| pair.split_once('=').map(|(key, _)| key))
        .any(|key| key == name)
}

fn query_string(path_and_query: &str, name: &str) -> Option<String> {
    path_and_query
        .split_once('?')
        .map(|(_, query)| query)
        .unwrap_or_default()
        .split('&')
        .find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            (key == name && !value.is_empty()).then(|| value.to_owned())
        })
}

fn decoded_query_string(path_and_query: &str, name: &str) -> Option<String> {
    let query = path_and_query
        .split_once('?')
        .map(|(_, query)| query)
        .unwrap_or_default();
    url::form_urlencoded::parse(query.as_bytes())
        .find_map(|(key, value)| (key == name && !value.is_empty()).then(|| value.into_owned()))
}

fn tool_audit_query(path_and_query: &str) -> Result<(Option<String>, usize), String> {
    let query = path_and_query
        .split_once('?')
        .map(|(_, query)| query)
        .unwrap_or_default();
    let mut conversation_id = None;
    let mut limit = 200usize;
    for (key, value) in url::form_urlencoded::parse(query.as_bytes()) {
        match key.as_ref() {
            "conversation_id" => conversation_id = Some(value.into_owned()),
            "limit" => {
                limit = value
                    .parse::<usize>()
                    .map_err(|_| "limit must be a non-negative integer".to_owned())?;
            }
            _ => {}
        }
    }
    if conversation_id.as_deref() == Some("") {
        return Err("conversation_id must not be empty".to_owned());
    }
    if limit > 10_000 {
        return Err("limit must be <= 10000".to_owned());
    }
    Ok((conversation_id, limit))
}

fn latest_snapshot_conversation_id(path_and_query: &str) -> Option<String> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    let encoded_id = path
        .strip_prefix("/api/conversations/")?
        .strip_suffix("/snapshots/latest")?;
    let conversation_id = percent_encoding::percent_decode_str(encoded_id)
        .decode_utf8()
        .ok()?
        .into_owned();
    (!conversation_id.is_empty() && !conversation_id.contains('/')).then_some(conversation_id)
}

fn conversation_detail_id(path_and_query: &str) -> Option<String> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    let encoded_id = path.strip_prefix("/api/conversations/")?;
    if encoded_id.contains('/') {
        return None;
    }
    let conversation_id = percent_encoding::percent_decode_str(encoded_id)
        .decode_utf8()
        .ok()?
        .into_owned();
    (!conversation_id.is_empty() && !conversation_id.contains('/')).then_some(conversation_id)
}

fn is_conversation_list_route(path_and_query: &str) -> bool {
    path_and_query.split('?').next() == Some("/api/conversations")
}

fn conversation_transcript_id(path_and_query: &str) -> Option<String> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    let encoded_id = path
        .strip_prefix("/api/conversations/")?
        .strip_suffix("/turns")?;
    let conversation_id = percent_encoding::percent_decode_str(encoded_id)
        .decode_utf8()
        .ok()?
        .into_owned();
    (!conversation_id.is_empty() && !conversation_id.contains('/')).then_some(conversation_id)
}

fn conversation_answer_id(path_and_query: &str) -> Option<String> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    let encoded_id = path
        .strip_prefix("/api/conversations/")?
        .strip_suffix("/turns:answer")?;
    let conversation_id = percent_encoding::percent_decode_str(encoded_id)
        .decode_utf8()
        .ok()?
        .into_owned();
    (!conversation_id.is_empty() && !conversation_id.contains('/')).then_some(conversation_id)
}

fn context_snapshot_query(path_and_query: &str) -> (Option<String>, Option<String>) {
    let mut run_id = None;
    let mut stage = None;
    for (key, value) in url::form_urlencoded::parse(
        path_and_query
            .split_once('?')
            .map(|(_, query)| query)
            .unwrap_or_default()
            .as_bytes(),
    ) {
        match key.as_ref() {
            "run_id" => run_id = Some(value.into_owned()),
            "stage" => stage = Some(value.into_owned()),
            _ => {}
        }
    }
    (run_id, stage)
}

const CAPABILITY_SPECS: &[(&str, &str, &str)] = &[
    ("read_graph", "Read graph state", "read"),
    ("write_graph", "Write graph state", "write"),
    ("send_message", "Send conversation message", "message"),
    ("spawn_process", "Spawn workflow process", "process"),
    ("invoke_tool", "Invoke tool", "tool"),
    ("read_security_scope", "Read security scope", "read"),
    ("project_view", "Project view", "read"),
    ("approve_action", "Approve blocked action", "approve"),
    ("workflow.design.inspect", "Inspect workflow design", "read"),
    ("workflow.design.write", "Mutate workflow design", "write"),
    ("workflow.run.read", "Read workflow run", "read"),
    (
        "workflow.run.write",
        "Create or mutate workflow run",
        "write",
    ),
    ("service.inspect", "Inspect service state", "read"),
    ("service.manage", "Manage service lifecycle", "write"),
    ("service.heartbeat", "Record service heartbeat", "write"),
];

#[derive(Default)]
struct CapabilityState {
    approvals: BTreeMap<(String, String), BTreeSet<String>>,
    revoked: BTreeMap<String, BTreeSet<String>>,
    audit_log: Vec<Value>,
    syscall_audit: Vec<Value>,
}

type SharedCapabilityState = Arc<Mutex<CapabilityState>>;

const SQLITE_UNSUPPORTED_HTTP_ROUTES: &[(&str, &str)] = &[
    ("GET", "/api/search_index_hybrid"),
    ("POST", "/api/add_index_entries"),
    ("POST", "/api/document"),
    ("POST", "/api/graph/upsert"),
    ("POST", "/api/document.upsert_tree"),
    ("GET", "/api/conversations"),
    ("POST", "/api/conversations"),
    ("GET", "/api/workflow/tools/audit"),
    ("GET", "/api/conversations/{conversation_id}"),
    ("GET", "/api/conversations/{conversation_id}/turns"),
    (
        "POST",
        "/api/conversations/{conversation_id}/turns:answer",
    ),
    (
        "GET",
        "/api/conversations/{conversation_id}/snapshots/latest",
    ),
];

fn principal_strings(principal: &Value, name: &str) -> Vec<String> {
    if name == "ns" {
        return match principal.get(name) {
            Some(Value::String(raw)) if raw.is_empty() => Vec::new(),
            Some(Value::String(raw)) => vec![raw.to_lowercase()],
            Some(Value::Array(values)) => values
                .iter()
                .map(|value| match value {
                    Value::String(raw) => raw.to_lowercase(),
                    Value::Bool(raw) => raw.to_string(),
                    Value::Number(raw) => raw.to_string(),
                    Value::Null | Value::Object(_) | Value::Array(_) => {
                        "\0invalid-namespace-claim".to_owned()
                    }
                })
                .collect(),
            Some(Value::Bool(false) | Value::Null) | None => Vec::new(),
            Some(Value::Number(raw)) if raw.as_f64() == Some(0.0) => Vec::new(),
            Some(Value::Object(raw)) if raw.is_empty() => Vec::new(),
            Some(_) => vec!["\0invalid-namespace-claim".to_owned()],
        };
    }
    match principal.get(name) {
        Some(Value::String(raw)) => raw
            .split(',')
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_lowercase)
            .collect(),
        Some(Value::Array(values)) => values
            .iter()
            .filter_map(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_lowercase)
            .collect(),
        _ => Vec::new(),
    }
}

fn principal_group_set(principal: &Value) -> BTreeSet<String> {
    ["groups", "principal_groups"]
        .into_iter()
        .flat_map(|name| principal_strings(principal, name))
        .collect()
}

fn graph_acl_principal_from_claims(
    principal: &Value,
    security_scope: Option<&str>,
) -> GraphAclPrincipal {
    GraphAclPrincipal {
        principal_id: graph_acl_principal_id(principal),
        groups: principal_group_set(principal),
        security_scope: security_scope.map(str::to_owned),
    }
}

fn principal_subject(principal: &Value) -> String {
    ["sub", "user_id", "agent_id", "actor_id"]
        .into_iter()
        .find_map(|name| principal.get(name).and_then(Value::as_str))
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("anonymous")
        .to_ascii_lowercase()
}

fn authenticated_run_owner_id(principal: &Value) -> Option<&str> {
    ["user_id", "sub", "agent_id"]
        .into_iter()
        .find_map(|name| principal.get(name).and_then(Value::as_str))
        .map(str::trim)
        .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("anonymous"))
}

fn graph_acl_principal_id(principal: &Value) -> String {
    ["agent_id", "actor_id", "sub", "user_id"]
        .into_iter()
        .find_map(|name| principal.get(name).and_then(Value::as_str))
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("system")
        .to_lowercase()
}

fn principal_role(principal: &Value) -> String {
    principal
        .get("role")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase)
        .filter(|role| matches!(role.as_str(), "ro" | "rw"))
        .unwrap_or_else(|| "ro".to_owned())
}

fn base_capabilities(principal: &Value) -> BTreeSet<String> {
    let capabilities = principal.get("capabilities");
    let explicit = capabilities
        .filter(|value| match value {
            Value::Null => false,
            Value::Bool(value) => *value,
            Value::Number(value) => value.as_f64().is_some_and(|value| value != 0.0),
            Value::String(value) => !value.is_empty(),
            Value::Array(value) => !value.is_empty(),
            Value::Object(value) => !value.is_empty(),
        })
        .map(|value| ("capabilities", value))
        .or_else(|| principal.get("caps").map(|value| ("caps", value)))
        .or_else(|| capabilities.map(|value| ("capabilities", value)));
    if let Some((field, _)) = explicit {
        let raw_values = match principal.get(field) {
            Some(Value::String(value)) => vec![value.clone()],
            Some(Value::Array(values)) => values
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect(),
            _ => Vec::new(),
        };
        return raw_values
            .into_iter()
            .map(|capability| capability.trim().to_ascii_lowercase())
            .filter(|capability| !capability.is_empty() && capability != "*")
            .collect();
    }
    if principal_role(principal) == "rw" {
        CAPABILITY_SPECS
            .iter()
            .map(|(name, _, _)| (*name).to_owned())
            .collect()
    } else {
        [
            "read_graph",
            "read_security_scope",
            "project_view",
            "workflow.design.inspect",
            "workflow.run.read",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect()
    }
}

fn effective_capabilities(principal: &Value, state: &CapabilityState) -> BTreeSet<String> {
    let subject = principal_subject(principal);
    let mut effective = base_capabilities(principal);
    for ((row_subject, _), capabilities) in &state.approvals {
        if row_subject == &subject {
            effective.extend(capabilities.iter().cloned());
        }
    }
    if let Some(revoked) = state.revoked.get(&subject) {
        effective.retain(|capability| !revoked.contains(capability));
    }
    effective
}

/// Build the authority snapshot carried by a delegated workflow run.
///
/// The child may request less authority, but it can never widen the parent's
/// effective set. The result is stored in reserved runtime state rather than
/// trusting a child-supplied capability field during execution.
fn prepare_delegated_run_args(
    args: &Value,
    principal: &Value,
    shared: &SharedCapabilityState,
) -> Result<Value, String> {
    let mut args = args
        .as_object()
        .cloned()
        .ok_or_else(|| "spawn_process args must be a JSON object".to_owned())?;
    let mut initial_state = args
        .remove("initial_state")
        .unwrap_or_else(|| Value::Object(Map::new()))
        .as_object()
        .cloned()
        .ok_or_else(|| "spawn_process initial_state must be a JSON object".to_owned())?;
    let requested = match initial_state.get("_rt_requested_capabilities") {
        None => None,
        Some(Value::Array(values)) => Some(
            values
                .iter()
                .map(|value| {
                    value
                        .as_str()
                        .map(str::trim)
                        .filter(|capability| !capability.is_empty())
                        .map(str::to_ascii_lowercase)
                        .ok_or_else(|| {
                            "_rt_requested_capabilities must contain non-empty strings".to_owned()
                        })
                })
                .collect::<Result<BTreeSet<_>, _>>()?,
        ),
        Some(_) => {
            return Err("_rt_requested_capabilities must be an array of strings".to_owned());
        }
    };
    let parent = shared
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let parent_effective = effective_capabilities(principal, &parent);
    let child_effective = attenuate_capabilities(&parent_effective, requested.as_ref())
        .map_err(|error| error.to_string())?;
    let authority = DelegationAuthorityV1::new(principal_subject(principal), &child_effective)
        .map_err(|error| error.to_string())?;
    initial_state.insert(
        "_rt_effective_capabilities".to_owned(),
        json!(child_effective),
    );
    initial_state.insert(
        "_rt_delegated_by".to_owned(),
        Value::String(principal_subject(principal)),
    );
    initial_state.insert(
        "_rt_delegation".to_owned(),
        serde_json::to_value(authority).expect("delegation authority serializes"),
    );
    args.insert("initial_state".to_owned(), Value::Object(initial_state));
    Ok(Value::Object(args))
}

fn delegated_child_principal(parent: &Value, args: &Value) -> Value {
    let mut child = parent.as_object().cloned().unwrap_or_default();
    if let Some(capabilities) = args
        .get("initial_state")
        .and_then(|state| state.get("_rt_effective_capabilities"))
    {
        child.insert("capabilities".to_owned(), capabilities.clone());
    }
    child.insert(
        "delegated_by".to_owned(),
        Value::String(principal_subject(parent)),
    );
    Value::Object(child)
}

fn inject_authoritative_capability_state(
    initial_state: &mut Map<String, Value>,
    principal: &Value,
    shared: &SharedCapabilityState,
) {
    for key in [
        "effective_capabilities",
        "_rt_effective_capabilities",
        "_rt_requested_capabilities",
        "_rt_delegated_by",
        "_rt_delegation",
    ] {
        initial_state.remove(key);
    }
    let state = shared
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let capabilities = effective_capabilities(principal, &state);
    initial_state.insert("effective_capabilities".to_owned(), json!(capabilities));
    initial_state.insert("_rt_effective_capabilities".to_owned(), json!(capabilities));
    if let Some(delegated_by) = principal.get("delegated_by").and_then(Value::as_str)
        && let Ok(authority) = DelegationAuthorityV1::new(delegated_by, &capabilities)
    {
        initial_state.insert(
            "_rt_delegated_by".to_owned(),
            Value::String(delegated_by.to_owned()),
        );
        initial_state.insert(
            "_rt_delegation".to_owned(),
            serde_json::to_value(authority).expect("delegation authority serializes"),
        );
    }
}

/// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-api/src/sections/response_policy.rs#capability_snapshot; python=kogwistar/server/chat_service.py#ChatRunService.capability_snapshot
fn capability_snapshot(principal: &Value, state: &CapabilityState) -> Value {
    json!({
        "specs": CAPABILITY_SPECS.iter().map(|(name, description, action_kind)| json!({
            "name": name,
            "description": description,
            "action_kind": action_kind,
            "parent": Value::Null,
        })).collect::<Vec<_>>(),
        "approvals": state.approvals.iter().map(|((subject, action), capabilities)| json!({
            "subject": subject,
            "action": action,
            "capabilities": capabilities,
        })).collect::<Vec<_>>(),
        "revoked": state.revoked.iter().map(|(subject, capabilities)| json!({
            "subject": subject,
            "capabilities": capabilities,
        })).collect::<Vec<_>>(),
        "audit_log": state.audit_log,
        "current_subject": principal_subject(principal),
        "effective_capabilities": effective_capabilities(principal, state),
    })
}

fn audit_capability(
    principal: &Value,
    state: &mut CapabilityState,
    action: &str,
    required: &[&str],
) -> bool {
    let effective = effective_capabilities(principal, state);
    let allowed = required.iter().all(|value| effective.contains(*value));
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_millis() as u64)
        .unwrap_or_default();
    let missing = required
        .iter()
        .filter(|value| !effective.contains(**value))
        .copied()
        .collect::<Vec<_>>();
    state.audit_log.push(json!({
        "ts_ms": now,
        "subject": principal_subject(principal),
        "action": action,
        "required": required,
        "granted": effective,
        "outcome": if allowed { "allow" } else { "deny" },
        "reason": if allowed { String::new() } else { format!("missing={}", missing.join(",")) },
        "parent_capabilities": base_capabilities(principal),
    }));
    allowed
}

fn audit_capability_any(
    principal: &Value,
    state: &mut CapabilityState,
    action: &str,
    alternatives: &[&str],
) -> bool {
    let effective = effective_capabilities(principal, state);
    let allowed = alternatives
        .iter()
        .any(|capability| effective.contains(*capability));
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_millis() as u64)
        .unwrap_or_default();
    state.audit_log.push(json!({
        "ts_ms": now,
        "subject": principal_subject(principal),
        "action": action,
        "required_any": alternatives,
        "granted": effective,
        "outcome": if allowed { "allow" } else { "deny" },
        "reason": if allowed { String::new() } else { format!("missing_one_of={}", alternatives.join(",")) },
        "parent_capabilities": base_capabilities(principal),
    }));
    allowed
}

fn security_scope_value(principal: &Value) -> Value {
    let mut namespaces = principal_strings(principal, "ns");
    if namespaces.is_empty() {
        namespaces.push("docs".to_owned());
    }
    namespaces.sort();
    namespaces.dedup();
    let default_namespace = namespaces
        .first()
        .cloned()
        .unwrap_or_else(|| "default".to_owned());
    let storage_namespace = principal["storage_ns"]
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_lowercase)
        .unwrap_or_else(|| default_namespace.clone());
    let execution_namespace = principal["execution_ns"]
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_lowercase)
        .unwrap_or_else(|| default_namespace.clone());
    let normalized_component = |name: &str| {
        principal[name]
            .as_str()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_lowercase)
            .unwrap_or_default()
    };
    let tenant = normalized_component("tenant");
    let workspace = normalized_component("workspace");
    let project = normalized_component("project");
    let scope_path = [tenant.as_str(), workspace.as_str(), project.as_str()]
        .into_iter()
        .filter(|value| !value.is_empty())
        .collect::<Vec<_>>()
        .join("/");
    let security_scope_path = principal["security_scope"]
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty() && *value != "*")
        .map(str::to_lowercase)
        .unwrap_or_else(|| scope_path.clone());
    let selected_security_scope = ["security_scope", "tenant", "scope"]
        .into_iter()
        .find_map(|name| {
            principal[name]
                .as_str()
                .filter(|value| !value.is_empty())
                .map(str::trim)
                .map(str::to_lowercase)
        })
        .filter(|value| !value.is_empty() && value != "*");
    let security_scope = selected_security_scope
        .or_else(|| (!security_scope_path.is_empty()).then(|| security_scope_path.clone()))
        .unwrap_or_else(|| default_namespace.clone());
    json!({
        "storage_namespace": storage_namespace,
        "execution_namespace": execution_namespace,
        "security_scope": security_scope,
        "security_scope_path": security_scope_path,
        "tenant": tenant,
        "workspace": workspace,
        "project": project,
        "graph_space": principal["graph_space"]
            .as_str()
            .unwrap_or_default()
            .to_ascii_lowercase(),
    })
}

fn conversation_graph_scope_and_acl_principal(
    request_principal: &Value,
) -> (GraphScope, GraphAclPrincipal) {
    let scope_value = security_scope_value(request_principal);
    let scope = GraphScope {
        namespace: scope_value["storage_namespace"]
            .as_str()
            .unwrap_or("default")
            .to_owned(),
        workspace_id: request_principal
            .get("workspace_id")
            .or_else(|| request_principal.get("workspace"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        graph_space: request_principal
            .get("graph_space")
            .and_then(Value::as_str)
            .map(str::to_owned),
    };
    let acl_principal = graph_acl_principal_from_claims(
        request_principal,
        scope_value["security_scope"].as_str(),
    );
    (scope, acl_principal)
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/response_policy.rs#capability_effect; python=kogwistar/server/chat_service.py#ChatRunService.visibility_snapshot; fixture=contracts/golden/workflow-visibility-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/sqlite_visibility_acl.rs#sqlite_visibility_and_capabilities_enforce_claims_across_rest_and_mcp; python_test=tests/server/test_chat_server_api_runtime_workflow.py#test_view_layer_hardening_endpoints
fn capability_effect(
    request: &ApiEffectRequest,
    shared: &SharedCapabilityState,
) -> Option<ApiEffectResponse> {
    let path = request
        .path_and_query
        .split('?')
        .next()
        .unwrap_or(&request.path_and_query);
    if !matches!(
        path,
        "/api/workflow/visibility"
            | "/api/workflow/capabilities"
            | "/api/workflow/capabilities/approve"
            | "/api/workflow/capabilities/revoke"
    ) {
        return None;
    }
    let mut state = shared
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (action, required): (&str, &[&str]) = match path {
        "/api/workflow/visibility" => (
            "read_security_scope",
            &["read_security_scope", "project_view"],
        ),
        // PYTHON_PARITY_NOTE_V1: capability snapshot requires project_view + read_security_scope; rust=rust/crates/kogwistar-api/src/sections/response_policy.rs#capability_effect; python=kogwistar/server/chat_service.py#ChatRunService.capability_snapshot; fixture=contracts/golden/workflow-capabilities-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/sqlite_visibility_acl.rs#sqlite_visibility_and_capabilities_enforce_claims_across_rest_and_mcp; python_test=tests/server/test_capability_kernel_contract.py#test_capability_snapshot_route_exposes_effective_caps
        "/api/workflow/capabilities" => (
            "project_view",
            &["project_view", "read_security_scope"],
        ),
        "/api/workflow/capabilities/approve" => (
            "approve_action",
            &["approve_action"],
        ),
        "/api/workflow/capabilities/revoke" => (
            "approve_action",
            &["approve_action"],
        ),
        _ => ("approve_action", &["approve_action"]),
    };
    if !audit_capability(&request.principal, &mut state, action, required) {
        return Some(effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_CAPABILITY_FORBIDDEN",
            format!("Forbidden: action '{action}' requires capability {required:?}"),
        ));
    }
    if matches!(
        path,
        "/api/workflow/capabilities/approve" | "/api/workflow/capabilities/revoke"
    ) && !audit_capability(
        &request.principal,
        &mut state,
        "project_view",
        &["project_view", "read_security_scope"],
    ) {
        return Some(effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_CAPABILITY_FORBIDDEN",
            "Forbidden: capability mutation response requires project_view and read_security_scope"
                .to_owned(),
        ));
    }
    match (request.method.as_str(), path) {
        ("GET", "/api/workflow/visibility") => {
            let mapping = security_scope_value(&request.principal);
            let storage_security_mapping = json!({
                "storage_namespace": mapping["storage_namespace"],
                "execution_namespace": mapping["execution_namespace"],
                "security_scope": mapping["security_scope"],
                "security_scope_path": mapping["security_scope_path"],
                "tenant": mapping["tenant"],
                "workspace": mapping["workspace"],
                "project": mapping["project"],
            });
            Some(json_effect(
                StatusCode::OK,
                json!({
                    "current_subject": principal_subject(&request.principal),
                    "current_role": principal_role(&request.principal),
                    "current_capabilities": effective_capabilities(&request.principal, &state),
                    "namespaces": {
                        "storage_namespace": mapping["storage_namespace"],
                        "execution_namespace": mapping["execution_namespace"],
                    },
                    "security_scope": mapping["security_scope"],
                    "storage_security_mapping": storage_security_mapping,
                    "can_access_public": true,
                }),
            ))
        }
        ("GET", "/api/workflow/capabilities") => Some(json_effect(
            StatusCode::OK,
            capability_snapshot(&request.principal, &state),
        )),
        ("POST", "/api/workflow/capabilities/approve") => {
            let input: Value = match serde_json::from_slice(&request.body) {
                Ok(value) => value,
                Err(error) => {
                    return Some(effect_error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "KOGWISTAR_INVALID_REQUEST",
                        error.to_string(),
                    ));
                }
            };
            let Some(action) = input["action"]
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
            else {
                return Some(effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    "action is required",
                ));
            };
            let subject = input["subject"]
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_ascii_lowercase)
                .unwrap_or_else(|| principal_subject(&request.principal));
            let capabilities = match &input["capabilities"] {
                Value::String(value) => vec![value.to_ascii_lowercase()],
                Value::Array(values) => values
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_ascii_lowercase)
                    .collect(),
                _ => Vec::new(),
            };
            if capabilities.is_empty() {
                return Some(effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    "capabilities are required",
                ));
            }
            state
                .approvals
                .entry((subject, action.to_ascii_lowercase()))
                .or_default()
                .extend(capabilities);
            Some(json_effect(
                StatusCode::ACCEPTED,
                capability_snapshot(&request.principal, &state),
            ))
        }
        ("POST", "/api/workflow/capabilities/revoke") => {
            let input: Value = match serde_json::from_slice(&request.body) {
                Ok(value) => value,
                Err(error) => {
                    return Some(effect_error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "KOGWISTAR_INVALID_REQUEST",
                        error.to_string(),
                    ));
                }
            };
            let Some(capability) = input["capability"]
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
            else {
                return Some(effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    "capability is required",
                ));
            };
            let subject = input["subject"]
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_ascii_lowercase)
                .unwrap_or_else(|| principal_subject(&request.principal));
            state
                .revoked
                .entry(subject)
                .or_default()
                .insert(capability.to_ascii_lowercase());
            Some(json_effect(
                StatusCode::ACCEPTED,
                capability_snapshot(&request.principal, &state),
            ))
        }
        _ => Some(unavailable_effect(request.clone())),
    }
}

const SYSCALL_OPS: &[&str] = &[
    "spawn_process",
    "terminate_process",
    "create_conversation",
    "send_message",
    "receive_message",
    "mount_memory",
    "project_view",
    "invoke_tool",
    "checkpoint",
    "resume",
    "request_approval",
];

#[derive(Clone, Debug, Deserialize)]
struct SyscallInput {
    #[serde(default = "default_syscall_version")]
    version: String,
    #[serde(default)]
    op: String,
    #[serde(default)]
    args: serde_json::Map<String, Value>,
}

#[derive(Clone, Debug, Deserialize)]
struct CreateConversationHttpInput {
    user_id: String,
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    start_node_id: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct SubmitConversationAnswerHttpInput {
    text: String,
    #[serde(default)]
    user_id: Option<String>,
    #[serde(default = "default_conversation_answer_workflow")]
    workflow_id: String,
}

fn default_conversation_answer_workflow() -> String {
    "debug.rag.v1".to_owned()
}

fn default_syscall_version() -> String {
    "v1".to_owned()
}

fn syscall_operation(path_and_query: &str) -> Option<String> {
    let path = path_and_query.split('?').next().unwrap_or(path_and_query);
    path.strip_prefix("/api/syscall/v1/")
        .filter(|value| !value.is_empty() && !value.contains('/'))
        .map(|value| value.trim().to_ascii_lowercase())
}

fn syscall_input(
    request: &ApiEffectRequest,
    path_op: &str,
) -> Result<SyscallInput, ApiEffectResponse> {
    let mut input: SyscallInput = serde_json::from_slice(&request.body).map_err(|error| {
        effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            error.to_string(),
        )
    })?;
    input.version = input.version.trim().to_owned();
    if input.version.is_empty() {
        input.version = default_syscall_version();
    }
    input.op = path_op.to_owned();
    Ok(input)
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/response_policy.rs#resume_syscall_args; python=kogwistar/server/syscall_api.py#create_syscall_router.dispatch; fixture=contracts/golden/workflow-run-resume-result-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/sqlite_runtime/worker_lifecycle.rs#sqlite_metadata_resume_syscall_resumes_persisted_suspended_token; python_test=tests/server/test_syscall_api.py#test_syscall_resume_returns_completed_result_contract
fn resume_syscall_args(args: &Map<String, Value>) -> Vec<u8> {
    let mut body = args.clone();
    body.remove("run_id");
    serde_json::to_vec(&body).expect("syscall resume args serialize")
}

fn syscall_result(version: &str, op: &str, response: ApiEffectResponse) -> ApiEffectResponse {
    if !(200..300).contains(&response.status) {
        return response;
    }
    let mut result = serde_json::from_slice::<Value>(&response.body).unwrap_or_else(|_| json!({}));
    if op == "send_message"
        && let Some(object) = result.as_object_mut()
        && let Some(turn_node_id) = object.get("turn_node_id").cloned()
    {
        object
            .entry("user_turn_node_id".to_owned())
            .or_insert(turn_node_id);
    }
    syscall_success(version, op, result)
}

fn syscall_audit(shared: &SharedCapabilityState, version: &str, op: &str, status: &str) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_millis() as u64)
        .unwrap_or_default();
    shared
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .syscall_audit
        .push(json!({"ts_ms": now, "version": version, "op": op, "status": status}));
}

fn syscall_audit_status(response: &ApiEffectResponse) -> &'static str {
    if response.status >= 400 {
        return "error";
    }
    match serde_json::from_slice::<Value>(&response.body)
        .ok()
        .and_then(|value| value["status"].as_str().map(str::to_owned))
        .as_deref()
    {
        Some("blocked") => "blocked",
        _ => "ok",
    }
}

fn syscall_allowed(
    request: &ApiEffectRequest,
    shared: &SharedCapabilityState,
    op: &str,
    write: bool,
    required: &[&str],
) -> bool {
    // Python configures both workflow and conversation as workflow syscall namespaces; retain the same role/capability checks for either.
    syscall_allowed_in_namespace(request, shared, op, write, required, "workflow")
        || syscall_allowed_in_namespace(request, shared, op, write, required, "conversation")
}

fn syscall_allowed_in_namespace(
    request: &ApiEffectRequest,
    shared: &SharedCapabilityState,
    op: &str,
    write: bool,
    required: &[&str],
    expected_namespace: &str,
) -> bool {
    let role = principal_role(&request.principal);
    let role_allowed = !write || role == "rw";
    let namespace_allowed = principal_strings(&request.principal, "ns")
        .into_iter()
        .any(|namespace| namespace == expected_namespace || namespace == "*");
    role_allowed && namespace_allowed && capability_allowed(request, shared, op, required)
}

fn syscall_forbidden(op: &str) -> ApiEffectResponse {
    effect_error(
        StatusCode::FORBIDDEN,
        "KOGWISTAR_CAPABILITY_FORBIDDEN",
        format!("Syscall {op} requires workflow namespace, role, and capability"),
    )
}

#[derive(Clone, Debug, Deserialize)]
struct DocumentGraphProposalInput {
    doc_id: String,
    #[serde(default = "default_document_insertion_method")]
    insertion_method: String,
    nodes: Vec<serde_json::Map<String, Value>>,
    #[serde(default)]
    edges: Vec<serde_json::Map<String, Value>>,
}

/// Narrow internal graph-authority contract for callers that already own
/// deterministic embeddings.  This is deliberately separate from the public
/// document upsert contract: indexing and document parsing remain outside this
/// Rust cutover until their behavior is parity-tested.
fn graph_mutation_into_store(input: GraphMutationInput) -> GraphMutation {
    GraphMutation {
        scope: GraphScope {
            namespace: input.scope.namespace,
            workspace_id: input.scope.workspace_id,
            graph_space: input.scope.graph_space,
        },
        table: input.table,
        entity_kind: input.entity_kind,
        event_id: input.event_id,
        op: input.op,
        payload: input.payload,
        record: GraphRecord {
            id: input.record.id,
            document: input.record.document,
            metadata: input.record.metadata,
            embedding: input.record.embedding,
        },
        embedding_dim: input.embedding_dim,
    }
}

fn graph_mutation_batch_value(
    input: GraphMutationBatchInput,
) -> Result<Vec<GraphMutation>, String> {
    input.validate().map_err(|error| error.to_string())?;
    if input.contract_version != 1 {
        return Err(format!(
            "unsupported graph mutation contract version {}",
            input.contract_version
        ));
    }
    if !input.atomic {
        return Err("graph mutation batches must set atomic=true".to_owned());
    }
    if input.mutations.is_empty() {
        return Err("graph mutation batches must not be empty".to_owned());
    }
    let mutations = input
        .mutations
        .into_iter()
        .map(|raw| {
            let model_class = raw
                .model_envelope
                .as_ref()
                .map(|envelope| envelope.model_class.python_name().to_owned());
            let mut mutation = graph_mutation_into_store(raw);
            if let Some(model_class) = model_class {
                // Python write.py keeps this discriminator in projection
                // metadata; the backend model envelope remains canonical.
                ensure_model_class_marker(&mut mutation.record.metadata, &model_class)?;
                if let Some(metadata) = mutation
                    .payload
                    .get_mut("metadata")
                    .and_then(Value::as_object_mut)
                {
                    validate_model_class_marker(metadata, &model_class)?;
                }
            }
            Ok(mutation)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let first_scope = mutations[0].scope.clone();
    for mutation in &mutations {
        if mutation.scope.namespace.is_empty() {
            return Err("graph mutation namespace must not be empty".to_owned());
        }
        if mutation.scope != first_scope {
            return Err("all atomic graph mutations must share one graph scope".to_owned());
        }
        let expected_table = match mutation.entity_kind.as_str() {
            "node" => "gke_nodes",
            "edge" => "gke_edges",
            other => return Err(format!("unsupported graph entity kind {other:?}")),
        };
        if mutation.table != expected_table {
            return Err(format!(
                "graph entity kind {:?} must use table {:?}",
                mutation.entity_kind, expected_table
            ));
        }
        if let Some(embedding) = &mutation.record.embedding
            && embedding.len() != mutation.embedding_dim
        {
            return Err(format!(
                "embedding dimension {} does not match vector length {}",
                mutation.embedding_dim,
                embedding.len()
            ));
        }
    }
    Ok(mutations)
}

fn ensure_model_class_marker(
    metadata: &mut serde_json::Map<String, Value>,
    model_class: &str,
) -> Result<(), String> {
    match metadata.get("_class_name") {
        Some(existing) if existing.as_str() != Some(model_class) => Err(format!(
            "metadata _class_name conflicts with typed model envelope ({model_class})"
        )),
        Some(_) => Ok(()),
        None => {
            metadata.insert("_class_name".to_owned(), Value::String(model_class.to_owned()));
            Ok(())
        }
    }
}

fn validate_model_class_marker(
    metadata: &serde_json::Map<String, Value>,
    model_class: &str,
) -> Result<(), String> {
    match metadata.get("_class_name") {
        Some(existing) if existing.as_str() != Some(model_class) => Err(format!(
            "payload metadata _class_name conflicts with typed model envelope ({model_class})"
        )),
        _ => Ok(()),
    }
}

fn graph_mutation_batch_v2_value(
    input: kogwistar_contracts::GraphMutationBatchV2,
) -> Result<(Vec<GraphMutation>, Vec<NewIndexJob>), String> {
    input.validate().map_err(|error| error.to_string())?;
    let v1 = GraphMutationBatchInput {
        contract_version: 1,
        atomic: input.atomic,
        mutations: input.mutations,
        index_jobs: input.index_jobs,
    };
    let mutations = graph_mutation_batch_value(v1.clone())?;
    validate_graph_mutation_envelopes(&v1, &mutations)?;
    let index_jobs = graph_index_jobs_value(&v1, &mutations)?;
    Ok((mutations, index_jobs))
}

fn validate_graph_mutation_envelopes(
    input: &GraphMutationBatchInput,
    mutations: &[GraphMutation],
) -> Result<(), String> {
    for (raw, mutation) in input.mutations.iter().zip(mutations) {
        if let Some(envelope) = &raw.model_envelope {
            let mut validation_mutation = mutation.clone();
            let envelope_class = envelope.model_class.python_name();
            let envelope_has_marker = envelope
                .payload
                .get("metadata")
                .and_then(Value::as_object)
                .and_then(|metadata| metadata.get("_class_name"))
                .and_then(Value::as_str)
                == Some(envelope_class);
            if !envelope_has_marker
                && let Some(metadata) = validation_mutation
                    .payload
                    .get_mut("metadata")
                    .and_then(Value::as_object_mut)
            {
                metadata.remove("_class_name");
            }
            validate_typed_graph_mutation(&validation_mutation, envelope)
                .map_err(|error| format!("typed graph mutation is invalid: {error}"))?;
        }
    }
    Ok(())
}

fn validate_runtime_graph_mutations(mutations: &[GraphMutation]) -> Result<(), String> {
    if mutations.iter().any(|mutation| {
        mutation.record.metadata.get("entity_type").and_then(Value::as_str)
            == Some("acl_record")
            || mutation
                .payload
                .get("metadata")
                .and_then(Value::as_object)
                .and_then(|metadata| metadata.get("entity_type"))
                .and_then(Value::as_str)
                == Some("acl_record")
    }) {
        return Err("runtime workers cannot supply host-owned ACL records".to_owned());
    }
    Ok(())
}

fn graph_index_jobs_value(
    input: &GraphMutationBatchInput,
    mutations: &[GraphMutation],
) -> Result<Vec<NewIndexJob>, String> {
    input.validate().map_err(|error| error.to_string())?;
    let Some(first) = mutations.first() else {
        return Err("graph mutation batches must not be empty".to_owned());
    };
    input
        .index_jobs
        .iter()
        .map(|job| {
            if job.job_id.is_empty()
                || job.namespace.is_empty()
                || job.entity_kind.is_empty()
                || job.entity_id.is_empty()
                || job.index_kind.is_empty()
            {
                return Err("index job identifiers must not be empty".to_owned());
            }
            if job.namespace != first.scope.namespace {
                return Err("index job namespace must match graph mutation namespace".to_owned());
            }
            if !matches!(job.op.as_str(), "UPSERT" | "DELETE") {
                return Err("index job op must be UPSERT or DELETE".to_owned());
            }
            if job.max_retries < 0 {
                return Err("index job max_retries must not be negative".to_owned());
            }
            Ok(NewIndexJob {
                job_id: job.job_id.clone(),
                namespace: job.namespace.clone(),
                entity_kind: job.entity_kind.clone(),
                entity_id: job.entity_id.clone(),
                index_kind: job.index_kind.clone(),
                op: job.op.clone(),
                payload_json: job.payload_json.clone(),
                max_retries: job.max_retries,
            })
        })
        .collect()
}

fn default_document_insertion_method() -> String {
    "document_parser_v1".to_owned()
}

fn graph_pointer_integer(value: &Value) -> Option<i128> {
    value
        .as_i64()
        .map(i128::from)
        .or_else(|| value.as_u64().map(i128::from))
        .or_else(|| value.as_bool().map(|value| if value { 1 } else { 0 }))
        .or_else(|| value.as_str().and_then(|text| text.parse::<i128>().ok()))
}

fn graph_validation_error(message: impl Into<String>) -> String {
    json!([{"type":"value_error","msg":message.into()}]).to_string()
}

fn validate_graph_span(value: &Value) -> Result<(), String> {
    let Some(span) = value.as_object() else {
        return Err("mention span must be an object".to_owned());
    };
    for name in [
        "collection_page_url",
        "document_page_url",
        "doc_id",
        "insertion_method",
    ] {
        if !span.get(name).is_some_and(Value::is_string) {
            return Err(format!("mention span {name} must be a string"));
        }
    }
    let start = span
        .get("start_char")
        .and_then(graph_pointer_integer)
        .ok_or_else(|| "mention span start_char must be an integer".to_owned())?;
    let end = span
        .get("end_char")
        .and_then(graph_pointer_integer)
        .ok_or_else(|| "mention span end_char must be an integer".to_owned())?;
    let max_offset = i128::from(u64::MAX);
    if !(0..=max_offset).contains(&start) {
        return Err("mention span start_char must be >= 0".to_owned());
    }
    if end != -1 && !(0..=max_offset).contains(&end) {
        return Err("mention span end_char must be within persistent offset range".to_owned());
    }
    if end != -1 && end <= start {
        return Err("mention span end_char must be > start_char".to_owned());
    }
    Ok(())
}

fn validate_graph_mentions(value: Option<&Value>) -> Result<(), String> {
    let mentions = value
        .and_then(Value::as_array)
        .filter(|values| !values.is_empty())
        .ok_or_else(|| "at least one mention is required".to_owned())?;
    for mention in mentions {
        if mention.get("spans").is_none()
            && (mention.get("document_page_url").is_some() || mention.get("doc_id").is_some())
        {
            validate_graph_span(mention)?;
            continue;
        }
        if mention
            .get("spans")
            .is_some_and(|value| !value.is_null() && !value.is_array())
        {
            return Err("grounding spans must be an array".to_owned());
        }
        if mention
            .get("multimodal_spans")
            .is_some_and(|value| !value.is_array())
        {
            return Err("grounding multimodal_spans must be an array".to_owned());
        }
        let spans = mention.get("spans").and_then(Value::as_array);
        let multimodal_spans = mention.get("multimodal_spans").and_then(Value::as_array);
        let has_text = spans.is_some_and(|values| !values.is_empty());
        let has_multimodal = multimodal_spans.is_some_and(|values| !values.is_empty());
        if !has_text && !has_multimodal {
            return Err("grounding requires text or multimodal evidence".to_owned());
        }
        if let Some(spans) = spans {
            for span in spans {
                validate_graph_span(span)?;
            }
        }
        if let Some(spans) = multimodal_spans {
            for span in spans {
                validate_graph_multimodal_span(span)?;
            }
        }
    }
    Ok(())
}

// Mirrors Python MultimodalSpan's source identity, digest, locator compatibility,
// and range checks without creating a second persisted Rust representation.
fn validate_graph_multimodal_span(value: &Value) -> Result<(), String> {
    let span = value
        .as_object()
        .ok_or_else(|| "multimodal span must be an object".to_owned())?;
    if span
        .get("schema_version")
        .is_some_and(|value| value.as_u64() != Some(1))
    {
        return Err("multimodal schema_version must be 1".to_owned());
    }
    for name in ["source_namespace", "resource_id", "resource_revision_id"] {
        if span
            .get(name)
            .and_then(Value::as_str)
            .is_none_or(|value| value.is_empty())
        {
            return Err(format!("multimodal {name} must be a non-empty string"));
        }
    }
    let digest = span
        .get("content_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| "multimodal content_sha256 must be a string".to_owned())?;
    if digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("multimodal content_sha256 must be 64 hexadecimal characters".to_owned());
    }
    let modality = span
        .get("modality")
        .and_then(Value::as_str)
        .ok_or_else(|| "multimodal modality must be a string".to_owned())?;
    let locator = span
        .get("locator")
        .and_then(Value::as_object)
        .ok_or_else(|| "multimodal locator must be an object".to_owned())?;
    let kind = locator
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| "multimodal locator kind must be a string".to_owned())?;
    let compatible = match modality {
        "text" => matches!(kind, "text_range" | "legacy"),
        "image" => matches!(kind, "spatial_region" | "legacy"),
        "audio" => matches!(kind, "temporal_interval" | "legacy"),
        "video" => matches!(kind, "temporal_interval" | "spatial_region" | "video_region_track" | "legacy"),
        "pdf_page" | "table" | "webpage" => matches!(kind, "text_range" | "spatial_region" | "legacy"),
        "chart" => matches!(kind, "spatial_region" | "legacy"),
        _ => false,
    };
    if !compatible {
        return Err("multimodal modality and locator kind are incompatible".to_owned());
    }
    let integer = |key: &str| locator.get(key).and_then(graph_pointer_integer);
    match kind {
        "text_range" => {
            let start = integer("start_char");
            let end = integer("end_char");
            if start.is_none_or(|value| value < 0)
                || end.zip(start).is_none_or(|(end, start)| end <= start)
            {
                return Err("multimodal text range bounds are invalid".to_owned());
            }
            if locator.get("page_number").is_some_and(|value| {
                !value.is_null()
                    && graph_pointer_integer(value).is_none_or(|page| page <= 0)
            }) {
                return Err("multimodal text range page_number must be positive".to_owned());
            }
        }
        "temporal_interval" => {
            let start = integer("start_ms");
            let end = integer("end_ms");
            if start.is_none_or(|value| value < 0)
                || end.zip(start).is_none_or(|(end, start)| end <= start)
            {
                return Err("multimodal temporal interval bounds are invalid".to_owned());
            }
        }
        "spatial_region" => {
            let coordinate_system = locator
                .get("coordinate_system")
                .and_then(Value::as_str)
                .unwrap_or("normalized_0_1");
            let number = |key: &str| {
                locator.get(key).and_then(|value| {
                    value
                        .as_f64()
                        .or_else(|| value.as_str().and_then(|text| text.parse::<f64>().ok()))
                        .or_else(|| value.as_bool().map(|value| if value { 1.0 } else { 0.0 }))
                })
            };
            let (Some(x), Some(y), Some(width), Some(height)) = (
                number("x"),
                number("y"),
                number("width"),
                number("height"),
            ) else {
                return Err("multimodal spatial region requires numeric bounds".to_owned());
            };
            if !matches!(coordinate_system, "normalized_0_1" | "pixels")
                || x < 0.0
                || y < 0.0
                || width <= 0.0
                || height <= 0.0
                || (coordinate_system == "normalized_0_1" && (x + width > 1.0 || y + height > 1.0))
            {
                return Err("multimodal spatial region bounds are invalid".to_owned());
            }
        }
        "video_region_track" => {
            let start = integer("start_ms");
            let end = integer("end_ms");
            let manifest_digest = locator
                .get("track_manifest_sha256")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let manifest_schema_version = locator
                .get("manifest_schema_version")
                .map(graph_pointer_integer)
                .unwrap_or(Some(1));
            if start.is_none_or(|value| value < 0)
                || end.zip(start).is_none_or(|(end, start)| end <= start)
                || manifest_schema_version.is_none_or(|version| version < 1)
                || locator
                    .get("track_manifest_ref")
                    .and_then(Value::as_str)
                    .is_none_or(|value| value.is_empty())
                || manifest_digest.len() != 64
                || !manifest_digest.bytes().all(|byte| byte.is_ascii_hexdigit())
            {
                return Err("multimodal video track locator is invalid".to_owned());
            }
        }
        "legacy" if !locator.get("payload").is_some_and(Value::is_object) => {
            return Err("multimodal legacy locator payload must be an object".to_owned());
        }
        "legacy" => {}
        _ => return Err("multimodal locator kind is unsupported".to_owned()),
    }
    Ok(())
}

fn lift_graph_pointer_mentions(
    entity: &mut serde_json::Map<String, Value>,
    doc_id: &str,
    insertion_method: &str,
) -> Result<(), String> {
    if entity.contains_key("mentions") {
        return Ok(());
    }
    let pointers = entity
        .get("metadata")
        .and_then(|metadata| metadata.get("pointers"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if pointers.is_empty() {
        return Ok(());
    }
    let mut mentions = Vec::with_capacity(pointers.len());
    for pointer in pointers {
        let source_cluster_id = pointer["source_cluster_id"]
            .as_str()
            .ok_or_else(|| "pointer source_cluster_id must be a string".to_owned())?;
        let start_char = graph_pointer_integer(&pointer["start_char"])
            .ok_or_else(|| "pointer start_char must be an integer".to_owned())?;
        let raw_end_char = &pointer["end_char"];
        let end_char = graph_pointer_integer(raw_end_char)
            .ok_or_else(|| "pointer end_char must be an integer".to_owned())?;
        if end_char == -1 && raw_end_char.as_i64() != Some(-1) {
            return Err("pointer end_char must use numeric -1 for the open-ended sentinel".to_owned());
        }
        if !(0..=i128::from(u64::MAX)).contains(&start_char)
            || (end_char != -1 && !(0..=i128::from(u64::MAX)).contains(&end_char))
        {
            return Err("pointer offsets must be within persistent offset range".to_owned());
        }
        let excerpt = pointer
            .get("verbatim_text")
            .map(|value| {
                value
                    .as_str()
                    .ok_or_else(|| "pointer verbatim_text must be a string".to_owned())
            })
            .transpose()?
            .unwrap_or_default();
        mentions.push(json!({
            "doc_id": doc_id,
            "collection_page_url": format!("doc://{doc_id}"),
            "document_page_url": format!("doc://{doc_id}#{source_cluster_id}"),
            "insertion_method": insertion_method,
            "start_char": start_char,
            "end_char": if raw_end_char.as_i64() == Some(-1) { 1_000_000_000_i128 } else { end_char },
            "excerpt": excerpt.chars().take(400).collect::<String>(),
        }));
    }
    entity.insert("mentions".to_owned(), Value::Array(mentions));
    Ok(())
}

fn validate_graph_entity(
    entity: &mut serde_json::Map<String, Value>,
    doc_id: &str,
    insertion_method: &str,
    edge: bool,
) -> Result<(), String> {
    lift_graph_pointer_mentions(entity, doc_id, insertion_method)?;
    for name in ["label", "summary"] {
        if !entity.get(name).is_some_and(Value::is_string) {
            return Err(format!("{name} must be a string"));
        }
    }
    if !entity
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|value| matches!(value, "entity" | "relationship" | "reference_pointer"))
    {
        return Err("type must be entity, relationship, or reference_pointer".to_owned());
    }
    validate_graph_mentions(entity.get("mentions"))?;
    if edge {
        if !entity.get("relation").is_some_and(Value::is_string) {
            return Err("relation must be a string".to_owned());
        }
        for name in ["source_ids", "target_ids"] {
            if !entity
                .get(name)
                .and_then(Value::as_array)
                .is_some_and(|values| values.iter().all(Value::is_string))
            {
                return Err(format!("{name} must be an array of strings"));
            }
        }
        for name in ["source_edge_ids", "target_edge_ids"] {
            let valid = entity.get(name).is_some_and(|value| {
                value.is_null()
                    || value
                        .as_array()
                        .is_some_and(|values| values.iter().all(Value::is_string))
            });
            if !valid {
                return Err(format!("{name} must be null or an array of strings"));
            }
        }
    }
    Ok(())
}

fn document_graph_validation_effect(request: &ApiEffectRequest) -> Option<ApiEffectResponse> {
    if request.method != "POST"
        || request.path_and_query.split('?').next() != Some("/api/document.validate_graph")
    {
        return None;
    }
    let raw_input: Value = match serde_json::from_slice(&request.body) {
        Ok(value) => value,
        Err(error) => {
            return Some(effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error.to_string(),
            ));
        }
    };
    let missing_nodes = raw_input
        .as_object()
        .is_some_and(|object| object.contains_key("doc_id") && !object.contains_key("nodes"));
    let mut input: DocumentGraphProposalInput = match serde_json::from_value(raw_input.clone()) {
        Ok(value) => value,
        Err(error) => {
            let mut response = effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error.to_string(),
            );
            if missing_nodes {
                let mut body: Value = serde_json::from_slice(&response.body)
                    .expect("effect_error always creates a JSON object");
                body["detail"] = json!([{
                    "type": "missing",
                    "loc": ["body", "nodes"],
                    "msg": "Field required",
                    "input": raw_input,
                }]);
                response.body = serde_json::to_vec(&body)
                    .expect("typed validation detail is serializable");
            }
            return Some(response);
        }
    };
    let mut node_errors = serde_json::Map::new();
    for node in &mut input.nodes {
        let key = node
            .get("id")
            .or_else(|| node.get("label"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        if let Err(error) =
            validate_graph_entity(node, &input.doc_id, &input.insertion_method, false)
        {
            node_errors.insert(key, json!(graph_validation_error(error)));
        }
    }
    let mut edge_errors = serde_json::Map::new();
    for edge in &mut input.edges {
        let key = edge
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or("unknown-edge")
            .to_owned();
        if let Err(error) =
            validate_graph_entity(edge, &input.doc_id, &input.insertion_method, true)
        {
            edge_errors.insert(key, json!(graph_validation_error(error)));
        }
    }
    Some(json_effect(
        StatusCode::OK,
        json!({
            "ok": node_errors.is_empty() && edge_errors.is_empty(),
            "node_errors": node_errors,
            "edge_errors": edge_errors,
        }),
    ))
}

fn request_approval_mutates_capabilities(input: &SyscallInput) -> bool {
    matches!(
        input
            .args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "grant" | "revoke"
    )
}

fn request_approval_syscall_effect(
    request: &ApiEffectRequest,
    shared: &SharedCapabilityState,
    input: &SyscallInput,
) -> ApiEffectResponse {
    let action = input
        .args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if matches!(action.as_str(), "grant" | "revoke")
        && input
            .args
            .get("capability")
            .and_then(Value::as_str)
            .is_none_or(|capability| capability.trim().is_empty())
    {
        if !syscall_allowed(request, shared, &input.op, true, &[]) {
            return syscall_forbidden(&input.op);
        }
        return json_effect(
            StatusCode::BAD_REQUEST,
            json!({"detail": format!("capability is required for {action}")}),
        );
    }
    let required = if request_approval_mutates_capabilities(input) {
        &["approve_action"][..]
    } else {
        &[][..]
    };
    if !syscall_allowed(request, shared, &input.op, true, required) {
        return syscall_forbidden(&input.op);
    }
    if request_approval_mutates_capabilities(input)
        && !capability_allowed(
            request,
            shared,
            "project_view",
            &["project_view", "read_security_scope"],
        )
    {
        return effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_CAPABILITY_FORBIDDEN",
            "Inspecting capabilities requires project_view and read_security_scope capabilities",
        );
    }
    request_approval_syscall(request, shared, input)
}

fn request_approval_syscall(
    request: &ApiEffectRequest,
    shared: &SharedCapabilityState,
    input: &SyscallInput,
) -> ApiEffectResponse {
    let action = input
        .args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if action.is_empty() {
        return json_effect(
            StatusCode::BAD_REQUEST,
            json!({"detail":"action is required"}),
        );
    }
    if action == "deny" {
        return json_effect(
            StatusCode::OK,
            json!({
                "version": input.version,
                "op": input.op,
                "status": "blocked",
                "result": {},
                "error": {"reason": input.args.get("reason").and_then(Value::as_str).unwrap_or("request denied")},
            }),
        );
    }
    if !matches!(action.as_str(), "grant" | "revoke") {
        return syscall_success(
            &input.version,
            &input.op,
            json!({"status":"requested", "reason": input.args.get("reason").and_then(Value::as_str).unwrap_or("approval pending")}),
        );
    }
    let capability = input
        .args
        .get("capability")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if capability.is_empty() {
        return json_effect(
            StatusCode::BAD_REQUEST,
            json!({"detail":format!("capability is required for {action}")}),
        );
    }
    let subject = input
        .args
        .get("subject")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| principal_subject(&request.principal));
    let mut state = shared
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let payload = if action == "grant" {
        let approval_action = input
            .args
            .get("approval_action")
            .and_then(Value::as_str)
            .unwrap_or("request_approval")
            .to_ascii_lowercase();
        state
            .approvals
            .entry((subject.clone(), approval_action.clone()))
            .or_default()
            .insert(capability.clone());
        json!({
            "status":"approved",
            "approval": capability_snapshot(&request.principal, &state),
        })
    } else {
        state
            .revoked
            .entry(subject.clone())
            .or_default()
            .insert(capability.clone());
        json!({
            "status":"revoked",
            "revocation": capability_snapshot(&request.principal, &state),
        })
    };
    syscall_success(&input.version, &input.op, payload)
}

fn syscall_read_effect(
    request: &ApiEffectRequest,
    shared: &SharedCapabilityState,
) -> Option<ApiEffectResponse> {
    let path = request
        .path_and_query
        .split('?')
        .next()
        .unwrap_or(&request.path_and_query);
    match (request.method.as_str(), path) {
        ("GET", "/api/syscall/v1") => {
            let mut state = shared
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|value| value.as_millis() as u64)
                .unwrap_or_default();
            state.syscall_audit.push(json!({
                "ts_ms": now,
                "version": "v1",
                "op": "list_syscalls",
                "status": "ok",
            }));
            Some(json_effect(
                StatusCode::OK,
                json!({"version": "v1", "ops": SYSCALL_OPS}),
            ))
        }
        ("GET", "/api/syscall/v1/audit") => {
            let limit =
                query_integer(&request.path_and_query, "limit", 200).clamp(0, 10_000) as usize;
            let state = shared
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let keep_from = state.syscall_audit.len().saturating_sub(limit);
            Some(json_effect(
                StatusCode::OK,
                json!({"version": "v1", "events": &state.syscall_audit[keep_from..]}),
            ))
        }
        _ => None,
    }
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#designer_capabilities_effect; python=kogwistar/server_mcp_with_admin.py#designer_capabilities; fixture=contracts/golden/workflow-designer-capabilities-schema-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/sqlite_visibility_acl.rs#sqlite_visibility_and_capabilities_enforce_claims_across_rest_and_mcp; python_test=tests/server/test_chat_server_api_admin.py#test_designer_capabilities_endpoint
fn designer_capabilities_effect(
    request: &ApiEffectRequest,
    shared: &SharedCapabilityState,
) -> Option<ApiEffectResponse> {
    if request.method != "GET"
        || request.path_and_query.split('?').next() != Some("/designer/capabilities")
    {
        return None;
    }
    let explicit = if request.principal.get("capabilities").is_some() {
        principal_strings(&request.principal, "capabilities")
    } else {
        principal_strings(&request.principal, "caps")
    };
    let namespaces = principal_strings(&request.principal, "ns");
    if !namespaces
        .iter()
        .any(|namespace| namespace == "workflow" || namespace == "*")
        || !explicit
            .iter()
            .any(|capability| capability == "workflow.design.inspect")
        || !capability_allowed(
            request,
            shared,
            "workflow.design.inspect",
            &["workflow.design.inspect"],
        )
    {
        return Some(effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_CAPABILITY_FORBIDDEN",
            "Inspecting workflow design requires workflow.design.inspect capability",
        ));
    }
    Some(json_effect(
        StatusCode::OK,
        json!({
            "schema_version": "workflow-designer-capabilities/v1",
            "projection_schema": "workflow_design_v1",
            "design_features": {
                "undo_redo": true,
                "delta_history": true,
                "snapshot_restore": true,
                "dry_run_validation": false,
            },
            "custom_ops": {
                "allow_unregistered_ops_in_design": true,
                "allow_execution_of_unregistered_ops": false,
                "binding_statuses": ["resolved", "unresolved", "sandboxed", "plugin"],
            },
            "node_types": [{
                "type": "workflow_node",
                "display_name": "Workflow Node",
                "metadata_schema": {
                    "type": "object",
                    "title": "WorkflowNodeMetadata",
                    "description": "Workflow *design* node metadata (stored in workflow_engine).\n\nRequired keys:\n  - entity_type=\"workflow_node\"\n  - workflow_id\n  - wf_op (unless wf_terminal=True)\n\nOptional:\n  - wf_version: version of the wf_op implementation selected by the resolver;\n    the exact version is part of the frozen execution/replay contract\n  - wf_environment_id: required worker/runtime dependency environment\n  - wf_executor_target: optional per-node worker implementation; omitted\n    preserves legacy operation-prefix routing and Python-worker defaults\n  - wf_fanout: allow multiple outgoing edges to fire in parallel\n  - wf_start: marks the start node in this workflow_id\n  - wf_terminal: marks terminal node\n\nThis is distinct from ``WorkflowDesignArtifact.workflow_version``, which\nversions the workflow design as a whole and does not select step handlers.",
                    "additionalProperties": true,
                    "required": ["workflow_id"],
                    "properties": {
                        "entity_type": {"default": "workflow_node", "description": "Must be \"workflow_node\"", "title": "Entity Type", "type": "string"},
                        "wf_environment_id": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "title": "Wf Environment Id"},
                        "wf_executor_target": {"anyOf": [{"enum": ["python-worker", "rust-native"], "type": "string"}, {"type": "null"}], "default": null, "title": "Wf Executor Target"},
                        "wf_fanout": {"default": false, "title": "Wf Fanout", "type": "boolean"},
                        "wf_join": {"default": false, "title": "Wf Join", "type": "boolean"},
                        "wf_op": {"default": "noop", "title": "Wf Op", "type": "string"},
                        "wf_start": {"default": false, "title": "Wf Start", "type": "boolean"},
                        "wf_terminal": {"default": false, "title": "Wf Terminal", "type": "boolean"},
                        "wf_version": {"default": "v1", "title": "Wf Version", "type": "string"},
                        "workflow_id": {"title": "Workflow Id", "type": "string"}
                    },
                },
                "flags": {
                    "supports_start": true,
                    "supports_terminal": true,
                    "supports_fanout": true,
                    "supports_join": true,
                },
            }],
            "edge_types": [{
                "type": "workflow_edge",
                "display_name": "Workflow Edge",
                "metadata_schema": {
                    "type": "object",
                    "title": "WorkflowEdgeMetadata",
                    "description": "Workflow *design* edge metadata (stored in workflow_engine).\n\nKeys:\n  - entity_type=\"workflow_edge\"\n  - workflow_id\n  - wf_predicate: symbolic predicate name (None means unconditional)\n  - wf_priority: lower first\n  - wf_is_default: used if no predicate matches\n  - wf_multiplicity: \"one\"|\"many\"  (allows fanout)",
                    "additionalProperties": true,
                    "required": ["workflow_id"],
                    "properties": {
                        "entity_type": {"default": "workflow_edge", "description": "Must be \"workflow_edge\"", "title": "Entity Type", "type": "string"},
                        "wf_is_default": {"default": false, "title": "Wf Is Default", "type": "boolean"},
                        "wf_multiplicity": {"default": "one", "enum": ["one", "many"], "title": "Wf Multiplicity", "type": "string"},
                        "wf_predicate": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "title": "Wf Predicate"},
                        "wf_priority": {"default": 100, "title": "Wf Priority", "type": "integer"},
                        "workflow_id": {"title": "Workflow Id", "type": "string"}
                    },
                },
                "flags": {
                    "supports_predicate": true,
                    "supports_priority": true,
                    "supports_default": true,
                    "supports_multiplicity": true,
                },
            }],
            "runtime": {
                "resolver_found": true,
                "builtin_ops": ["llm_call", "start"],
                "nested_ops": [],
                "sandboxed_ops": [],
                "sandbox": {
                    "supports_sandboxed_ops": false,
                    "runtime_configured": false,
                },
                "state_schema": {},
            },
        }),
    ))
}

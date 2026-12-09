impl PostgresRunApplicationService {
    async fn execute_runtime_route_effects(
        &self,
        request: &ApiEffectRequest,
    ) -> Option<ApiEffectResponse> {
        if request.method == "GET"
            && let Some(path) = operational_path(&request.path_and_query)
        {
            let process_table = path == "/api/workflow/process-table";
            let process_listing = process_table || path == "/api/workflow/blocked-runs";
            if path == "/api/workflow/dead-letters"
                && (principal_role(&request.principal) != "ro"
                    && principal_role(&request.principal) != "rw"
                    || !principal_strings(&request.principal, "ns")
                        .iter()
                        .any(|namespace| namespace == "workflow" || namespace == "*"))
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_SCOPE_FORBIDDEN",
                    "Reading dead letters requires ro/rw role and workflow namespace",
                ));
            }
            if path == "/api/workflow/dead-letters"
                && !capability_allowed(
                    request,
                    &self.capabilities,
                    "project_view",
                    &["project_view"],
                )
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading dead letters requires project_view capability",
                ));
            }
            if path == "/api/workflow/resources"
                && !capability_allowed(
                    request,
                    &self.capabilities,
                    "read_security_scope",
                    &["read_security_scope", "project_view"],
                )
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading resource snapshot requires read_security_scope capability",
                ));
            }
            // PYTHON_PARITY_NOTE_V1: workflow budget reads require ro/rw, workflow namespace, and explicit capabilities before ledger projection; python=kogwistar/server/chat_mcp.py#workflow_budget_snapshot+workflow_budget_history; service=kogwistar/server/chat_service.py#ChatRunService.budget_snapshot+ChatRunService.budget_history; rust_test=rust/crates/kogwistar-api/src/tests/workflow_mutation_authorization.rs#workflow_budget_reads_authorization_denies_before_backend_access; python_test=tests/mcp/test_chat_mcp_operator_tools.py#test_mcp_workflow_budget_reads_deny_before_ledger_read
            if matches!(
                path,
                "/api/workflow/budget" | "/api/workflow/budget/history"
            ) && (!matches!(principal_role(&request.principal).as_str(), "ro" | "rw")
                || !principal_strings(&request.principal, "ns")
                    .iter()
                    .any(|namespace| namespace == "workflow" || namespace == "*"))
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_SCOPE_FORBIDDEN",
                    "Reading budget data requires ro/rw role and workflow namespace",
                ));
            }
            if matches!(
                path,
                "/api/workflow/budget" | "/api/workflow/budget/history"
            ) && !capability_allowed(
                request,
                &self.capabilities,
                "project_view",
                &["project_view", "read_security_scope"],
            ) {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading budget data requires project_view and read_security_scope capabilities",
                ));
            }
            // PYTHON_PARITY_NOTE_V1: scheduler timeline authorization precedes all operational store reads; python=kogwistar/server/chat_mcp.py#workflow_scheduler_timeline+kogwistar/server/chat_service.py#ChatRunService.list_scheduler_timeline; rust_test=rust/crates/kogwistar-api/src/tests/workflow_mutation_authorization.rs#workflow_scheduler_timeline_authorization_denies_before_store_reads; python_test=tests/mcp/test_chat_mcp_workflow_services.py#test_mcp_workflow_scheduler_timeline_denies_before_reads
            if path == "/api/workflow/scheduler/timeline"
                && (!matches!(principal_role(&request.principal).as_str(), "ro" | "rw")
                    || !principal_strings(&request.principal, "ns")
                        .iter()
                        .any(|namespace| namespace == "workflow" || namespace == "*"))
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_SCOPE_FORBIDDEN",
                    "Reading scheduler timeline requires ro/rw role and workflow namespace",
                ));
            }
            if path == "/api/workflow/scheduler/timeline"
                && !capability_allowed(
                    request,
                    &self.capabilities,
                    "project_view",
                    &["project_view"],
                )
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading scheduler timeline requires project_view capability",
                ));
            }
            if path == "/api/workflow/operator/dashboard"
                && let Some(error) = operator_inbox_authorization_error(request, &self.capabilities)
            {
                return Some(error);
            }
            if path == "/api/workflow/operator/dashboard"
                && !capability_allowed(
                    request,
                    &self.capabilities,
                    "project_view",
                    &["project_view", "workflow.run.read", "read_security_scope"],
                )
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading operator dashboard requires project_view, workflow.run.read, and read_security_scope capabilities",
                ));
            }
            if process_listing
                && !capability_any_allowed(
                    request,
                    &self.capabilities,
                    "project_view",
                    &["project_view", "workflow.run.read"],
                )
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading process table requires project_view or workflow.run.read capability",
                ));
            }
            let limit = query_integer(
                &request.path_and_query,
                "limit",
                if process_listing { 100 } else { 200 },
            )
            .clamp(1, 10_000) as usize;
            let lane_namespace = security_scope_value(&request.principal)["storage_namespace"]
                .as_str()
                .unwrap_or("default")
                .to_owned();
            let runs = match self
                .store
                .list_server_runs(
                    process_table
                        .then(|| decoded_query_string(&request.path_and_query, "status"))
                        .flatten()
                        .as_deref(),
                    process_table
                        .then(|| decoded_query_string(&request.path_and_query, "workflow_id"))
                        .flatten()
                        .as_deref(),
                    process_table
                        .then(|| decoded_query_string(&request.path_and_query, "conversation_id"))
                        .flatten()
                        .as_deref(),
                    if process_listing { limit } else { 10_000 },
                )
                .await
            {
                Ok(runs) => runs,
                Err(error) => {
                    return Some(effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    ));
                }
            };
            let lanes = match self
                .store
                .list_projected_lane_messages(LaneMessageFilter {
                    namespace: Some(lane_namespace),
                    limit: 10_000,
                    ..LaneMessageFilter::default()
                })
                .await
            {
                Ok(lanes) => lanes,
                Err(error) => {
                    return Some(effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    ));
                }
            };
            let dashboard_inbox = if path == "/api/workflow/operator/dashboard" {
                let nodes = match self.authorized_conversation_nodes(&request.principal).await {
                    Ok(nodes) => nodes,
                    Err(error) => {
                        return Some(effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error,
                        ));
                    }
                };
                let inbox = operator_inbox_effect(request, &lanes, &nodes);
                let inbox: Value =
                    serde_json::from_slice(&inbox.body).unwrap_or_else(|_| json!({}));
                inbox["messages"].as_array().cloned().unwrap_or_default()
            } else {
                Vec::new()
            };
            let mut events = Vec::new();
            for run in &runs {
                match self
                    .store
                    .list_server_run_events(
                        &run.run_id,
                        0,
                        if process_listing { 50 } else { limit },
                    )
                    .await
                {
                    Ok(mut run_events) => events.append(&mut run_events),
                    Err(error) => {
                        return Some(effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error.to_string(),
                        ));
                    }
                }
            }
            let service_rows = match self.store.list_named_projections("service_registry").await {
                Ok(rows) => rows,
                Err(error) => {
                    return Some(effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    ));
                }
            };
            let services = service_rows
                .into_iter()
                .map(|row| Value::Object(row.payload))
                .collect::<Vec<_>>();
            let service_event_rows = if process_listing {
                match self
                    .store
                    .replay_raw_events("workflow", 0, usize::MAX)
                    .await
                {
                    Ok(rows) => rows
                        .into_iter()
                        .map(|event| {
                            (
                                event.seq,
                                event.entity_kind,
                                event.entity_id,
                                event.op,
                                event.payload_json,
                            )
                        })
                        .collect(),
                    Err(error) => {
                        return Some(effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error.to_string(),
                        ));
                    }
                }
            } else {
                Vec::new()
            };
            let response = operational_effect(
                request,
                path,
                runs,
                lanes,
                events,
                services,
                service_event_rows,
            );
            if path == "/api/workflow/operator/dashboard" {
                let response = operator_dashboard_with_capabilities(response, {
                    let capability_state = self
                        .capabilities
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    capability_snapshot(&request.principal, &capability_state)
                });
                return Some(operator_dashboard_with_inbox(response, dashboard_inbox));
            }
            return Some(response);
        }
        let Some((_run_id, tail)) = runtime_run_route(&request.path_and_query) else {
            return Some(unavailable_effect((*request).clone()));
        };
        let tail = tail.iter().map(String::as_str).collect::<Vec<_>>();
        if request.method == "GET"
            && (tail.is_empty()
                || (tail.as_slice() == ["events", "poll"]
                    && request.path_and_query.starts_with("/api/workflow/runs/"))
                || (tail.as_slice() == ["steps"]
                    && request.path_and_query.starts_with("/api/workflow/runs/"))
                || is_runtime_inspection_tail(&tail))
        {
            // PYTHON_PARITY_NOTE_V1: checkpoint/replay/step reads require workflow scope;
            // python=kogwistar/server/chat_api.py#get_checkpoint and #replay_run
            let required_namespace = if is_runtime_inspection_tail(&tail) {
                "workflow"
            } else {
                runtime_run_namespace(&request.path_and_query).unwrap_or("workflow")
            };
            if !principal_strings(&request.principal, "ns")
                .iter()
                .any(|namespace| namespace == "*" || namespace == required_namespace)
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    format!("Run reads require {required_namespace} namespace"),
                ));
            }
            if !capability_allowed(
                request,
                &self.capabilities,
                "workflow.run.read",
                &["workflow.run.read"],
            ) {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading workflow runs requires workflow.run.read capability",
                ));
            }
        }
        // PYTHON_PARITY_NOTE_V1: authorize workflow cancel scope before lookup; python=kogwistar/server/runtime_api.py#create_runtime_router.cancel_workflow_run
        if request.method == "POST" && tail == ["cancel"] {
            let required_namespace =
                runtime_run_namespace(&request.path_and_query).unwrap_or("workflow");
            if !principal_strings(&request.principal, "ns")
                .iter()
                .any(|namespace| namespace == "*" || namespace == required_namespace)
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    format!("Cancelling runs requires {required_namespace} namespace"),
                ));
            }
        }
        if request.method == "GET" && tail == ["evidence"] {
            let namespaces = principal_strings(&request.principal, "ns");
            if !namespaces
                .iter()
                .any(|namespace| matches!(namespace.as_str(), "*" | "workflow"))
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    "Run evidence reads require workflow namespace",
                ));
            }
            for (action, message) in [
                (
                    "workflow.run.read",
                    "Reading run evidence requires workflow.run.read capability",
                ),
                (
                    "project_view",
                    "Reading run evidence snapshots requires project_view capability",
                ),
            ] {
                if !capability_allowed(request, &self.capabilities, action, &[action]) {
                    return Some(effect_error(
                        StatusCode::FORBIDDEN,
                        "KOGWISTAR_CAPABILITY_FORBIDDEN",
                        message,
                    ));
                }
            }
        }
        if request.method == "GET" && tail == ["lineage"] {
            let namespaces = principal_strings(&request.principal, "ns");
            if !namespaces
                .iter()
                .any(|namespace| matches!(namespace.as_str(), "*" | "workflow"))
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    "Workflow lineage reads require workflow namespace",
                ));
            }
            if !capability_allowed(
                request,
                &self.capabilities,
                "workflow.run.read",
                &["workflow.run.read"],
            ) {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading workflow run lineage requires workflow.run.read capability",
                ));
            }
        }
        // PYTHON_PARITY_NOTE_V1: resume-contract reads require workflow.run.read before run lookup; python=kogwistar/server/chat_service.py#ChatRunService.resume_contract
        if request.method == "GET" && tail == ["resume-contract"] {
            if !principal_strings(&request.principal, "ns")
                .iter()
                .any(|namespace| namespace == "*" || namespace == "workflow")
            {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    "Resume-contract reads require workflow namespace",
                ));
            }
            if !capability_allowed(
                request,
                &self.capabilities,
                "workflow.run.read",
                &["workflow.run.read"],
            ) {
                return Some(effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading resume contract requires workflow.run.read capability",
                ));
            }
        }
        None
    }
}

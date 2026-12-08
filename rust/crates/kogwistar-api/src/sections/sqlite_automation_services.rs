// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-api/src/sections/sqlite_automation_services.rs; python=kogwistar/server/chat_service.py
// SQLite automation, syscall, and service-control operations.
// Python counterparts: ServiceSupervisor in server/service_daemon.py and
// runtime_api service operations.
impl SqliteRunApplicationService {
    async fn syscall_resume_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        let input = match syscall_input(request, "resume") {
            Ok(input) => input,
            Err(response) => return response,
        };
        let response = if !syscall_allowed(
            request,
            &self.capabilities,
            "resume",
            true,
            &["workflow.run.write"],
        ) {
            syscall_forbidden("resume")
        } else if let Some(run_id) = input.args.get("run_id").and_then(Value::as_str) {
            let nested = ApiEffectRequest {
                contract_version: request.contract_version,
                method: "POST".to_owned(),
                path_and_query: format!("/api/workflow/runs/{run_id}/resume?wait_for_completion=true"),
                body: resume_syscall_args(&input.args),
                principal: request.principal.clone(),
            };
            let resumed = ApplicationService::execute(self, nested).await;
            syscall_result(&input.version, "resume", resumed)
        } else {
            effect_error(
                StatusCode::BAD_REQUEST,
                "KOGWISTAR_INVALID_REQUEST",
                "run_id is required",
            )
        };
        syscall_audit(
            &self.capabilities,
            &input.version,
            "resume",
            syscall_audit_status(&response),
        );
        response
    }

    fn syscall_effect(&self, request: &ApiEffectRequest, op: &str) -> ApiEffectResponse {
        let input = match syscall_input(request, op) {
            Ok(input) => input,
            Err(response) => return response,
        };
        let response = match op {
            "spawn_process" => {
                if !syscall_allowed(
                    request,
                    &self.capabilities,
                    op,
                    true,
                    &["spawn_process", "workflow.run.write"],
                ) {
                    syscall_forbidden(op)
                } else {
                    let delegated_args = match prepare_delegated_run_args(
                        &Value::Object(input.args.clone()),
                        &request.principal,
                        &self.capabilities,
                    ) {
                        Ok(value) => value,
                        Err(error) => {
                            return effect_error(
                                StatusCode::UNPROCESSABLE_ENTITY,
                                "KOGWISTAR_INVALID_DELEGATION",
                                error,
                            );
                        }
                    };
                    let nested = ApiEffectRequest {
                        contract_version: request.contract_version,
                        method: "POST".to_owned(),
                        path_and_query: "/api/workflow/runs".to_owned(),
                        body: serde_json::to_vec(&delegated_args)
                            .expect("delegated syscall args serialize"),
                        principal: delegated_child_principal(&request.principal, &delegated_args),
                    };
                    syscall_result(&input.version, op, self.submit_run(&nested))
                }
            }
            "terminate_process" => {
                if !syscall_allowed(
                    request,
                    &self.capabilities,
                    op,
                    true,
                    &["workflow.run.write"],
                ) {
                    syscall_forbidden(op)
                } else if let Some(run_id) = input.args.get("run_id").and_then(Value::as_str) {
                    match self.store.get_server_run(run_id) {
                        Ok(Some(run))
                            if matches!(run.status.as_str(), "succeeded" | "failed" | "cancelled") =>
                        {
                            syscall_result(
                                &input.version,
                                op,
                                json_effect(StatusCode::ACCEPTED, server_run_value(run)),
                            )
                        }
                        Ok(Some(_)) => match self.store.append_server_run_event(
                            run_id,
                            "run.cancelling",
                            json!({"run_id": run_id, "status": "cancelling"}).to_string(),
                        ) {
                            Ok(_) => match self.store.request_server_run_cancel(run_id) {
                                Ok(()) => match self.store.get_server_run(run_id) {
                                    Ok(Some(run)) => syscall_result(
                                        &input.version,
                                        op,
                                        json_effect(
                                            StatusCode::ACCEPTED,
                                            server_run_value(run),
                                        ),
                                    ),
                                    Ok(None) => effect_error(
                                        StatusCode::NOT_FOUND,
                                        "KOGWISTAR_RUN_NOT_FOUND",
                                        format!("Unknown run_id: {run_id}"),
                                    ),
                                    Err(error) => effect_error(
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        "KOGWISTAR_STORE_ERROR",
                                        error.to_string(),
                                    ),
                                },
                                Err(error) => effect_error(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    "KOGWISTAR_STORE_ERROR",
                                    error.to_string(),
                                ),
                            },
                            Err(error) => effect_error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "KOGWISTAR_STORE_ERROR",
                                error.to_string(),
                            ),
                        },
                        Ok(None) => effect_error(
                            StatusCode::NOT_FOUND,
                            "KOGWISTAR_RUN_NOT_FOUND",
                            format!("Unknown run_id: {run_id}"),
                        ),
                        Err(error) => effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error.to_string(),
                        ),
                    }
                } else {
                    effect_error(
                        StatusCode::NOT_FOUND,
                        "KOGWISTAR_INVALID_REQUEST",
                        "run_id is required",
                    )
                }
            }
            "checkpoint" => {
                if !syscall_allowed(
                    request,
                    &self.capabilities,
                    op,
                    false,
                    &["workflow.run.read"],
                ) {
                    syscall_forbidden(op)
                } else if let (Some(run_id), Some(step_seq)) = (
                    input.args["run_id"].as_str(),
                    syscall_step_seq(&input.args["step_seq"]),
                ) {
                    match self.store.list_server_run_events(run_id, 0, 100_000) {
                        Ok(events) => syscall_result(
                            &input.version,
                            op,
                            runtime_inspection_effect(
                                request,
                                run_id,
                                &["checkpoints", &step_seq.to_string()],
                                events,
                            ),
                        ),
                        Err(error) => effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error.to_string(),
                        ),
                    }
                } else {
                    effect_error(
                        StatusCode::BAD_REQUEST,
                        "KOGWISTAR_INVALID_REQUEST",
                        "run_id and integer step_seq are required",
                    )
                }
            }
            "receive_message" => {
                if !syscall_allowed_in_namespace(
                    request,
                    &self.capabilities,
                    op,
                    false,
                    &["read_graph"],
                    "conversation",
                ) {
                    syscall_forbidden(op)
                } else {
                    unavailable_effect(request.clone())
                }
            }
            "mount_memory" => {
                if !syscall_allowed_in_namespace(
                    request,
                    &self.capabilities,
                    op,
                    false,
                    &["project_view"],
                    "conversation",
                ) {
                    syscall_forbidden(op)
                } else {
                    unavailable_effect(request.clone())
                }
            }
            "project_view" => {
                if !syscall_allowed(
                    request,
                    &self.capabilities,
                    op,
                    false,
                    &["read_security_scope", "project_view"],
                ) {
                    syscall_forbidden(op)
                } else {
                    let runs = match self.store.list_server_runs(None, None, None, 10_000) {
                        Ok(runs) => runs,
                        Err(error) => {
                            return effect_error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "KOGWISTAR_STORE_ERROR",
                                error.to_string(),
                            );
                        }
                    };
                    let lanes = match self.store.list_projected_lane_messages(LaneMessageFilter {
                        namespace: Some("workflow".to_owned()),
                        limit: 10_000,
                        ..LaneMessageFilter::default()
                    }) {
                        Ok(lanes) => lanes,
                        Err(error) => {
                            return effect_error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "KOGWISTAR_STORE_ERROR",
                                error.to_string(),
                            );
                        }
                    };
                    let mut events = Vec::new();
                    for run in &runs {
                        match self.store.list_server_run_events(&run.run_id, 0, 200) {
                            Ok(mut run_events) => events.append(&mut run_events),
                            Err(error) => {
                                return effect_error(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    "KOGWISTAR_STORE_ERROR",
                                    error.to_string(),
                                );
                            }
                        }
                    }
                    let service_rows = match self.store.list_named_projections("service_registry") {
                        Ok(rows) => rows,
                        Err(error) => {
                            return effect_error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "KOGWISTAR_STORE_ERROR",
                                error.to_string(),
                            );
                        }
                    };
                    let services = service_rows
                        .into_iter()
                        .map(|row| Value::Object(row.payload))
                        .collect::<Vec<_>>();
                    syscall_result(
                        &input.version,
                        op,
                        operational_effect(
                            request,
                            "/api/workflow/resources",
                            runs,
                            lanes,
                            events,
                            services,
                            Vec::new(),
                        ),
                    )
                }
            }
            "resume" => {
                if !syscall_allowed(
                    request,
                    &self.capabilities,
                    op,
                    true,
                    &["workflow.run.write"],
                ) {
                    syscall_forbidden(op)
                } else if let Some(run_id) = input.args.get("run_id").and_then(Value::as_str) {
                    let nested = ApiEffectRequest {
                        contract_version: request.contract_version,
                        method: "POST".to_owned(),
                        path_and_query: format!("/api/workflow/runs/{run_id}/resume"),
                        body: resume_syscall_args(&input.args),
                        principal: request.principal.clone(),
                    };
                    syscall_result(&input.version, op, self.resume_runtime_run(run_id, &nested))
                } else {
                    effect_error(
                        StatusCode::NOT_FOUND,
                        "KOGWISTAR_INVALID_REQUEST",
                        "run_id is required",
                    )
                }
            }
            "request_approval" => {
                request_approval_syscall_effect(request, &self.capabilities, &input)
            }
            _ => unavailable_effect(request.clone()),
        };
        syscall_audit(
            &self.capabilities,
            &input.version,
            op,
            syscall_audit_status(&response),
        );
        response
    }

    fn trigger_service(&self, request: &ApiEffectRequest, service_id: &str) -> ApiEffectResponse {
        if !capability_allowed(
            request,
            &self.capabilities,
            "service.manage",
            &["service.manage"],
        ) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Triggering service requires service.manage capability",
            );
        }
        let mut input: ServiceTriggerInput = match serde_json::from_slice(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error.to_string(),
                );
            }
        };
        if let Err(error) = validate_service_trigger(&mut input) {
            return effect_error(StatusCode::BAD_REQUEST, "KOGWISTAR_INVALID_REQUEST", error);
        }
        let timestamp = now_ms();
        let now_seconds = (timestamp / 1000) as i64;
        let max_queue = self.max_queue;
        let outcome = self.store.transaction(|uow| {
            let current = uow
                .get_named_projection("service_registry", service_id)?
                .ok_or_else(|| {
                    kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(
                        "KOGWISTAR_SERVICE_NOT_FOUND".to_owned(),
                    )
                })?;
            let current_value = Value::Object(current.payload);
            if let Some(run_id) = current_value["current_child_run_id"]
                .as_str()
                .filter(|value| !value.is_empty())
                && let Some(run) = uow.get_server_run(run_id)?
                && !matches!(run.status.as_str(), "succeeded" | "failed" | "cancelled")
            {
                return Ok(Some(current_value));
            }
            let history = uow.replay_raw_events("workflow", 0, usize::MAX)?;
            let definition = latest_service_definition(
                history.into_iter().map(|event| {
                    (
                        event.seq,
                        event.entity_kind,
                        event.entity_id,
                        event.op,
                        event.payload_json,
                    )
                }),
                service_id,
            )
            .ok_or_else(|| {
                kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(
                    "KOGWISTAR_SERVICE_NOT_FOUND".to_owned(),
                )
            })?;
            if service_trigger_is_suppressed(
                &definition,
                &current_value,
                &input.trigger_type,
                timestamp,
            ) {
                return Ok(Some(current_value));
            }
            let (target_kind, target_config) =
                service_definition_runtime(&definition).map_err(|message| {
                    kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(message.to_owned())
                })?;
            let target_ref = definition["properties"]["target_ref"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            let mut run_id = None;
            if target_kind == "workflow" {
                let active_count = ["pending", "claimed"]
                    .into_iter()
                    .map(|status| {
                        uow.list_projected_lane_messages(&LaneMessageFilter {
                            namespace: Some("workflow".to_owned()),
                            inbox_id: Some("workflow-runtime".to_owned()),
                            status: Some(status.to_owned()),
                            limit: max_queue,
                            ..LaneMessageFilter::default()
                        })
                        .map(|lanes| lanes.len())
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .sum::<usize>();
                if active_count >= max_queue {
                    return Ok(None);
                }
                let target = target_config.as_object().cloned().unwrap_or_default();
                let conversation_id = input
                    .payload
                    .get("conversation_id")
                    .and_then(Value::as_str)
                    .or_else(|| target.get("conversation_id").and_then(Value::as_str))
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("svc:{service_id}"));
                let turn_node_id = input
                    .payload
                    .get("turn_node_id")
                    .and_then(Value::as_str)
                    .or_else(|| target.get("turn_node_id").and_then(Value::as_str))
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("wf_turn|{}", uuid::Uuid::new_v4()));
                let user_id = input
                    .payload
                    .get("user_id")
                    .and_then(Value::as_str)
                    .or_else(|| target.get("user_id").and_then(Value::as_str))
                    .map(str::to_owned);
                let mut initial_state = target
                    .get("initial_state")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                if let Some(overrides) = input
                    .payload
                    .get("initial_state")
                    .and_then(Value::as_object)
                {
                    initial_state.extend(overrides.clone());
                }
                initial_state.remove("_rt_node_worker_identities");
                let created_run_id = uuid::Uuid::new_v4().to_string();
                let message_id = format!("lane|{}", uuid::Uuid::new_v4());
                let graph_projection = uow.get_named_projection("workflow_design", &target_ref)?;
                let graph_snapshot =
                    uow.get_workflow_design_snapshot(&target_ref, i64::MAX, 1)?;
                let graph_plan = exact_runtime_graph_plan(graph_projection, graph_snapshot.clone());
                if graph_plan.is_none()
                    && runtime_snapshot_declares_worker_identity(graph_snapshot.as_ref())
                {
                    return Err(kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(
                        "KOGWISTAR_INVALID_WORKER_IDENTITY".to_owned(),
                    ));
                }
                let runtime_routes = graph_plan
                    .as_ref()
                    .map(|plan| plan.routes.clone())
                    .unwrap_or_default();
                let join_node_ids = graph_plan
                    .as_ref()
                    .map(|plan| plan.join_node_ids.clone())
                    .unwrap_or_default();
                let start_join_mask = graph_plan
                    .as_ref()
                    .map(|plan| plan.start_join_mask)
                    .unwrap_or_default();
                let start_node_id = graph_plan
                    .as_ref()
                    .map(|plan| plan.start_node_id.clone())
                    .unwrap_or_else(|| "start".to_owned());
                let node_ops = graph_plan
                    .as_ref()
                    .map(|plan| plan.node_ops.clone())
                    .unwrap_or_default();
                let node_versions = graph_plan
                    .as_ref()
                    .map(|plan| plan.node_versions.clone())
                    .unwrap_or_default();
                let node_environment_ids = graph_plan
                    .as_ref()
                    .map(|plan| plan.node_environment_ids.clone())
                    .unwrap_or_default();
                let node_worker_identities = graph_plan
                    .as_ref()
                    .map(|plan| plan.node_worker_identities.clone())
                    .unwrap_or_default();
                let node_executor_targets = graph_plan
                    .as_ref()
                    .map(|plan| plan.node_executor_targets.clone())
                    .unwrap_or_default();
                let start_op = node_ops.get(&start_node_id).cloned();
                let start_op_version = node_versions.get(&start_node_id).cloned();
                let start_environment_id = node_environment_ids.get(&start_node_id).cloned();
                let start_worker_identity = node_worker_identities.get(&start_node_id).cloned();
                let start_executor_target = node_executor_targets.get(&start_node_id).cloned();
                if !runtime_routes.is_empty() {
                    initial_state.insert(
                        "_rt_routes".to_owned(),
                        serde_json::to_value(&runtime_routes)
                            .expect("static runtime routes serialize"),
                    );
                }
                if !node_ops.is_empty() {
                    initial_state.insert(
                        "_rt_node_ops".to_owned(),
                        serde_json::to_value(&node_ops).expect("runtime node ops serialize"),
                    );
                }
                if node_versions.values().any(|version| version != "v1") {
                    initial_state.insert(
                        "_rt_node_versions".to_owned(),
                        serde_json::to_value(&node_versions)
                            .expect("runtime node versions serialize"),
                    );
                }
                if !node_environment_ids.is_empty() {
                    initial_state.insert(
                        "_rt_node_environment_ids".to_owned(),
                        serde_json::to_value(&node_environment_ids)
                            .expect("runtime node environment ids serialize"),
                    );
                }
                if !node_worker_identities.is_empty() {
                    initial_state.insert(
                        "_rt_node_worker_identities".to_owned(),
                        serde_json::to_value(&node_worker_identities)
                            .expect("runtime node worker identities serialize"),
                    );
                }
                install_authoritative_node_executor_targets(
                    &mut initial_state,
                    &node_executor_targets,
                );
                let runtime_kind = target
                    .get("runtime_kind")
                    .and_then(Value::as_str)
                    .unwrap_or("sync");
                let worker_protocol = worker_protocol_for_runtime_kind(runtime_kind);
                initial_state.insert(
                    "_rt_worker_protocol".to_owned(),
                    Value::String(worker_protocol.to_owned()),
                );
                uow.create_server_run(ServerRunCreate {
                    run_id: created_run_id.clone(),
                    conversation_id: conversation_id.clone(),
                    workflow_id: target_ref.clone(),
                    user_id: user_id.clone(),
                    user_turn_node_id: turn_node_id.clone(),
                    status: "queued".to_owned(),
                })?;
                let created = uow.append_server_run_event(
                    &created_run_id,
                    "run.created",
                    json!({
                        "run_id": created_run_id,
                        "run_kind": "workflow_runtime",
                        "conversation_id": conversation_id,
                        "workflow_id": target_ref,
                        "status": "queued",
                        "turn_node_id": turn_node_id,
                        "implementation_attestation": runtime_implementation_attestation(runtime_kind),
                    })
                    .to_string(),
                )?;
                let priority_class = target
                    .get("priority_class")
                    .and_then(Value::as_str)
                    .unwrap_or("background");
                let mut payload = json!({
                    "contract_version": 1,
                    "kind": "workflow.run.execute",
                    "run_id": created_run_id,
                    "workflow_id": target_ref,
                    "conversation_id": conversation_id,
                    "turn_node_id": turn_node_id,
                    "user_id": user_id,
                    "initial_state": initial_state,
                    "priority_class": priority_class,
                    "token_budget": target.get("token_budget"),
                    "time_budget_ms": target.get("time_budget_ms"),
                    "runtime_kind": runtime_kind,
                    "worker_protocol": worker_protocol,
                    "join_node_ids": join_node_ids,
                    "start_join_mask": start_join_mask,
                    "start_node_id": start_node_id,
                    "op": start_op,
                    "runtime_routes": runtime_routes,
                    "expected_event_seq": created.seq,
                });
                if let Some(version) = start_op_version.filter(|version| version != "v1") {
                    payload["op_version"] = json!(version);
                }
                if let Some(environment_id) = start_environment_id.as_ref() {
                    payload["op_environment_id"] = json!(environment_id);
                }
                if let Some(identity) = start_worker_identity.as_ref() {
                    payload["required_worker_identity"] = identity.clone();
                }
                add_executor_target(
                    &mut payload,
                    start_op.as_deref().unwrap_or("noop"),
                    start_executor_target.as_deref(),
                );
                uow.project_lane_message(NewProjectedLaneMessage {
                    message_id,
                    namespace: "workflow".to_owned(),
                    purpose: "system".to_owned(),
                    inbox_id: "workflow-runtime".to_owned(),
                    conversation_id,
                    recipient_id: runtime_worker_recipient_for_operation(
                        start_op.as_deref().unwrap_or("noop"),
                        start_environment_id.as_deref(),
                        start_executor_target.as_deref(),
                        start_worker_identity.as_ref(),
                    ),
                    sender_id: "rust-scheduler".to_owned(),
                    msg_type: "workflow.run.execute".to_owned(),
                    status: "pending".to_owned(),
                    created_at: now_seconds,
                    available_at: now_seconds,
                    run_id: Some(created_run_id.clone()),
                    step_id: Some(start_node_id),
                    correlation_id: Some(created_run_id.clone()),
                    payload_json: Some(payload.to_string()),
                    error_json: None,
                })?;
                run_id = Some(created_run_id);
            }
            let mut triggered_payload = input.payload.clone();
            triggered_payload.insert("trigger_type".to_owned(), json!(input.trigger_type));
            for (event_type, payload) in [
                (
                    "service.starting",
                    json!({"trigger_type": input.trigger_type}),
                ),
                ("service.triggered", Value::Object(triggered_payload)),
            ] {
                let (entity_id, event) =
                    service_event_node(service_id, event_type, &payload, timestamp);
                uow.append_raw_entity_event(
                    "workflow",
                    SqliteNewRawEntityEvent {
                        event_id: uuid::Uuid::new_v4().to_string(),
                        entity_kind: "node".to_owned(),
                        entity_id,
                        op: "ADD".to_owned(),
                        payload_json: event.to_string(),
                    },
                )?;
            }
            if let Some(run_id) = &run_id {
                let (entity_id, event) = service_event_node(
                    service_id,
                    "service.run_spawned",
                    &json!({
                        "trigger_type": input.trigger_type,
                        "run_id": run_id,
                        "workflow_id": target_ref,
                    }),
                    timestamp,
                );
                uow.append_raw_entity_event(
                    "workflow",
                    SqliteNewRawEntityEvent {
                        event_id: uuid::Uuid::new_v4().to_string(),
                        entity_kind: "node".to_owned(),
                        entity_id,
                        op: "ADD".to_owned(),
                        payload_json: event.to_string(),
                    },
                )?;
            }
            let history = uow.replay_raw_events("workflow", 0, usize::MAX)?;
            let projections = service_projection_values(history.into_iter().map(|event| {
                (
                    event.seq,
                    event.entity_kind,
                    event.entity_id,
                    event.op,
                    event.payload_json,
                )
            }))
            .map_err(kogwistar_store_sqlite::SqliteStoreError::TransactionAborted)?;
            let (last_seq, projection) = projections.get(service_id).ok_or_else(|| {
                kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(
                    "KOGWISTAR_SERVICE_TRIGGER_INVALID".to_owned(),
                )
            })?;
            uow.replace_named_projection(
                "service_registry",
                service_id,
                service_projection_write(*last_seq, projection),
            )?;
            Ok(Some(projection.clone()))
        });
        match outcome {
            Ok(Some(projection)) => json_effect(StatusCode::OK, projection),
            Ok(None) => effect_error(
                StatusCode::TOO_MANY_REQUESTS,
                "KOGWISTAR_QUEUE_FULL",
                "workflow runtime queue is full",
            ),
            Err(error) if error.to_string().contains("KOGWISTAR_SERVICE_NOT_FOUND") => {
                effect_error(
                    StatusCode::NOT_FOUND,
                    "KOGWISTAR_SERVICE_NOT_FOUND",
                    format!("Unknown service_id: {service_id}"),
                )
            }
            Err(error) => effect_error(
                StatusCode::CONFLICT,
                "KOGWISTAR_SERVICE_TRIGGER_CONFLICT",
                error.to_string(),
            ),
        }
    }

    fn declare_service(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        if !capability_allowed(
            request,
            &self.capabilities,
            "service.manage",
            &["service.manage"],
        ) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Declaring service requires service.manage capability",
            );
        }
        let mut input: ServiceDeclareInput = match serde_json::from_slice(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error.to_string(),
                );
            }
        };
        if let Err(error) = validate_service_declare(&mut input) {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error,
            );
        }
        let timestamp = now_ms();
        let service_id = input.service_id.clone();
        let outcome = self.store.transaction(|uow| {
            let (definition_id, definition) = service_definition_node(&input, timestamp);
            uow.append_raw_entity_event(
                "workflow",
                SqliteNewRawEntityEvent {
                    event_id: uuid::Uuid::new_v4().to_string(),
                    entity_kind: "node".to_owned(),
                    entity_id: definition_id,
                    op: "ADD".to_owned(),
                    payload_json: definition.to_string(),
                },
            )?;
            let lifecycle_type = if input.enabled {
                "service.enabled"
            } else {
                "service.stopped"
            };
            let (event_id, event) = service_event_node(
                &service_id,
                lifecycle_type,
                &json!({"enabled": input.enabled, "autostart": input.autostart}),
                timestamp,
            );
            uow.append_raw_entity_event(
                "workflow",
                SqliteNewRawEntityEvent {
                    event_id: uuid::Uuid::new_v4().to_string(),
                    entity_kind: "node".to_owned(),
                    entity_id: event_id,
                    op: "ADD".to_owned(),
                    payload_json: event.to_string(),
                },
            )?;
            if input.enabled {
                let (event_id, event) = service_event_node(
                    &service_id,
                    "service.degraded",
                    &json!({"health_status": "degraded"}),
                    timestamp,
                );
                uow.append_raw_entity_event(
                    "workflow",
                    SqliteNewRawEntityEvent {
                        event_id: uuid::Uuid::new_v4().to_string(),
                        entity_kind: "node".to_owned(),
                        entity_id: event_id,
                        op: "ADD".to_owned(),
                        payload_json: event.to_string(),
                    },
                )?;
            }
            let history = uow.replay_raw_events("workflow", 0, usize::MAX)?;
            let projections = service_projection_values(history.into_iter().map(|event| {
                (
                    event.seq,
                    event.entity_kind,
                    event.entity_id,
                    event.op,
                    event.payload_json,
                )
            }))
            .map_err(kogwistar_store_sqlite::SqliteStoreError::TransactionAborted)?;
            let (last_seq, projection) = projections.get(&service_id).ok_or_else(|| {
                kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(
                    "KOGWISTAR_SERVICE_DECLARATION_INVALID".to_owned(),
                )
            })?;
            uow.replace_named_projection(
                "service_registry",
                &service_id,
                service_projection_write(*last_seq, projection),
            )?;
            Ok(projection.clone())
        });
        match outcome {
            Ok(projection) => json_effect(StatusCode::OK, projection),
            Err(error) => effect_error(
                StatusCode::CONFLICT,
                "KOGWISTAR_SERVICE_DECLARATION_CONFLICT",
                error.to_string(),
            ),
        }
    }

    fn record_service_heartbeat(
        &self,
        request: &ApiEffectRequest,
        service_id: &str,
    ) -> ApiEffectResponse {
        #[derive(Deserialize)]
        struct HeartbeatInput {
            instance_id: String,
            #[serde(default)]
            payload: serde_json::Map<String, Value>,
        }
        if !capability_allowed(
            request,
            &self.capabilities,
            "service.heartbeat",
            &["service.heartbeat", "service.manage"],
        ) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Recording service heartbeat requires service.heartbeat capability",
            );
        }
        let input: HeartbeatInput = match serde_json::from_slice::<HeartbeatInput>(&request.body) {
            Ok(value) if !value.instance_id.trim().is_empty() => value,
            Ok(_) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    "instance_id must not be empty",
                );
            }
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error.to_string(),
                );
            }
        };
        let timestamp = now_ms();
        let outcome = self.store.transaction(|uow| {
            let current = uow
                .get_named_projection("service_registry", service_id)?
                .ok_or_else(|| {
                    kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(
                        "KOGWISTAR_SERVICE_NOT_FOUND".to_owned(),
                    )
                })?;
            let mut projection = Value::Object(current.payload);
            let previous_health = projection["health_status"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            let previous_error = projection["last_error"].clone();
            let next_error = input
                .payload
                .get("last_error")
                .cloned()
                .unwrap_or(Value::Null);
            projection["instance_id"] = json!(input.instance_id);
            projection["last_heartbeat_ms"] = json!(timestamp);
            projection["lifecycle_status"] = json!("healthy");
            projection["health_status"] = json!("healthy");
            projection["updated_at_ms"] = json!(timestamp);
            projection["last_error"] = if next_error.is_null() {
                Value::Null
            } else {
                json!(next_error.as_str().unwrap_or_default())
            };
            let mut last_seq = current.last_authoritative_seq;
            if matches!(previous_health.as_str(), "degraded" | "failed" | "stopped") {
                let (entity_id, event) = service_event_node(
                    service_id,
                    "service.healthy",
                    &json!({
                        "health_status": "healthy",
                        "instance_id": input.instance_id,
                    }),
                    timestamp,
                );
                last_seq = uow
                    .append_raw_entity_event(
                        "workflow",
                        SqliteNewRawEntityEvent {
                            event_id: uuid::Uuid::new_v4().to_string(),
                            entity_kind: "node".to_owned(),
                            entity_id,
                            op: "ADD".to_owned(),
                            payload_json: event.to_string(),
                        },
                    )?
                    .event
                    .seq;
            }
            if previous_error != projection["last_error"] && !projection["last_error"].is_null() {
                let (entity_id, event) = service_event_node(
                    service_id,
                    "service.error_changed",
                    &json!({
                        "instance_id": input.instance_id,
                        "last_error": projection["last_error"],
                    }),
                    timestamp,
                );
                last_seq = uow
                    .append_raw_entity_event(
                        "workflow",
                        SqliteNewRawEntityEvent {
                            event_id: uuid::Uuid::new_v4().to_string(),
                            entity_kind: "node".to_owned(),
                            entity_id,
                            op: "ADD".to_owned(),
                            payload_json: event.to_string(),
                        },
                    )?
                    .event
                    .seq;
            }
            uow.replace_named_projection(
                "service_registry",
                service_id,
                service_projection_write(last_seq, &projection),
            )?;
            Ok(projection)
        });
        match outcome {
            Ok(projection) => json_effect(StatusCode::OK, projection),
            Err(error) if error.to_string().contains("KOGWISTAR_SERVICE_NOT_FOUND") => {
                effect_error(
                    StatusCode::NOT_FOUND,
                    "KOGWISTAR_SERVICE_NOT_FOUND",
                    format!("Unknown service_id: {service_id}"),
                )
            }
            Err(error) => effect_error(
                StatusCode::CONFLICT,
                "KOGWISTAR_SERVICE_HEARTBEAT_CONFLICT",
                error.to_string(),
            ),
        }
    }

    fn set_service_enabled(
        &self,
        request: &ApiEffectRequest,
        service_id: &str,
        enabled: bool,
    ) -> ApiEffectResponse {
        if !capability_allowed(
            request,
            &self.capabilities,
            "service.manage",
            &["service.manage"],
        ) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Changing service lifecycle requires service.manage capability",
            );
        }
        let timestamp = now_ms();
        let outcome = self.store.transaction(|uow| {
            let history = uow.replay_raw_events("workflow", 0, usize::MAX)?;
            let definition = latest_service_definition(
                history.into_iter().map(|event| {
                    (
                        event.seq,
                        event.entity_kind,
                        event.entity_id,
                        event.op,
                        event.payload_json,
                    )
                }),
                service_id,
            )
            .ok_or_else(|| {
                kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(
                    "KOGWISTAR_SERVICE_NOT_FOUND".to_owned(),
                )
            })?;
            let (definition_id, definition, event_id, event) =
                service_enabled_nodes(definition, service_id, enabled, timestamp)
                    .map_err(kogwistar_store_sqlite::SqliteStoreError::TransactionAborted)?;
            uow.append_raw_entity_event(
                "workflow",
                SqliteNewRawEntityEvent {
                    event_id: uuid::Uuid::new_v4().to_string(),
                    entity_kind: "node".to_owned(),
                    entity_id: definition_id,
                    op: "ADD".to_owned(),
                    payload_json: definition.to_string(),
                },
            )?;
            uow.append_raw_entity_event(
                "workflow",
                SqliteNewRawEntityEvent {
                    event_id: uuid::Uuid::new_v4().to_string(),
                    entity_kind: "node".to_owned(),
                    entity_id: event_id,
                    op: "ADD".to_owned(),
                    payload_json: event.to_string(),
                },
            )?;
            let history = uow.replay_raw_events("workflow", 0, usize::MAX)?;
            let projections = service_projection_values(history.into_iter().map(|event| {
                (
                    event.seq,
                    event.entity_kind,
                    event.entity_id,
                    event.op,
                    event.payload_json,
                )
            }))
            .map_err(kogwistar_store_sqlite::SqliteStoreError::TransactionAborted)?;
            let (last_seq, projection) = projections.get(service_id).ok_or_else(|| {
                kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(
                    "KOGWISTAR_SERVICE_NOT_FOUND".to_owned(),
                )
            })?;
            if enabled {
                let (lifecycle_status, health_status) =
                    if projection["restart_not_before_ms"] != Value::Null
                        || projection["lifecycle_status"].as_str() == Some("restarting")
                    {
                        ("restarting", "degraded")
                    } else if projection["current_child_status"].as_str() == Some("queued") {
                        ("starting", "healthy")
                    } else if projection["current_child_status"].as_str() == Some("running") {
                        ("healthy", "healthy")
                    } else {
                        let heartbeat_is_fresh = projection["last_heartbeat_ms"]
                            .as_i64()
                            .is_some_and(|heartbeat| {
                                timestamp as i64 - heartbeat
                                    <= projection["heartbeat_ttl_ms"].as_i64().unwrap_or(60_000)
                            });
                        if heartbeat_is_fresh {
                            ("healthy", "healthy")
                        } else {
                            ("degraded", "degraded")
                        }
                    };
                if projection["lifecycle_status"].as_str() != Some(lifecycle_status) {
                    let (health_event_id, health_event) = service_event_node(
                        service_id,
                        &format!("service.{lifecycle_status}"),
                        &json!({"health_status": health_status}),
                        timestamp,
                    );
                    uow.append_raw_entity_event(
                        "workflow",
                        SqliteNewRawEntityEvent {
                            event_id: uuid::Uuid::new_v4().to_string(),
                            entity_kind: "node".to_owned(),
                            entity_id: health_event_id,
                            op: "ADD".to_owned(),
                            payload_json: health_event.to_string(),
                        },
                    )?;
                    let history = uow.replay_raw_events("workflow", 0, usize::MAX)?;
                    let projections = service_projection_values(history.into_iter().map(|event| {
                        (
                            event.seq,
                            event.entity_kind,
                            event.entity_id,
                            event.op,
                            event.payload_json,
                        )
                    }))
                    .map_err(kogwistar_store_sqlite::SqliteStoreError::TransactionAborted)?;
                    let (reconciled_seq, reconciled_projection) =
                        projections.get(service_id).ok_or_else(|| {
                            kogwistar_store_sqlite::SqliteStoreError::TransactionAborted(
                                "KOGWISTAR_SERVICE_NOT_FOUND".to_owned(),
                            )
                        })?;
                    uow.replace_named_projection(
                        "service_registry",
                        service_id,
                        service_projection_write(*reconciled_seq, reconciled_projection),
                    )?;
                    return Ok(reconciled_projection.clone());
                }
            }
            uow.replace_named_projection(
                "service_registry",
                service_id,
                service_projection_write(*last_seq, projection),
            )?;
            Ok(projection.clone())
        });
        match outcome {
            Ok(projection) => json_effect(StatusCode::OK, projection),
            Err(error) if error.to_string().contains("KOGWISTAR_SERVICE_NOT_FOUND") => {
                effect_error(
                    StatusCode::NOT_FOUND,
                    "KOGWISTAR_SERVICE_NOT_FOUND",
                    format!("Unknown service_id: {service_id}"),
                )
            }
            Err(error) => effect_error(
                StatusCode::CONFLICT,
                "KOGWISTAR_SERVICE_MUTATION_CONFLICT",
                error.to_string(),
            ),
        }
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-api/src/sections/sqlite_automation_services.rs#repair_service_projections; python=kogwistar/server/chat_service.py#ChatRunService.repair_service_projections
    fn repair_service_projections(
        &self,
        request: &ApiEffectRequest,
        service_id: Option<&str>,
    ) -> ApiEffectResponse {
        if !capability_allowed(
            request,
            &self.capabilities,
            "service.manage",
            &["service.manage"],
        ) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Repairing service projections requires service.manage capability",
            );
        }
        let events = match self.store.replay_raw_events("workflow", 0, usize::MAX) {
            Ok(events) => events,
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error.to_string(),
                );
            }
        };
        let projections = match service_projection_values(events.into_iter().map(|event| {
            (
                event.seq,
                event.entity_kind,
                event.entity_id,
                event.op,
                event.payload_json,
            )
        })) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_SERVICE_HISTORY_INVALID",
                    error,
                );
            }
        };
        if let Some(service_id) = service_id {
            let Some((last_seq, projection)) = projections.get(service_id) else {
                return effect_error(
                    StatusCode::NOT_FOUND,
                    "KOGWISTAR_SERVICE_NOT_FOUND",
                    format!("Unknown service_id: {service_id}"),
                );
            };
            return match self.store.replace_named_projection(
                "service_registry",
                service_id,
                service_projection_write(*last_seq, projection),
            ) {
                Ok(()) => json_effect(
                    StatusCode::OK,
                    json!({"service_id": service_id, "projection": projection}),
                ),
                Err(error) => effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error.to_string(),
                ),
            };
        }
        let limit = query_integer(&request.path_and_query, "limit", 10_000).clamp(0, 10_000);
        let selected = projections
            .into_iter()
            .take(limit as usize)
            .collect::<Vec<_>>();
        let outcome = self.store.transaction(|uow| {
            for (service_id, (last_seq, projection)) in &selected {
                uow.replace_named_projection(
                    "service_registry",
                    service_id,
                    service_projection_write(*last_seq, projection),
                )?;
            }
            Ok(())
        });
        match outcome {
            Ok(()) => json_effect(
                StatusCode::OK,
                json!({
                    "repaired_service_ids": selected
                        .into_iter()
                        .map(|(service_id, _)| service_id)
                        .collect::<Vec<_>>(),
                }),
            ),
            Err(error) => effect_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "KOGWISTAR_STORE_ERROR",
                error.to_string(),
            ),
        }
    }

    fn execute_sync(&self, request: ApiEffectRequest) -> ApiEffectResponse {
        if request.method == "GET"
            && runtime_run_route(&request.path_and_query)
                .is_some_and(|(_, tail)| tail.as_slice() == ["evidence"])
        {
            let namespaces = principal_strings(&request.principal, "ns");
            if !namespaces
                .iter()
                .any(|namespace| matches!(namespace.as_str(), "*" | "workflow"))
            {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    "Run evidence reads require workflow namespace",
                );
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
                if !capability_allowed(&request, &self.capabilities, action, &[action]) {
                    return effect_error(
                        StatusCode::FORBIDDEN,
                        "KOGWISTAR_CAPABILITY_FORBIDDEN",
                        message,
                    );
                }
            }
            return effect_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED",
                "SQLite runtime metadata does not provide authoritative run evidence",
            );
        }
        if is_pending_server_cutover_route(&request.method, &request.path_and_query) {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_ROUTE_DEFERRED",
                "This route remains deferred to the Python application service",
            );
        }
        if request.method == "GET"
            && request.path_and_query.split('?').next() == Some("/api/workflow/tools/audit")
        {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED",
                "The SQLite application service does not provide Rust graph authority",
            );
        }
        if request.method == "GET" && conversation_transcript_id(&request.path_and_query).is_some()
        {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED",
                "The SQLite application service does not provide Rust graph authority",
            );
        }
        if request.method == "GET" && conversation_detail_id(&request.path_and_query).is_some() {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED",
                "The SQLite application service does not provide Rust graph authority",
            );
        }
        if request.method == "GET"
            && self.chroma_graph.is_none()
            && latest_snapshot_conversation_id(&request.path_and_query).is_some()
        {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED",
                "The SQLite application service does not provide Rust graph authority",
            );
        }
        if let Some(response) = visualization_shell_effect(&request) {
            return response;
        }
        if is_document_projection_route(&request.method, &request.path_and_query) {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_DOCUMENT_AUTHORITY_UNSUPPORTED",
                "The SQLite application service does not provide document projection authority",
            );
        }
        if request.method == "POST"
            && matches!(
                request.path_and_query.split('?').next(),
                Some(INTERNAL_GRAPH_FIND_EDGES_ROUTE)
                    | Some(INTERNAL_GRAPH_NEIGHBORS_ROUTE)
                    | Some(INTERNAL_GRAPH_VECTOR_QUERY_ROUTE)
                    | Some(INTERNAL_GRAPH_SHORTEST_PATH_ROUTE)
                    | Some(INTERNAL_GRAPH_K_HOP_ROUTE)
                    | Some(INTERNAL_CONVERSATION_TRANSCRIPT_ROUTE)
                    | Some(INTERNAL_CONVERSATION_CONTEXT_SNAPSHOT_ROUTE)
                    | Some(INTERNAL_GRAPH_MUTATIONS_ROUTE)
            )
        {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED",
                "The SQLite application service does not provide Rust graph authority",
            );
        }
        if let Some(response) = document_graph_validation_effect(&request) {
            return response;
        }
        if let Some(response) = capability_effect(&request, &self.capabilities) {
            return response;
        }
        if let Some(response) = syscall_read_effect(&request, &self.capabilities) {
            return response;
        }
        if request.method == "POST"
            && let Some(op) = syscall_operation(&request.path_and_query)
        {
            return self.syscall_effect(&request, &op);
        }
        if let Some(response) = designer_capabilities_effect(&request, &self.capabilities) {
            return response;
        }
        if let Some((workflow_id, route)) = workflow_design_route(&request.path_and_query) {
            return self.workflow_design_effect(&request, &workflow_id, route);
        }
        if let Some(response) = self.service_read(&request) {
            return response;
        }
        if request.method == "POST"
            && request.path_and_query.split('?').next() == Some("/api/workflow/services")
        {
            return self.declare_service(&request);
        }
        if request.method == "POST"
            && let Some(service_id) = service_trigger_route(&request.path_and_query)
        {
            return self.trigger_service(&request, &service_id);
        }
        if request.method == "POST"
            && let Some(service_id) = service_repair_route(&request.path_and_query)
        {
            return self.repair_service_projections(&request, service_id.as_deref());
        }
        if request.method == "POST"
            && let Some((service_id, enabled)) = service_enabled_route(&request.path_and_query)
        {
            return self.set_service_enabled(&request, &service_id, enabled);
        }
        if request.method == "POST"
            && let Some((service_id, action)) = request
                .path_and_query
                .split('?')
                .next()
                .and_then(|path| path.strip_prefix("/api/workflow/services/"))
                .and_then(|rest| rest.split_once('/'))
            && action == "heartbeat"
        {
            return self.record_service_heartbeat(&request, service_id);
        }
        if request.method == "POST"
            && let Some(run_id) = dead_letter_replay_run_id(&request.path_and_query)
        {
            return self.replay_dead_letter(&request, &run_id);
        }
        if request.method == "POST"
            && request.path_and_query.split('?').next()
                == Some("/api/workflow/messages/repair-orphans")
        {
            return self.repair_orphaned_messages(&request);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_RUNTIME_CLAIM_ROUTE {
            return self.claim_runtime_work(&request);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_RUNTIME_RESULTS_ROUTE {
            return self.apply_runtime_result(&request);
        }
        if request.method == "POST"
            && request.path_and_query == INTERNAL_RUNTIME_NATIVE_EXECUTE_ROUTE
        {
            return self.execute_native_runtime_step(&request);
        }
        if request.method == "POST"
            && request.path_and_query.split('?').next() == Some("/api/workflow/runs")
        {
            if !capability_allowed(
                &request,
                &self.capabilities,
                "spawn_process",
                &["spawn_process", "workflow.run.write"],
            ) {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Submitting workflow run requires spawn_process and workflow.run.write capabilities",
                );
            }
            return self.submit_run(&request);
        }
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
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_SCOPE_FORBIDDEN",
                    "Reading dead letters requires ro/rw role and workflow namespace",
                );
            }
            if path == "/api/workflow/dead-letters"
                && !capability_allowed(
                    &request,
                    &self.capabilities,
                    "project_view",
                    &["project_view"],
                )
            {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading dead letters requires project_view capability",
                );
            }
            if path == "/api/workflow/resources"
                && !capability_allowed(
                    &request,
                    &self.capabilities,
                    "read_security_scope",
                    &["read_security_scope", "project_view"],
                )
            {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading resource snapshot requires read_security_scope capability",
                );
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
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_SCOPE_FORBIDDEN",
                    "Reading budget data requires ro/rw role and workflow namespace",
                );
            }
            if matches!(
                path,
                "/api/workflow/budget" | "/api/workflow/budget/history"
            ) && !capability_allowed(
                &request,
                &self.capabilities,
                "project_view",
                &["project_view", "read_security_scope"],
            ) {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading budget data requires project_view and read_security_scope capabilities",
                );
            }
            // PYTHON_PARITY_NOTE_V1: scheduler timeline authorization precedes all operational store reads; python=kogwistar/server/chat_mcp.py#workflow_scheduler_timeline+kogwistar/server/chat_service.py#ChatRunService.list_scheduler_timeline; rust_test=rust/crates/kogwistar-api/src/tests/workflow_mutation_authorization.rs#workflow_scheduler_timeline_authorization_denies_before_store_reads; python_test=tests/mcp/test_chat_mcp_workflow_services.py#test_mcp_workflow_scheduler_timeline_denies_before_reads
            if path == "/api/workflow/scheduler/timeline"
                && (!matches!(principal_role(&request.principal).as_str(), "ro" | "rw")
                    || !principal_strings(&request.principal, "ns")
                        .iter()
                        .any(|namespace| namespace == "workflow" || namespace == "*"))
            {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_SCOPE_FORBIDDEN",
                    "Reading scheduler timeline requires ro/rw role and workflow namespace",
                );
            }
            if path == "/api/workflow/scheduler/timeline"
                && !capability_allowed(
                    &request,
                    &self.capabilities,
                    "project_view",
                    &["project_view"],
                )
            {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading scheduler timeline requires project_view capability",
                );
            }
            if process_listing
                && !capability_any_allowed(
                    &request,
                    &self.capabilities,
                    "project_view",
                    &["project_view", "workflow.run.read"],
                )
            {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading process table requires project_view or workflow.run.read capability",
                );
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
            let runs = match self.store.list_server_runs(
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
            ) {
                Ok(runs) => runs,
                Err(error) => {
                    return effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    );
                }
            };
            let lanes = match self.store.list_projected_lane_messages(LaneMessageFilter {
                namespace: Some(lane_namespace),
                limit: 10_000,
                ..LaneMessageFilter::default()
            }) {
                Ok(lanes) => lanes,
                Err(error) => {
                    return effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    );
                }
            };
            let mut events = Vec::new();
            for run in &runs {
                match self.store.list_server_run_events(
                    &run.run_id,
                    0,
                    if process_listing { 50 } else { limit },
                ) {
                    Ok(mut run_events) => events.append(&mut run_events),
                    Err(error) => {
                        return effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error.to_string(),
                        );
                    }
                }
            }
            let service_rows = match self.store.list_named_projections("service_registry") {
                Ok(rows) => rows,
                Err(error) => {
                    return effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    );
                }
            };
            let services = service_rows
                .into_iter()
                .map(|row| Value::Object(row.payload))
                .collect::<Vec<_>>();
            let service_event_rows = if process_listing {
                match self.store.replay_raw_events("workflow", 0, usize::MAX) {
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
                        return effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error.to_string(),
                        );
                    }
                }
            } else {
                Vec::new()
            };
            return operational_effect(
                &request,
                path,
                runs,
                lanes,
                events,
                services,
                service_event_rows,
            );
        }
        let Some((run_id, tail)) = runtime_run_route(&request.path_and_query) else {
            return unavailable_effect(request);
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
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    format!("Run reads require {required_namespace} namespace"),
                );
            }
            if !capability_allowed(
                &request,
                &self.capabilities,
                "workflow.run.read",
                &["workflow.run.read"],
            ) {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading workflow runs requires workflow.run.read capability",
                );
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
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    format!("Cancelling runs requires {required_namespace} namespace"),
                );
            }
        }
        if request.method == "GET" && tail == ["lineage"] {
            let namespaces = principal_strings(&request.principal, "ns");
            if !namespaces
                .iter()
                .any(|namespace| matches!(namespace.as_str(), "*" | "workflow"))
            {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    "Workflow lineage reads require workflow namespace",
                );
            }
            if !capability_allowed(
                &request,
                &self.capabilities,
                "workflow.run.read",
                &["workflow.run.read"],
            ) {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading workflow run lineage requires workflow.run.read capability",
                );
            }
        }
        // PYTHON_PARITY_NOTE_V1: resume-contract reads require workflow.run.read before run lookup; python=kogwistar/server/chat_service.py#ChatRunService.resume_contract
        if request.method == "GET" && tail == ["resume-contract"] {
            if !principal_strings(&request.principal, "ns")
                .iter()
                .any(|namespace| namespace == "*" || namespace == "workflow")
            {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_NAMESPACE_FORBIDDEN",
                    "Resume-contract reads require workflow namespace",
                );
            }
            if !capability_allowed(
                &request,
                &self.capabilities,
                "workflow.run.read",
                &["workflow.run.read"],
            ) {
                return effect_error(
                    StatusCode::FORBIDDEN,
                    "KOGWISTAR_CAPABILITY_FORBIDDEN",
                    "Reading resume contract requires workflow.run.read capability",
                );
            }
        }
        let run = match self.get_run(&run_id) {
            Ok(Some(run)) => run,
            Ok(None) => {
                return effect_error(
                    StatusCode::NOT_FOUND,
                    "KOGWISTAR_RUN_NOT_FOUND",
                    format!("Unknown run_id: {run_id}"),
                );
            }
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error,
                );
            }
        };
        // PYTHON_PARITY_NOTE_V1: non-terminal cancellation requires write capability; python=kogwistar/server/chat_service.py#ChatRunService.cancel_run
        if request.method == "POST"
            && tail == ["cancel"]
            && !matches!(run.status.as_str(), "succeeded" | "failed" | "cancelled")
            && !capability_allowed(
                &request,
                &self.capabilities,
                "workflow.run.write",
                &["workflow.run.write"],
            )
        {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Cancelling a non-terminal run requires workflow.run.write capability",
            );
        }
        if request.method == "GET" && tail == ["lineage"] {
            return effect_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED",
                "SQLite runtime metadata does not provide authoritative workflow graph lineage",
            );
        }
        if request.method == "GET" && is_runtime_inspection_tail(&tail) {
            return match self.store.list_server_run_events(&run_id, 0, 200_000) {
                Ok(events) => runtime_inspection_effect(&request, &run_id, &tail, events),
                Err(error) => effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error.to_string(),
                ),
            };
        }
        match (request.method.as_str(), tail.as_slice()) {
            ("GET", []) => json_effect(StatusCode::OK, server_run_value(run)),
            ("GET", ["events", "poll"]) => {
                let after_seq = query_integer(&request.path_and_query, "after_seq", 0);
                let limit = query_integer(&request.path_and_query, "limit", 500).clamp(1, 10_000);
                match self
                    .store
                    .list_server_run_events(&run_id, after_seq, limit as usize)
                {
                    Ok(events) => {
                        let mut body = json!({
                            "run_id": run_id,
                            "events": events.into_iter().map(server_run_event_value).collect::<Vec<_>>(),
                        });
                        if query_parameter_present(&request.path_and_query, "after_client_sequence")
                        {
                            let caller_id = authenticated_run_owner_id(&request.principal);
                            if caller_id.is_none() || run.user_id.as_deref() != caller_id {
                                return effect_error(
                                    StatusCode::FORBIDDEN,
                                    "KOGWISTAR_RUN_OWNER_FORBIDDEN",
                                    "transient run deltas are visible only to the run owner",
                                );
                            }
                            let after_client_sequence =
                                query_integer(&request.path_and_query, "after_client_sequence", 0)
                                    .max(0);
                            let client_deltas = match self.transient_run_deltas.list(
                                &run_id,
                                after_client_sequence,
                                limit as usize,
                            ) {
                                Ok(deltas) => deltas,
                                Err(error) => {
                                    return effect_error(
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        "KOGWISTAR_TRANSIENT_EVENT_ERROR",
                                        error,
                                    );
                                }
                            };
                            body["client_deltas"] = json!(client_deltas);
                        }
                        json_effect(StatusCode::OK, body)
                    }
                    Err(error) => effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    ),
                }
            }
            ("GET", ["events"]) => {
                let after_seq = query_integer(&request.path_and_query, "after_seq", 0);
                match self
                    .store
                    .list_server_run_events(&run_id, after_seq, 10_000)
                {
                    Ok(events) => {
                        let mut body = String::new();
                        for event in events {
                            let payload = serde_json::from_str::<Value>(&event.payload_json)
                                .unwrap_or_else(|_| json!({}));
                            let mut event_payload = json!({
                                "run_id": event.run_id,
                                "event_type": event.event_type,
                                "created_at_ms": event.created_at_ms,
                            });
                            if let (Some(target), Some(source)) =
                                (event_payload.as_object_mut(), payload.as_object())
                            {
                                target.extend(source.clone());
                            }
                            let event_type =
                                event_payload["event_type"].as_str().unwrap_or("run.event");
                            body.push_str(&sse_frame(
                                event_type,
                                &event_payload,
                                Some(&event.seq.to_string()),
                            ));
                        }
                        if query_parameter_present(&request.path_and_query, "after_client_sequence")
                        {
                            let caller_id = authenticated_run_owner_id(&request.principal);
                            if caller_id.is_none() || run.user_id.as_deref() != caller_id {
                                return effect_error(
                                    StatusCode::FORBIDDEN,
                                    "KOGWISTAR_RUN_OWNER_FORBIDDEN",
                                    "transient run deltas are visible only to the run owner",
                                );
                            }
                            let after_client_sequence =
                                query_integer(&request.path_and_query, "after_client_sequence", 0)
                                    .max(0);
                            let deltas = match self.transient_run_deltas.list(
                                &run_id,
                                after_client_sequence,
                                MAX_TRANSIENT_DELTA_PAGE,
                            ) {
                                Ok(deltas) => deltas,
                                Err(error) => {
                                    return effect_error(
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        "KOGWISTAR_TRANSIENT_EVENT_ERROR",
                                        error,
                                    );
                                }
                            };
                            for mut delta in deltas {
                                let event_type = delta["event_type"]
                                    .as_str()
                                    .unwrap_or("response.text.delta")
                                    .to_owned();
                                let sequence =
                                    delta["client_sse_sequence"].as_i64().unwrap_or_default();
                                delta["run_id"] = json!(run_id);
                                let event_id = format!("delta-{sequence}");
                                body.push_str(&sse_frame(&event_type, &delta, Some(&event_id)));
                            }
                        }
                        ApiEffectResponse {
                            status: StatusCode::OK.as_u16(),
                            content_type: "text/event-stream; charset=utf-8".to_owned(),
                            body: body.into_bytes(),
                        }
                    }
                    Err(error) => effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    ),
                }
            }
            ("GET", ["resume-contract"]) => match self.store.read_recorded_runtime_state(
                &run_id,
                &run.workflow_id,
                &run.conversation_id,
            ) {
                Ok(state) => json_effect(StatusCode::OK, resume_contract_value(state, &run_id)),
                Err(error) => effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error.to_string(),
                ),
            },
            ("POST", ["resume"]) => self.resume_runtime_run(&run_id, &request),
            ("POST", ["cancel"])
                if matches!(run.status.as_str(), "succeeded" | "failed" | "cancelled") =>
            {
                json_effect(StatusCode::ACCEPTED, server_run_value(run))
            }
            ("POST", ["cancel"]) => {
                let event = self.store.append_server_run_event(
                    &run_id,
                    "run.cancelling",
                    json!({"run_id": run_id, "status": "cancelling"}).to_string(),
                );
                match event {
                    Ok(_) => match self.store.request_server_run_cancel(&run_id) {
                        Ok(()) => match self.get_run(&run_id) {
                            Ok(Some(updated)) => {
                                json_effect(StatusCode::ACCEPTED, server_run_value(updated))
                            }
                            Ok(None) => effect_error(
                                StatusCode::NOT_FOUND,
                                "KOGWISTAR_RUN_NOT_FOUND",
                                format!("Unknown run_id: {run_id}"),
                            ),
                            Err(error) => effect_error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "KOGWISTAR_STORE_ERROR",
                                error,
                            ),
                        },
                        Err(error) => effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error.to_string(),
                        ),
                    },
                    Err(error) => effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    ),
                }
            }
            _ => unavailable_effect(request),
        }
    }
}

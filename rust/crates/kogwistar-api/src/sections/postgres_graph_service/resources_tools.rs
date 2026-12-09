impl PostgresRunApplicationService {
    async fn load_resource_snapshot_rows(
        &self,
    ) -> Result<
        (
            Vec<ServerRun>,
            Vec<ProjectedLaneMessage>,
            Vec<ServerRunEvent>,
        ),
        ApiEffectResponse,
    > {
        let runs = self
            .store
            .list_server_runs(None, None, None, 10_000)
            .await
            .map_err(|error| {
                effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error.to_string(),
                )
            })?;
        let lanes = self
            .store
            .list_projected_lane_messages(LaneMessageFilter {
                namespace: Some("workflow".to_owned()),
                limit: 10_000,
                ..LaneMessageFilter::default()
            })
            .await
            .map_err(|error| {
                effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error.to_string(),
                )
            })?;
        let mut events = Vec::new();
        for run in &runs {
            let mut run_events = self
                .store
                .list_server_run_events(&run.run_id, 0, 200)
                .await
                .map_err(|error| {
                    effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    )
                })?;
            events.append(&mut run_events);
        }
        Ok((runs, lanes, events))
    }

    async fn invoke_builtin_tool_syscall(
        &self,
        request: &ApiEffectRequest,
        input: &SyscallInput,
    ) -> ApiEffectResponse {
        let Some(tool_name) = input
            .args
            .get("tool_name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_ascii_lowercase)
        else {
            return json_effect(
                StatusCode::BAD_REQUEST,
                json!({"detail": "tool_name is required"}),
            );
        };

        let result = match tool_name.as_str() {
            "list_transcript" => {
                let Some(conversation_id) = input
                    .args
                    .get("conversation_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                else {
                    return effect_error(
                        StatusCode::BAD_REQUEST,
                        "KOGWISTAR_INVALID_REQUEST",
                        "conversation_id is required for list_transcript",
                    );
                };
                let authorization = match self.authorize_conversation_transcript(request) {
                    Ok(value) => value,
                    Err(response) => return response,
                };
                let transcript = match self
                    .conversation_transcript_projection(
                        request,
                        InternalConversationTranscriptRequest {
                            conversation_id: conversation_id.to_owned(),
                            limit: 10_000,
                        },
                        authorization,
                    )
                    .await
                {
                    Ok(value) => value,
                    Err(response) => return response,
                };
                let mut result = legacy_receive_message_value(transcript);
                result
                    .as_object_mut()
                    .expect("legacy transcript result is an object")
                    .insert("tool_name".to_owned(), Value::String(tool_name.clone()));
                result
            }
            "latest_snapshot" => {
                let Some(conversation_id) = input
                    .args
                    .get("conversation_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                else {
                    return effect_error(
                        StatusCode::BAD_REQUEST,
                        "KOGWISTAR_INVALID_REQUEST",
                        "conversation_id is required for latest_snapshot",
                    );
                };
                let authorization = match self.authorize_context_snapshot(request) {
                    Ok(value) => value,
                    Err(response) => return response,
                };
                let run_id = match context_snapshot_syscall_field(&input.args, "run_id") {
                    Ok(value) => value,
                    Err(error) => {
                        return effect_error(
                            StatusCode::UNPROCESSABLE_ENTITY,
                            "KOGWISTAR_INVALID_REQUEST",
                            error,
                        );
                    }
                };
                let stage = match context_snapshot_syscall_field(&input.args, "stage") {
                    Ok(value) => value,
                    Err(error) => {
                        return effect_error(
                            StatusCode::UNPROCESSABLE_ENTITY,
                            "KOGWISTAR_INVALID_REQUEST",
                            error,
                        );
                    }
                };
                let snapshot = match self
                    .context_snapshot_projection(
                        request,
                        InternalContextSnapshotRequest {
                            conversation_id: conversation_id.to_owned(),
                            run_id,
                            stage,
                        },
                        authorization,
                    )
                    .await
                {
                    Ok(value) => value,
                    Err(response) => return response,
                };
                json!({
                    "tool_name": tool_name,
                    "conversation_id": conversation_id,
                    "snapshot": public_context_snapshot_value(snapshot),
                })
            }
            "capability_snapshot" => {
                if !capability_allowed(
                    request,
                    &self.capabilities,
                    "project_view",
                    &["project_view", "read_security_scope"],
                ) {
                    return effect_error(
                        StatusCode::FORBIDDEN,
                        "KOGWISTAR_CAPABILITY_FORBIDDEN",
                        format!(
                            "built-in tool {tool_name:?} requires project_view and read_security_scope"
                        ),
                    );
                }
                let state = self
                    .capabilities
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                json!({
                    "tool_name": tool_name,
                    "snapshot": capability_snapshot(&request.principal, &state),
                })
            }
            "resource_snapshot" => {
                if !capability_allowed(
                    request,
                    &self.capabilities,
                    "project_view",
                    &["project_view", "read_security_scope"],
                ) {
                    return effect_error(
                        StatusCode::FORBIDDEN,
                        "KOGWISTAR_CAPABILITY_FORBIDDEN",
                        format!(
                            "built-in tool {tool_name:?} requires project_view and read_security_scope"
                        ),
                    );
                }
                let (runs, lanes, events) = match self.load_resource_snapshot_rows().await {
                    Ok(rows) => rows,
                    Err(response) => return response,
                };
                let service_rows = match self.store.list_named_projections("service_registry").await
                {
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
                let usage = usage_history(&events, 10_000);
                let mut snapshot = resource_value(
                    &runs,
                    &lanes,
                    &usage,
                    &events,
                    configured_storage_usage_bytes(),
                );
                snapshot["services"] = resource_service_value(&services);
                snapshot
                    .as_object_mut()
                    .expect("resource snapshot is an object")
                    .remove("migration");
                json!({"tool_name": tool_name, "snapshot": snapshot})
            }
            _ => {
                return json_effect(
                    StatusCode::NOT_FOUND,
                    json!({"detail": format!("'unknown tool: {tool_name}'")}),
                );
            }
        };
        syscall_result(
            &input.version,
            "invoke_tool",
            json_effect(StatusCode::OK, result),
        )
    }

    async fn syscall_effect(&self, request: &ApiEffectRequest, op: &str) -> ApiEffectResponse {
        let input = match syscall_input(request, op) {
            Ok(input) => input,
            Err(response) => return response,
        };
        let response = match op {
            "create_conversation" => self.create_conversation_syscall(request, &input).await,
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
                    syscall_result(&input.version, op, self.submit_run(&nested).await)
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
                    match self.store.get_server_run(run_id).await {
                        Ok(Some(run))
                            if matches!(
                                run.status.as_str(),
                                "succeeded" | "failed" | "cancelled"
                            ) =>
                        {
                            syscall_result(
                                &input.version,
                                op,
                                json_effect(StatusCode::ACCEPTED, server_run_value(run)),
                            )
                        }
                        Ok(Some(_)) => {
                            match kogwistar_store::ServerRunWriteStore::append_server_run_event(
                                &self.store,
                                run_id,
                                "run.cancelling",
                                json!({"run_id": run_id, "status": "cancelling"}).to_string(),
                            )
                            .await
                            {
                                Ok(_) => match self.store.request_server_run_cancel(run_id).await {
                                    Ok(()) => match self.store.get_server_run(run_id).await {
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
                            }
                        }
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
                    match self.store.list_server_run_events(run_id, 0, 100_000).await {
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
                } else if let Some(conversation_id) =
                    input.args.get("conversation_id").and_then(Value::as_str)
                {
                    let authorization = match self.authorize_conversation_transcript(request) {
                        Ok(value) => value,
                        Err(response) => return syscall_result(&input.version, op, response),
                    };
                    match self
                        .conversation_transcript_projection(
                            request,
                            InternalConversationTranscriptRequest {
                                conversation_id: conversation_id.to_owned(),
                                limit: 10_000,
                            },
                            authorization,
                        )
                        .await
                    {
                        Ok(transcript) => syscall_result(
                            &input.version,
                            op,
                            json_effect(StatusCode::OK, legacy_receive_message_value(transcript)),
                        ),
                        Err(response) => syscall_result(&input.version, op, response),
                    }
                } else {
                    json_effect(
                        StatusCode::NOT_FOUND,
                        json!({"detail": "'conversation_id'"}),
                    )
                }
            }
            "send_message" => {
                if !syscall_allowed_in_namespace(
                    request,
                    &self.capabilities,
                    op,
                    true,
                    &["send_message"],
                    "conversation",
                ) {
                    syscall_forbidden(op)
                } else {
                    let response = self.send_message_syscall(request, &input).await;
                    syscall_result(&input.version, op, response)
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
                } else if let Some(conversation_id) = input.args["conversation_id"].as_str() {
                    let authorization = match self.authorize_context_snapshot(request) {
                        Ok(value) => value,
                        Err(response) => return syscall_result(&input.version, op, response),
                    };
                    let run_id = match context_snapshot_syscall_field(&input.args, "run_id") {
                        Ok(value) => value,
                        Err(error) => {
                            return syscall_result(
                                &input.version,
                                op,
                                effect_error(
                                    StatusCode::UNPROCESSABLE_ENTITY,
                                    "KOGWISTAR_INVALID_REQUEST",
                                    error,
                                ),
                            );
                        }
                    };
                    let stage = match context_snapshot_syscall_field(&input.args, "stage") {
                        Ok(value) => value,
                        Err(error) => {
                            return syscall_result(
                                &input.version,
                                op,
                                effect_error(
                                    StatusCode::UNPROCESSABLE_ENTITY,
                                    "KOGWISTAR_INVALID_REQUEST",
                                    error,
                                ),
                            );
                        }
                    };
                    match self
                        .context_snapshot_projection(
                            request,
                            InternalContextSnapshotRequest {
                                conversation_id: conversation_id.to_owned(),
                                run_id,
                                stage,
                            },
                            authorization,
                        )
                        .await
                    {
                        Ok(snapshot) => syscall_result(
                            &input.version,
                            op,
                            json_effect(StatusCode::OK, public_context_snapshot_value(snapshot)),
                        ),
                        Err(response) => syscall_result(&input.version, op, response),
                    }
                } else {
                    effect_error(
                        StatusCode::BAD_REQUEST,
                        "KOGWISTAR_INVALID_REQUEST",
                        "conversation_id is required",
                    )
                }
            }
            "invoke_tool" => {
                if !syscall_allowed_in_namespace(
                    request,
                    &self.capabilities,
                    op,
                    true,
                    &[],
                    "conversation",
                ) {
                    syscall_forbidden(op)
                } else {
                    self.invoke_builtin_tool_syscall(request, &input).await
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
                    let (runs, lanes, events) = match self.load_resource_snapshot_rows().await {
                        Ok(rows) => rows,
                        Err(response) => return response,
                    };
                    let service_rows =
                        match self.store.list_named_projections("service_registry").await {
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
                        path_and_query: format!(
                            "/api/workflow/runs/{run_id}/resume?wait_for_completion=true"
                        ),
                        body: resume_syscall_args(&input.args),
                        principal: request.principal.clone(),
                    };
                    syscall_result(
                        &input.version,
                        op,
                        self.resume_runtime_run_and_wait(run_id, &nested).await,
                    )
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
}

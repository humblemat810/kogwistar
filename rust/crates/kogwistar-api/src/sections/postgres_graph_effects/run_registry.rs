impl PostgresRunApplicationService {
    async fn execute_run_registry_effects(
        &self,
        request: &ApiEffectRequest,
    ) -> Option<ApiEffectResponse> {
        let (run_id, tail) = runtime_run_route(&request.path_and_query)?;
        let tail = tail.iter().map(String::as_str).collect::<Vec<_>>();
        let run = match self.store.get_server_run(&run_id).await {
            Ok(Some(run)) => run,
            Ok(None) => {
                return Some(effect_error(
                    StatusCode::NOT_FOUND,
                    "KOGWISTAR_RUN_NOT_FOUND",
                    format!("Unknown run_id: {run_id}"),
                ));
            }
            Err(error) => {
                return Some(effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error.to_string(),
                ));
            }
        };
        // PYTHON_PARITY_NOTE_V1: non-terminal cancellation requires write capability; python=kogwistar/server/chat_service.py#ChatRunService.cancel_run
        if request.method == "POST"
            && tail == ["cancel"]
            && !matches!(run.status.as_str(), "succeeded" | "failed" | "cancelled")
            && !capability_allowed(
                request,
                &self.capabilities,
                "workflow.run.write",
                &["workflow.run.write"],
            )
        {
            return Some(effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Cancelling a non-terminal run requires workflow.run.write capability",
            ));
        }
        if request.method == "GET"
            && (tail.is_empty()
                || (tail.as_slice() == ["steps"]
                    && request.path_and_query.starts_with("/api/workflow/runs/")))
            && let (Some(auth_store), Some(user_id)) = (
                self.owner_auth_store.as_ref(),
                authenticated_run_owner_id(&request.principal),
            )
            && !is_mcp_workflow_status_read(request)
        {
            match auth_store
                .workflow_access_allowed(&run.workflow_id, user_id, "ro")
                .await
            {
                Ok(true) => {}
                Ok(false) => {
                    return Some(effect_error(
                        StatusCode::FORBIDDEN,
                        "KOGWISTAR_WORKFLOW_FORBIDDEN",
                        "User does not have read access to this workflow",
                    ));
                }
                Err(error) => {
                    return Some(effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_AUTH_STORE_ERROR",
                        error,
                    ));
                }
            }
        }
        if request.method == "GET" && tail == ["lineage"] {
            let user_id = request
                .principal
                .get("user_id")
                .or_else(|| request.principal.get("sub"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("anonymous"));
            if let Some(user_id) = user_id {
                let Some(auth_store) = self.owner_auth_store.as_ref() else {
                    return Some(effect_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "KOGWISTAR_AUTH_UNAVAILABLE",
                        "Workflow ACL authority is not configured",
                    ));
                };
                match auth_store
                    .workflow_access_allowed(&run.workflow_id, user_id, "ro")
                    .await
                {
                    Ok(true) => {}
                    Ok(false) => {
                        return Some(effect_error(
                            StatusCode::FORBIDDEN,
                            "KOGWISTAR_WORKFLOW_FORBIDDEN",
                            "User does not have read access to this workflow",
                        ));
                    }
                    Err(error) => {
                        return Some(effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_AUTH_STORE_ERROR",
                            error,
                        ));
                    }
                }
            }
            let (scope, acl_principal) =
                conversation_graph_scope_and_acl_principal(&request.principal);
            let mut lineage = Vec::new();
            let mut current = run_id.clone();
            let mut seen = BTreeSet::new();
            while !current.is_empty() && seen.insert(current.clone()) {
                let node_id = format!("wf_run|{current}");
                let records = match graph_projection_records_all(
                    &self.store,
                    GraphProjectionRead {
                        scope: scope.clone(),
                        table: "gke_nodes".to_owned(),
                        ids: Some(vec![node_id.clone()]),
                        metadata: MetadataFilter::default(),
                        limit: 1,
                    },
                )
                .await
                {
                    Ok(records) => records,
                    Err(error) => {
                        return Some(effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error.to_string(),
                        ));
                    }
                };
                let acl_records = match graph_projection_records_all(
                    &self.store,
                    GraphProjectionRead {
                        scope: scope.clone(),
                        table: "gke_nodes".to_owned(),
                        ids: None,
                        metadata: MetadataFilter {
                            equals: BTreeMap::from([
                                ("entity_type".to_owned(), json!("acl_record")),
                                ("acl_truth_graph".to_owned(), json!("conversation")),
                                ("acl_target_grain".to_owned(), json!("node")),
                                ("acl_target_entity_id".to_owned(), json!(node_id)),
                            ]),
                        },
                        limit: 10_000,
                    },
                )
                .await
                {
                    Ok(records) => records,
                    Err(error) => {
                        return Some(effect_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "KOGWISTAR_STORE_ERROR",
                            error.to_string(),
                        ));
                    }
                };
                let mut acl_index_records = records;
                acl_index_records.extend(acl_records);
                let (visible_records, _) = graph_records_visible_by_acl(
                    &acl_index_records,
                    &[],
                    "conversation",
                    &acl_principal,
                );
                let Some(record) = visible_records.first() else {
                    if lineage.is_empty() {
                        return Some(effect_error(
                            StatusCode::NOT_FOUND,
                            "KOGWISTAR_RUN_NOT_FOUND",
                            format!("Workflow run not found: {run_id}"),
                        ));
                    }
                    break;
                };
                if matches!(
                    conversation_record_string(record, "lifecycle_status").as_deref(),
                    Some("tombstoned" | "deleted")
                ) {
                    if lineage.is_empty() {
                        return Some(effect_error(
                            StatusCode::NOT_FOUND,
                            "KOGWISTAR_RUN_NOT_FOUND",
                            format!("Workflow run not found: {run_id}"),
                        ));
                    }
                    break;
                }
                let workflow_id =
                    conversation_record_string(record, "workflow_id").unwrap_or_default();
                if let Some(user_id) = user_id
                    && !workflow_id.is_empty()
                {
                    let Some(auth_store) = self.owner_auth_store.as_ref() else {
                        return Some(effect_error(
                            StatusCode::SERVICE_UNAVAILABLE,
                            "KOGWISTAR_AUTH_UNAVAILABLE",
                            "Workflow ACL authority is not configured",
                        ));
                    };
                    match auth_store
                        .workflow_access_allowed(&workflow_id, user_id, "ro")
                        .await
                    {
                        Ok(true) => {}
                        Ok(false) => {
                            return Some(effect_error(
                                StatusCode::FORBIDDEN,
                                "KOGWISTAR_WORKFLOW_FORBIDDEN",
                                "User does not have read access to every workflow in this lineage",
                            ));
                        }
                        Err(error) => {
                            return Some(effect_error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "KOGWISTAR_AUTH_STORE_ERROR",
                                error,
                            ));
                        }
                    }
                }
                let parent = conversation_record_value(record, "parent_run_id");
                lineage.push(json!({
                    "run_id": current,
                    "workflow_id": workflow_id,
                    "parent_run_id": parent,
                    "status": conversation_record_string(record, "status").unwrap_or_default(),
                    "wf_invoked": conversation_record_value(record, "wf_invoked"),
                }));
                current = parent
                    .and_then(|value| value.as_str().map(str::to_owned))
                    .unwrap_or_default();
            }
            if query_parameter_present(&request.path_and_query, "limit") {
                let limit =
                    query_integer(&request.path_and_query, "limit", 200).clamp(1, 1000) as usize;
                let truncated = lineage.len() > limit;
                lineage.truncate(limit);
                return Some(json_effect(
                    StatusCode::OK,
                    json!({"run_id": run_id, "lineage": lineage, "truncated": truncated}),
                ));
            }
            return Some(json_effect(
                StatusCode::OK,
                json!({"run_id": run_id, "lineage": lineage}),
            ));
        }
        if request.method == "GET" && tail == ["evidence"] {
            let authorization = ContextSnapshotAuthorization {
                principal: request.principal.clone(),
            };
            let snapshot = match self
                .context_snapshot_projection(
                    request,
                    InternalContextSnapshotRequest {
                        conversation_id: run.conversation_id,
                        run_id: Some(run_id.clone()),
                        stage: None,
                    },
                    authorization,
                )
                .await
            {
                Ok(snapshot) => snapshot,
                Err(response) => return Some(response),
            };
            return Some(json_effect(
                StatusCode::OK,
                public_run_evidence_value(&run_id, snapshot),
            ));
        }
        if request.method == "GET" && is_runtime_inspection_tail(&tail) {
            return Some(
                match self.store.list_server_run_events(&run_id, 0, 200_000).await {
                    Ok(events) => runtime_inspection_effect(request, &run_id, &tail, events),
                    Err(error) => effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_STORE_ERROR",
                        error.to_string(),
                    ),
                },
            );
        }
        Some(match (request.method.as_str(), tail.as_slice()) {
            ("GET", []) => json_effect(StatusCode::OK, server_run_value(run)),
            ("GET", ["events", "poll"]) => {
                let after_seq = query_integer(&request.path_and_query, "after_seq", 0);
                let limit = query_integer(&request.path_and_query, "limit", 500).clamp(1, 10_000);
                match self
                    .store
                    .list_server_run_events(&run_id, after_seq, limit as usize)
                    .await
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
                                return Some(effect_error(
                                    StatusCode::FORBIDDEN,
                                    "KOGWISTAR_RUN_OWNER_FORBIDDEN",
                                    "transient run deltas are visible only to the run owner",
                                ));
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
                                    return Some(effect_error(
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        "KOGWISTAR_TRANSIENT_EVENT_ERROR",
                                        error,
                                    ));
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
                    .await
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
                                return Some(effect_error(
                                    StatusCode::FORBIDDEN,
                                    "KOGWISTAR_RUN_OWNER_FORBIDDEN",
                                    "transient run deltas are visible only to the run owner",
                                ));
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
                                    return Some(effect_error(
                                        StatusCode::INTERNAL_SERVER_ERROR,
                                        "KOGWISTAR_TRANSIENT_EVENT_ERROR",
                                        error,
                                    ));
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
            ("GET", ["resume-contract"]) => match self
                .store
                .read_recorded_runtime_state(&run_id, &run.workflow_id, &run.conversation_id)
                .await
            {
                Ok(state) => json_effect(StatusCode::OK, resume_contract_value(state, &run_id)),
                Err(error) => effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error.to_string(),
                ),
            },
            ("POST", ["resume"]) => self.resume_runtime_run(&run_id, request).await,
            ("POST", ["cancel"])
                if matches!(run.status.as_str(), "succeeded" | "failed" | "cancelled") =>
            {
                json_effect(StatusCode::ACCEPTED, server_run_value(run))
            }
            ("POST", ["cancel"]) => {
                let event = kogwistar_store::ServerRunWriteStore::append_server_run_event(
                    &self.store,
                    &run_id,
                    "run.cancelling",
                    json!({"run_id": run_id, "status": "cancelling"}).to_string(),
                )
                .await;
                match event {
                    Ok(_) => match self.store.request_server_run_cancel(&run_id).await {
                        Ok(()) => match self.store.get_server_run(&run_id).await {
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
            _ => unavailable_effect((*request).clone()),
        })
    }
}

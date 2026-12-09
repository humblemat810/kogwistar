impl PostgresRunApplicationService {
    async fn execute_conversation_effects(
        &self,
        request: &ApiEffectRequest,
    ) -> Option<ApiEffectResponse> {
        if request.method == "DELETE"
            && let Some(document_id) = admin_document_delete_id(&request.path_and_query)
        {
            let graph_store = self.graph_store_for_type(&self.graph_role);
            return Some(admin_document_delete_effect(request, graph_store, document_id).await);
        }
        if request.method == "POST"
            && let Some((run_id, tail)) = runtime_run_route(&request.path_and_query)
            && tail.iter().map(String::as_str).collect::<Vec<_>>() == ["resume"]
        {
            return Some(self.resume_runtime_run_and_wait(&run_id, request).await);
        }
        if is_pending_server_cutover_route(&request.method, &request.path_and_query) {
            return Some(effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_ROUTE_DEFERRED",
                "This route remains deferred to the Python application service",
            ));
        }
        if request.method == "POST" && is_conversation_list_route(&request.path_and_query) {
            let input: CreateConversationHttpInput = match serde_json::from_slice(&request.body) {
                Ok(input) => input,
                Err(error) => {
                    return Some(effect_error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "KOGWISTAR_INVALID_REQUEST",
                        error.to_string(),
                    ));
                }
            };
            let mut args =
                serde_json::Map::from_iter([("user_id".to_owned(), json!(input.user_id))]);
            if let Some(conversation_id) = input.conversation_id {
                args.insert("conversation_id".to_owned(), json!(conversation_id));
            }
            if let Some(start_node_id) = input.start_node_id {
                args.insert("start_node_id".to_owned(), json!(start_node_id));
            }
            let syscall_request = ApiEffectRequest {
                contract_version: request.contract_version,
                method: "POST".to_owned(),
                path_and_query: "/api/syscall/v1/create_conversation".to_owned(),
                body: serde_json::to_vec(&json!({
                    "version":"v1",
                    "op":"create_conversation",
                    "args":args,
                }))
                .expect("typed conversation-create input serializes"),
                principal: request.principal.clone(),
            };
            let response = self
                .syscall_effect(&syscall_request, "create_conversation")
                .await;
            if !(200..300).contains(&response.status) {
                return Some(response);
            }
            let envelope: Value = match serde_json::from_slice(&response.body) {
                Ok(envelope) => envelope,
                Err(error) => {
                    return Some(effect_error(
                        StatusCode::BAD_GATEWAY,
                        "KOGWISTAR_INVALID_SYSCALL_RESPONSE",
                        error.to_string(),
                    ));
                }
            };
            return Some(match envelope.get("result") {
                Some(result) => json_effect(StatusCode::OK, result.clone()),
                None => effect_error(
                    StatusCode::BAD_GATEWAY,
                    "KOGWISTAR_INVALID_SYSCALL_RESPONSE",
                    "conversation-create syscall returned no result",
                ),
            });
        }
        if request.method == "POST"
            && let Some(conversation_id) = conversation_answer_id(&request.path_and_query)
        {
            let input: SubmitConversationAnswerHttpInput =
                match serde_json::from_slice(&request.body) {
                    Ok(input) => input,
                    Err(error) => {
                        return Some(effect_error(
                            StatusCode::UNPROCESSABLE_ENTITY,
                            "KOGWISTAR_INVALID_REQUEST",
                            error.to_string(),
                        ));
                    }
                };
            if input.text.is_empty() {
                return Some(effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    "text must contain at least one character",
                ));
            }
            // Match the Python route: an authenticated identity takes precedence
            // over the optional compatibility field in the request body.
            let effective_user_id = authenticated_run_owner_id(&request.principal)
                .map(str::to_owned)
                .or(input.user_id);
            let mut args = serde_json::Map::from_iter([
                ("conversation_id".to_owned(), json!(conversation_id)),
                ("text".to_owned(), json!(input.text)),
                ("workflow_id".to_owned(), json!(input.workflow_id)),
            ]);
            if let Some(user_id) = effective_user_id {
                args.insert("user_id".to_owned(), json!(user_id));
            }
            let syscall_request = ApiEffectRequest {
                contract_version: request.contract_version,
                method: "POST".to_owned(),
                path_and_query: "/api/syscall/v1/send_message".to_owned(),
                body: serde_json::to_vec(&json!({
                    "version":"v1",
                    "op":"send_message",
                    "args":args,
                }))
                .expect("typed answer-submission input serializes"),
                principal: request.principal.clone(),
            };
            let response = self.syscall_effect(&syscall_request, "send_message").await;
            if !(200..300).contains(&response.status) {
                return Some(response);
            }
            let envelope: Value = match serde_json::from_slice(&response.body) {
                Ok(envelope) => envelope,
                Err(error) => {
                    return Some(effect_error(
                        StatusCode::BAD_GATEWAY,
                        "KOGWISTAR_INVALID_SYSCALL_RESPONSE",
                        error.to_string(),
                    ));
                }
            };
            let Some(result) = envelope.get("result") else {
                return Some(effect_error(
                    StatusCode::BAD_GATEWAY,
                    "KOGWISTAR_INVALID_SYSCALL_RESPONSE",
                    "send-message syscall returned no result",
                ));
            };
            let Some(run_id) = result.get("run_id").and_then(Value::as_str) else {
                return Some(effect_error(
                    StatusCode::BAD_GATEWAY,
                    "KOGWISTAR_INVALID_SYSCALL_RESPONSE",
                    "send-message syscall result omitted run_id",
                ));
            };
            let Some(turn_node_id) = result.get("turn_node_id").and_then(Value::as_str) else {
                return Some(effect_error(
                    StatusCode::BAD_GATEWAY,
                    "KOGWISTAR_INVALID_SYSCALL_RESPONSE",
                    "send-message syscall result omitted turn_node_id",
                ));
            };
            let workflow_id = result
                .get("workflow_id")
                .and_then(Value::as_str)
                .unwrap_or("debug.rag.v1");
            return Some(json_effect(
                StatusCode::ACCEPTED,
                json!({
                    "run_id": run_id,
                    "conversation_id": conversation_id,
                    "workflow_id": workflow_id,
                    "status": "queued",
                    "user_turn_node_id": turn_node_id,
                }),
            ));
        }
        if request.method == "GET"
            && request.path_and_query.split('?').next() == Some("/api/workflow/operator/inbox")
        {
            if let Some(error) = operator_inbox_authorization_error(request, &self.capabilities) {
                return Some(error);
            }
            let scope = security_scope_value(&request.principal);
            let namespace = scope["storage_namespace"].as_str().unwrap_or("default");
            let inbox_id = decoded_query_string(&request.path_and_query, "inbox_id");
            let status = decoded_query_string(&request.path_and_query, "status");
            let lanes = match self
                .store
                .list_projected_lane_messages(LaneMessageFilter {
                    namespace: Some(namespace.to_owned()),
                    inbox_id,
                    status,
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
            return Some(operator_inbox_effect(request, &lanes, &nodes));
        }
        if request.method == "GET"
            && request.path_and_query.split('?').next() == Some("/api/workflow/tools/audit")
        {
            return Some(self.tool_audit_effect(request).await);
        }
        if request.method == "GET" && is_conversation_list_route(&request.path_and_query) {
            return Some(self.conversation_list_effect(request).await);
        }
        if request.method == "GET" && conversation_transcript_id(&request.path_and_query).is_some()
        {
            return Some(self.conversation_transcript_effect(request).await);
        }
        if request.method == "GET" && conversation_detail_id(&request.path_and_query).is_some() {
            return Some(self.conversation_detail_effect(request).await);
        }
        if request.method == "GET"
            && latest_snapshot_conversation_id(&request.path_and_query).is_some()
        {
            return Some(self.latest_snapshot_effect(request).await);
        }
        None
    }
}

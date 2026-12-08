impl PostgresRunApplicationService {
    fn graph_store_for_type(&self, graph_type: &str) -> &PostgresStore {
        match graph_type.to_ascii_lowercase().as_str() {
            "conversation" => &self.conversation_store,
            "workflow" => &self.workflow_store,
            "wisdom" => &self.wisdom_store,
            _ => &self.store,
        }
    }

    async fn authorized_evidence_records(
        &self,
        principal: &Value,
        node_ids: &[String],
        edge_ids: &[String],
        truth_graph: &str,
    ) -> Result<Value, NativeEvidenceRecordError> {
        if node_ids.len().saturating_add(edge_ids.len()) > 100 {
            return Err(NativeEvidenceRecordError::Rejected);
        }
        let scope_value = security_scope_value(principal);
        let scope = GraphScope {
            namespace: scope_value["storage_namespace"]
                .as_str()
                .unwrap_or("default")
                .to_owned(),
            workspace_id: principal
                .get("workspace_id")
                .or_else(|| principal.get("workspace"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            graph_space: principal
                .get("graph_space")
                .and_then(Value::as_str)
                .map(str::to_owned),
        };
        let scope_value = scope_value.clone();
        let principal = principal.clone();
        let truth_graph = truth_graph.to_owned();
        let node_ids = node_ids.to_vec();
        let edge_ids = edge_ids.to_vec();
        self.graph_store_for_type(&truth_graph)
            .transaction(move |uow| {
                Box::pin(async move {
                    let read = |table: &str, ids: &[String]| GraphProjectionRead {
                        scope: scope.clone(),
                        table: table.to_owned(),
                        ids: (!ids.is_empty()).then(|| ids.to_vec()),
                        metadata: MetadataFilter::default(),
                        limit: ids.len().max(1),
                    };
                    let mut nodes = if node_ids.is_empty() {
                        Vec::new()
                    } else {
                        uow.graph_projection_records(read("gke_nodes", &node_ids))
                            .await?
                    };
                    let mut edges = if edge_ids.is_empty() {
                        Vec::new()
                    } else {
                        uow.graph_projection_records(read("gke_edges", &edge_ids))
                            .await?
                    };
                    // Python's ACLAwareReadSubsystem resolves all edge endpoint
                    // kinds before deciding whether an edge is visible. Keep the
                    // Rust hydration bounded and let ACL filtering reject missing refs.
                    let mut attempted_edge_ids = edge_ids.iter().cloned().collect::<BTreeSet<_>>();
                    loop {
                        let referenced_edge_ids = edges
                            .iter()
                            .flat_map(|edge| {
                                graph_record_string_ids(edge, "source_edge_ids")
                                    .into_iter()
                                    .chain(graph_record_string_ids(edge, "target_edge_ids"))
                            })
                            .collect::<BTreeSet<_>>();
                        let missing_edge_ids = referenced_edge_ids
                            .difference(&attempted_edge_ids)
                            .cloned()
                            .collect::<Vec<_>>();
                        if missing_edge_ids.is_empty() {
                            break;
                        }
                        if attempted_edge_ids
                            .len()
                            .saturating_add(missing_edge_ids.len())
                            > 1000
                        {
                            return Ok(Err(NativeEvidenceRecordError::Rejected));
                        }
                        attempted_edge_ids.extend(missing_edge_ids.iter().cloned());
                        edges.extend(
                            uow.graph_projection_records(read("gke_edges", &missing_edge_ids))
                                .await?,
                        );
                    }
                    let endpoint_ids = edges
                        .iter()
                        .flat_map(|edge| {
                            graph_record_string_ids(edge, "source_ids")
                                .into_iter()
                                .chain(graph_record_string_ids(edge, "target_ids"))
                        })
                        .collect::<BTreeSet<_>>();
                    if endpoint_ids.len() > 1000 {
                        return Ok(Err(NativeEvidenceRecordError::Rejected));
                    }
                    let selected_node_ids = node_ids.iter().cloned().collect::<BTreeSet<_>>();
                    let additional_endpoint_ids = endpoint_ids
                        .difference(&selected_node_ids)
                        .cloned()
                        .collect::<Vec<_>>();
                    if !additional_endpoint_ids.is_empty() {
                        nodes.extend(
                            uow.graph_projection_records(read(
                                "gke_nodes",
                                &additional_endpoint_ids,
                            ))
                            .await?,
                        );
                    }
                    let mut unique_nodes = BTreeMap::new();
                    for node in nodes {
                        unique_nodes.insert(node.id.clone(), node);
                    }
                    let nodes = unique_nodes.into_values().collect::<Vec<_>>();
                    let entity_ids = nodes
                        .iter()
                        .chain(edges.iter())
                        .map(|record| record.id.clone())
                        .collect::<BTreeSet<_>>();
                    let acl_records = uow
                        .graph_acl_records_for_entities(
                            &scope,
                            &truth_graph,
                            &entity_ids.into_iter().collect::<Vec<_>>(),
                        )
                        .await?;
                    let mut acl_index = GraphAclIndex::default();
                    acl_index.extend_from_records(&acl_records, &truth_graph);
                    let acl_principal = graph_acl_principal_from_claims(
                        &principal,
                        scope_value["security_scope"].as_str(),
                    );
                    let (visible_nodes, visible_edges) = graph_records_visible_by_acl_with_index(
                        &nodes,
                        &edges,
                        &acl_index,
                        &acl_principal,
                    );
                    let selected_node_ids = node_ids.iter().collect::<BTreeSet<_>>();
                    let selected_edge_ids = edge_ids.iter().collect::<BTreeSet<_>>();
                    let node_records = visible_nodes
                        .iter()
                        .filter(|record| {
                            selected_node_ids.contains(&record.id)
                                && !matches!(
                                    record
                                        .metadata
                                        .get("lifecycle_status")
                                        .and_then(Value::as_str),
                                    Some("tombstoned" | "deleted")
                                )
                        })
                        .map(|record| {
                            json!({
                                "id": record.id,
                                "document": record.document,
                                "metadata": record.metadata,
                            })
                        })
                        .collect::<Vec<_>>();
                    let edge_records = visible_edges
                        .iter()
                        .filter(|record| {
                            selected_edge_ids.contains(&record.id)
                                && !matches!(
                                    record
                                        .metadata
                                        .get("lifecycle_status")
                                        .and_then(Value::as_str),
                                    Some("tombstoned" | "deleted")
                                )
                        })
                        .map(|record| {
                            json!({
                                "id": record.id,
                                "document": record.document,
                                "metadata": record.metadata,
                            })
                        })
                        .collect::<Vec<_>>();
                    if node_records.len() != selected_node_ids.len()
                        || edge_records.len() != selected_edge_ids.len()
                    {
                        return Ok(Err(NativeEvidenceRecordError::Rejected));
                    }
                    Ok(Ok(json!({"nodes": node_records, "edges": edge_records})))
                })
            })
            .await
            .map_err(|_| NativeEvidenceRecordError::Unavailable)?
    }

    async fn graph_records_snapshot(
        &self,
        graph_type: &str,
        scope: GraphScope,
    ) -> Result<(Vec<GraphRecord>, Vec<GraphRecord>), String> {
        self.graph_records_snapshot_from(self.graph_store_for_type(graph_type), scope)
            .await
    }

    async fn graph_records_snapshot_from(
        &self,
        store: &PostgresStore,
        scope: GraphScope,
    ) -> Result<(Vec<GraphRecord>, Vec<GraphRecord>), String> {
        let reads = ["gke_nodes", "gke_edges"]
            .into_iter()
            .map(|table| GraphProjectionRead {
                scope: scope.clone(),
                table: table.to_owned(),
                ids: None,
                metadata: MetadataFilter::default(),
                limit: 10_000,
            })
            .collect();
        let mut snapshots = store
            .graph_projection_snapshot(reads)
            .await
            .map_err(|error| error.to_string())?
            .into_iter();
        let nodes = snapshots
            .next()
            .ok_or_else(|| "graph snapshot omitted node projection".to_owned())?;
        let edges = snapshots
            .next()
            .ok_or_else(|| "graph snapshot omitted edge projection".to_owned())?;
        if snapshots.next().is_some() {
            return Err("graph snapshot returned unexpected projection data".to_owned());
        }
        Ok((nodes, edges))
    }

    fn authorize_context_snapshot(
        &self,
        request: &ApiEffectRequest,
    ) -> Result<ContextSnapshotAuthorization, ApiEffectResponse> {
        if !capability_allowed(
            request,
            &self.capabilities,
            "project_view",
            &["project_view"],
        ) {
            return Err(effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Context snapshot reads require project_view capability",
            ));
        }
        Ok(ContextSnapshotAuthorization {
            principal: request.principal.clone(),
        })
    }

    fn authorize_conversation_transcript(
        &self,
        request: &ApiEffectRequest,
    ) -> Result<ConversationTranscriptAuthorization, ApiEffectResponse> {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return Err(effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Conversation transcript reads require read_graph capability",
            ));
        }
        Ok(ConversationTranscriptAuthorization {
            principal: request.principal.clone(),
        })
    }

    async fn authorized_conversation_nodes(
        &self,
        request_principal: &Value,
    ) -> Result<Vec<GraphRecord>, String> {
        // Match Python's empty-graph read behavior without implicitly creating
        // the optional graph projection schema during an operator read.
        if !self
            .conversation_store
            .has_graph_projection_rows()
            .await
            .map_err(|error| error.to_string())?
        {
            return Ok(Vec::new());
        }
        let (scope, acl_principal) = conversation_graph_scope_and_acl_principal(request_principal);
        let records = graph_projection_records_all(
            self.graph_store_for_type("conversation"),
            GraphProjectionRead {
                scope,
                table: "gke_nodes".to_owned(),
                ids: None,
                metadata: MetadataFilter::default(),
                limit: 10_000,
            },
        )
        .await
        .map_err(|error| error.to_string())?;
        let (visible_nodes, _) =
            graph_records_visible_by_acl(&records, &[], "conversation", &acl_principal);
        Ok(visible_nodes)
    }

    async fn authorized_tool_audit_nodes(
        &self,
        request_principal: &Value,
        conversation_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<GraphRecord>, String> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let (scope, acl_principal) = conversation_graph_scope_and_acl_principal(request_principal);
        let mut candidates = Vec::new();
        for entity_type in ["tool_call", "tool_result"] {
            let mut equals = BTreeMap::new();
            equals.insert("entity_type".to_owned(), json!(entity_type));
            if let Some(conversation_id) = conversation_id.filter(|value| !value.is_empty()) {
                equals.insert("conversation_id".to_owned(), json!(conversation_id));
            }
            candidates.extend(
                graph_projection_records_all(
                    self.graph_store_for_type("conversation"),
                    GraphProjectionRead {
                        scope: scope.clone(),
                        table: "gke_nodes".to_owned(),
                        ids: None,
                        metadata: MetadataFilter { equals },
                        limit,
                    },
                )
                .await
                .map_err(|error| error.to_string())?,
            );
        }
        let acl_records = graph_projection_records_all(
            self.graph_store_for_type("conversation"),
            GraphProjectionRead {
                scope,
                table: "gke_nodes".to_owned(),
                ids: None,
                metadata: MetadataFilter {
                    equals: BTreeMap::from([("entity_type".to_owned(), json!("acl_record"))]),
                },
                limit: 10_000,
            },
        )
        .await
        .map_err(|error| error.to_string())?;
        let mut acl_index = GraphAclIndex::default();
        acl_index.extend_from_records(&acl_records, "conversation");
        let (visible_nodes, _) =
            graph_records_visible_by_acl_with_index(&candidates, &[], &acl_index, &acl_principal);
        Ok(visible_nodes)
    }

    async fn tool_audit_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        let namespaces = principal_strings(&request.principal, "ns");
        let namespaces = if namespaces.is_empty() {
            vec!["docs".to_owned()]
        } else {
            namespaces
        };
        if !namespaces
            .iter()
            .any(|namespace| matches!(namespace.as_str(), "*" | "conversation" | "workflow"))
        {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_NAMESPACE_FORBIDDEN",
                "Tool audit reads require conversation or workflow namespace",
            );
        }
        if !capability_allowed(
            request,
            &self.capabilities,
            "project_view",
            &["project_view", "read_graph"],
        ) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Reading tool audit requires project_view capability",
            );
        }
        let (conversation_id, limit) = match tool_audit_query(&request.path_and_query) {
            Ok(query) => query,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
        let visible_nodes = match self
            .authorized_tool_audit_nodes(&request.principal, conversation_id.as_deref(), limit)
            .await
        {
            Ok(nodes) => nodes,
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error,
                );
            }
        };
        let items = match tool_audit_items_from_visible_records(
            &visible_nodes,
            conversation_id.as_deref(),
            limit,
        ) {
            Ok(items) => items,
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_TOOL_AUDIT_INVALID",
                    error.to_string(),
                );
            }
        };
        let response = ToolAuditResponseV1 {
            schema_version: kogwistar_contracts::TOOL_AUDIT_WIRE_VERSION,
            conversation_id,
            items,
        };
        if let Err(error) = response.validate() {
            return effect_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "KOGWISTAR_TOOL_AUDIT_INVALID",
                error.to_string(),
            );
        }
        let mut payload =
            serde_json::to_value(response).expect("validated tool audit response serializes");
        if let Some(object) = payload.as_object_mut() {
            object.remove("schema_version");
            if let Some(items) = object.get_mut("items").and_then(Value::as_array_mut) {
                for item in items {
                    if let Some(item) = item.as_object_mut() {
                        item.remove("schema_version");
                    }
                }
            }
        }
        json_effect(StatusCode::OK, payload)
    }

    async fn conversation_transcript_projection(
        &self,
        request: &ApiEffectRequest,
        input: InternalConversationTranscriptRequest,
        authorization: ConversationTranscriptAuthorization,
    ) -> Result<ConversationTranscriptV1, ApiEffectResponse> {
        if authorization.principal != request.principal {
            return Err(effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Conversation transcript authorization does not match the request principal",
            ));
        }
        if let Err(error) = validate_internal_conversation_transcript_request(&input) {
            return Err(effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error,
            ));
        }
        let visible_nodes = self
            .authorized_conversation_nodes(&request.principal)
            .await
            .map_err(|error| {
                effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error,
                )
            })?;
        let conversation_exists = visible_nodes.iter().any(|record| {
            conversation_record_string(record, "conversation_id").as_deref()
                == Some(input.conversation_id.as_str())
                && !matches!(
                    conversation_record_string(record, "lifecycle_status").as_deref(),
                    Some("tombstoned" | "deleted")
                )
        });
        if !conversation_exists {
            return Err(effect_error(
                StatusCode::NOT_FOUND,
                "KOGWISTAR_CONVERSATION_NOT_FOUND",
                format!("Unknown conversation_id: {}", input.conversation_id),
            ));
        }
        conversation_transcript_from_visible_records(
            &visible_nodes,
            &input.conversation_id,
            input.limit,
        )
        .map_err(|error| {
            effect_error(
                StatusCode::NOT_FOUND,
                "KOGWISTAR_CONVERSATION_NOT_FOUND",
                error.to_string(),
            )
        })
    }

    async fn internal_conversation_transcript_effect(
        &self,
        request: &ApiEffectRequest,
    ) -> ApiEffectResponse {
        let authorization = match self.authorize_conversation_transcript(request) {
            Ok(value) => value,
            Err(response) => return response,
        };
        let input = match parse_internal_conversation_transcript_request(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
        match self
            .conversation_transcript_projection(request, input, authorization)
            .await
        {
            Ok(transcript) => json_effect(
                StatusCode::OK,
                rust_native_attested(
                    serde_json::to_value(transcript).expect("transcript serializes"),
                ),
            ),
            Err(response) => response,
        }
    }

    async fn context_snapshot_projection(
        &self,
        request: &ApiEffectRequest,
        input: InternalContextSnapshotRequest,
        authorization: ContextSnapshotAuthorization,
    ) -> Result<ContextSnapshotV1, ApiEffectResponse> {
        if authorization.principal != request.principal {
            return Err(effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Context snapshot authorization does not match the request principal",
            ));
        }
        if let Err(error) = validate_internal_context_snapshot_request(&input) {
            return Err(effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error,
            ));
        }
        let visible_nodes = self
            .authorized_conversation_nodes(&request.principal)
            .await
            .map_err(|error| {
                effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error,
                )
            })?;
        kogwistar_store::context_snapshot_from_visible_records(
            &visible_nodes,
            &input.conversation_id,
            input.run_id.as_deref(),
            input.stage.as_deref(),
        )
        .map_err(|error| {
            effect_error(
                StatusCode::NOT_FOUND,
                "KOGWISTAR_CONTEXT_SNAPSHOT_NOT_FOUND",
                error.to_string(),
            )
        })
    }
    async fn internal_context_snapshot_effect(
        &self,
        request: &ApiEffectRequest,
    ) -> ApiEffectResponse {
        let authorization = match self.authorize_context_snapshot(request) {
            Ok(value) => value,
            Err(response) => return response,
        };
        let input = match parse_internal_context_snapshot_request(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
        match self
            .context_snapshot_projection(request, input, authorization)
            .await
        {
            Ok(snapshot) => json_effect(
                StatusCode::OK,
                rust_native_attested(serde_json::to_value(snapshot).expect("snapshot serializes")),
            ),
            Err(response) => response,
        }
    }

    async fn latest_snapshot_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        let namespaces = principal_strings(&request.principal, "ns");
        let namespaces = if namespaces.is_empty() {
            vec!["docs".to_owned()]
        } else {
            namespaces
        };
        if !namespaces
            .iter()
            .any(|namespace| matches!(namespace.as_str(), "*" | "conversation" | "workflow"))
        {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_NAMESPACE_FORBIDDEN",
                "Context snapshot reads require conversation or workflow namespace",
            );
        }
        let Some(conversation_id) = latest_snapshot_conversation_id(&request.path_and_query) else {
            return effect_error(
                StatusCode::NOT_FOUND,
                "KOGWISTAR_ROUTE_NOT_FOUND",
                "Conversation snapshot route was not found",
            );
        };
        let (run_id, stage) = context_snapshot_query(&request.path_and_query);
        let authorization = match self.authorize_context_snapshot(request) {
            Ok(value) => value,
            Err(response) => return response,
        };
        match self
            .context_snapshot_projection(
                request,
                InternalContextSnapshotRequest {
                    conversation_id,
                    run_id,
                    stage,
                },
                authorization,
            )
            .await
        {
            Ok(snapshot) => json_effect(StatusCode::OK, public_context_snapshot_value(snapshot)),
            Err(response) => response,
        }
    }

    // PYTHON_PARITY_V1: require ro/rw role, conversation namespace, and user identity; owner and ACL filters scope results. rust=rust/crates/kogwistar-api/src/sections/postgres_graph_service.rs#conversation_list_effect; python=kogwistar/server/chat_api.py#create_chat_router.list_conversations; fixture=contracts/golden/conversation-list-denied-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/conversation_read_authorization.rs#conversation_list_http_denials_precede_storage_read; python_test=tests/server/test_chat_server_api_conversations.py#test_conversation_list_http_denials_precede_service_read
    async fn conversation_list_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        let namespaces = principal_strings(&request.principal, "ns");
        let namespaces = if namespaces.is_empty() {
            vec!["docs".to_owned()]
        } else {
            namespaces
        };
        if !namespaces
            .iter()
            .any(|namespace| matches!(namespace.as_str(), "*" | "conversation"))
        {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_NAMESPACE_FORBIDDEN",
                "Conversation reads require conversation namespace",
            );
        }
        let user_id = request
            .principal
            .get("user_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let Some(user_id) = user_id else {
            return effect_error(
                StatusCode::UNAUTHORIZED,
                "KOGWISTAR_USER_IDENTITY_REQUIRED",
                "User Identity required",
            );
        };
        let (scope, acl_principal) = conversation_graph_scope_and_acl_principal(&request.principal);
        let mut acl_index = GraphAclIndex::default();
        let mut candidates = Vec::new();
        let read_result = for_each_graph_projection_page(
            self.graph_store_for_type("conversation"),
            GraphProjectionRead {
                scope,
                table: "gke_nodes".to_owned(),
                ids: None,
                metadata: MetadataFilter::default(),
                limit: 1024,
            },
            |page| {
                acl_index.extend_from_records(page, "conversation");
                candidates.extend(compact_conversation_list_candidates(page));
                Ok(())
            },
        )
        .await;
        if let Err(error) = read_result {
            return effect_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "KOGWISTAR_STORE_ERROR",
                error.to_string(),
            );
        }
        let (visible_nodes, _) =
            graph_records_visible_by_acl_with_index(&candidates, &[], &acl_index, &acl_principal);
        let mut conversations = ConversationListAccumulator::new(user_id);
        conversations.extend_visible_records(&visible_nodes);
        let conversations = conversations
            .finish()
            .into_iter()
            .map(|entry| {
                json!({
                    "id": entry.id,
                    "start_node_id": entry.start_node_id,
                    "status": entry.status,
                    "turn_count": entry.turn_count,
                })
            })
            .collect::<Vec<_>>();
        json_effect(StatusCode::OK, json!({"conversations": conversations}))
    }

    async fn conversation_detail_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        let namespaces = principal_strings(&request.principal, "ns");
        let namespaces = if namespaces.is_empty() {
            vec!["docs".to_owned()]
        } else {
            namespaces
        };
        if !namespaces
            .iter()
            .any(|namespace| matches!(namespace.as_str(), "*" | "conversation"))
        {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_NAMESPACE_FORBIDDEN",
                "Conversation reads require conversation namespace",
            );
        }
        let Some(conversation_id) = conversation_detail_id(&request.path_and_query) else {
            return effect_error(
                StatusCode::NOT_FOUND,
                "KOGWISTAR_ROUTE_NOT_FOUND",
                "Conversation route was not found",
            );
        };
        let visible_nodes = match self.authorized_conversation_nodes(&request.principal).await {
            Ok(nodes) => nodes,
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error,
                );
            }
        };
        let summary =
            match conversation_summary_from_visible_records(&visible_nodes, &conversation_id) {
                Ok(summary) => summary,
                Err(error) => {
                    return effect_error(
                        StatusCode::NOT_FOUND,
                        "KOGWISTAR_CONVERSATION_NOT_FOUND",
                        error.to_string(),
                    );
                }
            };
        let mut payload = rust_native_attested(
            serde_json::to_value(summary).expect("conversation summary serializes"),
        );
        if let Some(object) = payload.as_object_mut() {
            object.remove("schema_version");
            object.remove("implementation_authority");
            object.remove("seam_attestation_version");
            object.remove("seam_crossings");
        }
        json_effect(StatusCode::OK, payload)
    }

    async fn conversation_transcript_effect(
        &self,
        request: &ApiEffectRequest,
    ) -> ApiEffectResponse {
        let namespaces = principal_strings(&request.principal, "ns");
        let namespaces = if namespaces.is_empty() {
            vec!["docs".to_owned()]
        } else {
            namespaces
        };
        if !namespaces
            .iter()
            .any(|namespace| matches!(namespace.as_str(), "*" | "conversation"))
        {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_NAMESPACE_FORBIDDEN",
                "Conversation reads require conversation namespace",
            );
        }
        let Some(conversation_id) = conversation_transcript_id(&request.path_and_query) else {
            return effect_error(
                StatusCode::NOT_FOUND,
                "KOGWISTAR_ROUTE_NOT_FOUND",
                "Conversation transcript route was not found",
            );
        };
        let authorization = ConversationTranscriptAuthorization {
            principal: request.principal.clone(),
        };
        match self
            .conversation_transcript_projection(
                request,
                InternalConversationTranscriptRequest {
                    conversation_id,
                    limit: 10_000,
                },
                authorization,
            )
            .await
        {
            Ok(transcript) => {
                let mut payload = serde_json::to_value(transcript).expect("transcript serializes");
                if let Some(object) = payload.as_object_mut() {
                    object.remove("schema_version");
                    if let Some(turns) = object.get_mut("turns").and_then(Value::as_array_mut) {
                        for turn in turns {
                            if let Some(turn) = turn.as_object_mut() {
                                turn.remove("schema_version");
                            }
                        }
                    }
                }
                json_effect(StatusCode::OK, payload)
            }
            Err(response) => response,
        }
    }
}

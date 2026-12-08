impl PostgresRunApplicationService {
    async fn graph_propose_vector_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Vector graph proposal requires read_graph capability",
            );
        }
        let input = match GraphVectorProposalRequest::parse(&request.body) {
            Ok(input) => input,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
        let where_filter = input
            .where_filter
            .as_ref()
            .filter(|value| value.is_object());
        if let Err(error) = kogwistar_contracts::metadata_filter_matches_from_str(
            &json!({"metadata": {}, "where": where_filter}).to_string(),
        ) {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error.to_string(),
            );
        }
        let scope_value = security_scope_value(&request.principal);
        let scope = GraphScope {
            namespace: scope_value["storage_namespace"]
                .as_str()
                .unwrap_or("default")
                .to_owned(),
            workspace_id: request
                .principal
                .get("workspace_id")
                .or_else(|| request.principal.get("workspace"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            graph_space: request
                .principal
                .get("graph_space")
                .and_then(Value::as_str)
                .map(str::to_owned),
        };
        let (all_nodes, all_edges) = match self.graph_records_snapshot("knowledge", scope).await {
            Ok(records) => records,
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error,
                );
            }
        };
        let principal = graph_acl_principal_from_claims(
            &request.principal,
            scope_value["security_scope"].as_str(),
        );
        let (visible_nodes, visible_edges) =
            graph_records_visible_by_acl(&all_nodes, &all_edges, "knowledge", &principal);
        let pairs = match graph_vector_proposal_pairs(
            &all_nodes,
            &all_edges,
            &visible_nodes,
            &visible_edges,
            &input,
            where_filter,
        ) {
            Ok(pairs) => pairs,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
        json_effect(
            StatusCode::OK,
            rust_native_attested(json!({"pairs": pairs})),
        )
    }

    // PYTHON_PARITY: kogwistar/server/mcp_tools.py::kg_propose_bruteforce
    async fn graph_propose_bruteforce_effect(
        &self,
        request: &ApiEffectRequest,
    ) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Brute-force graph proposal requires read_graph capability",
            );
        }
        let input = match serde_json::from_slice::<ProposeBruteForceRequest>(&request.body) {
            Ok(input) => input,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    format!("Invalid brute-force proposal request: {error}"),
                );
            }
        };
        if brute_force_pair_kinds(&input.pair_kind).is_none()
            || input.allowed_docs.as_ref().is_some_and(|docs| {
                docs.len() > 1000 || docs.iter().any(|doc| doc.trim().is_empty())
            })
            || input
                .anchor_doc_id
                .as_ref()
                .is_some_and(|doc| doc.trim().is_empty())
            || input.limit_per_bucket.is_some_and(|limit| limit > 5000)
            || input
                .where_filter
                .as_ref()
                .is_some_and(|value| !value.is_object())
        {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                "pair_kind, document IDs, where, or limit_per_bucket are invalid or exceed their bounds",
            );
        }
        if let Some(where_filter) = input.where_filter.as_ref()
            && let Err(error) = kogwistar_contracts::metadata_filter_matches_from_str(
                &json!({"metadata": {}, "where": where_filter}).to_string(),
            )
        {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error.to_string(),
            );
        }

        let scope_value = security_scope_value(&request.principal);
        let scope = GraphScope {
            namespace: scope_value["storage_namespace"]
                .as_str()
                .unwrap_or("default")
                .to_owned(),
            workspace_id: request
                .principal
                .get("workspace_id")
                .or_else(|| request.principal.get("workspace"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            graph_space: request
                .principal
                .get("graph_space")
                .and_then(Value::as_str)
                .map(str::to_owned),
        };
        let acl_principal = graph_acl_principal_from_claims(
            &request.principal,
            scope_value["security_scope"].as_str(),
        );
        let result = self
            .store
            .transaction(move |uow| {
                Box::pin(async move {
                    const MAX_INDEX_ROWS: usize = 100_000;
                    const MAX_CANDIDATE_ENTITIES: usize = 100_000;
                    let indexes = GraphIndexTableNames::default();
                    let read_index = |table: &str| GraphProjectionRead {
                        scope: scope.clone(),
                        table: table.to_owned(),
                        ids: None,
                        metadata: MetadataFilter::default(),
                        limit: MAX_INDEX_ROWS + 1,
                    };
                    // Python's `node_docs` join index is scope-free; use it
                    // only for candidate IDs, then reload graph entities with `scope` below.
                    let node_rows = uow
                        .graph_node_document_candidates(
                            &MetadataFilter::default(),
                            MAX_INDEX_ROWS + 1,
                        )
                        .await
                        .map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                    let edge_rows = uow
                        .graph_metadata_projection_records(read_index(&indexes.edge_endpoints))
                        .await
                        .map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                    let document_rows = uow
                        .graph_metadata_projection_records(read_index("gke_documents"))
                        .await
                        .map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                    if node_rows.len() > MAX_INDEX_ROWS
                        || edge_rows.len() > MAX_INDEX_ROWS
                        || document_rows.len() > MAX_INDEX_ROWS
                    {
                        return Err(PostgresStoreError::Backend(
                            "document index scan exceeds 100000 rows".to_owned(),
                        ));
                    }
                    let mut node_ids_by_doc = BTreeMap::<String, BTreeSet<String>>::new();
                    let mut edge_ids_by_doc = BTreeMap::<String, BTreeSet<String>>::new();
                    for row in node_rows {
                        node_ids_by_doc
                            .entry(row.doc_id)
                            .or_default()
                            .insert(row.node_id);
                    }
                    for row in edge_rows {
                        if let (Some(doc_id), Some(edge_id)) = (
                            graph_record_string_id(&row, "doc_id"),
                            graph_record_string_id(&row, "edge_id"),
                        ) {
                            edge_ids_by_doc.entry(doc_id).or_default().insert(edge_id);
                        }
                    }
                    let mut docs = match input.allowed_docs.as_ref().filter(|docs| !docs.is_empty()) {
                        Some(docs) => docs.to_vec(),
                        None => node_ids_by_doc
                            .keys()
                            .chain(edge_ids_by_doc.keys())
                            .chain(document_rows.iter().map(|record| &record.id))
                            .cloned()
                            .collect::<BTreeSet<_>>()
                            .into_iter()
                            .collect(),
                    };
                    if let Some(anchor) = input.anchor_doc_id.as_ref()
                        && !docs.contains(anchor)
                    {
                        docs.insert(0, anchor.clone());
                    }
                    if docs.len() > 1000 {
                        return Err(PostgresStoreError::Backend(
                            "brute-force proposal is limited to 1000 documents".to_owned(),
                        ));
                    }
                    if docs.is_empty() {
                        return Ok(Vec::new());
                    }
                    let selected_docs = docs.iter().collect::<BTreeSet<_>>();
                    let node_ids = node_ids_by_doc
                        .iter()
                        .filter(|(doc, _)| selected_docs.contains(doc))
                        .flat_map(|(_, ids)| ids.iter().cloned())
                        .collect::<BTreeSet<_>>();
                    let edge_ids = edge_ids_by_doc
                        .iter()
                        .filter(|(doc, _)| selected_docs.contains(doc))
                        .flat_map(|(_, ids)| ids.iter().cloned())
                        .collect::<BTreeSet<_>>();
                    if node_ids.len().saturating_add(edge_ids.len()) > MAX_CANDIDATE_ENTITIES {
                        return Err(PostgresStoreError::Backend(
                            "brute-force proposal exceeds 100000 indexed entities".to_owned(),
                        ));
                    }
                    let mut nodes = Vec::new();
                    for batch in node_ids.iter().cloned().collect::<Vec<_>>().chunks(1000) {
                        nodes.extend(
                            uow.graph_projection_records(GraphProjectionRead {
                                scope: scope.clone(),
                                table: indexes.nodes.clone(),
                                ids: Some(batch.to_vec()),
                                metadata: MetadataFilter::default(),
                                limit: batch.len(),
                            })
                            .await
                            .map_err(|error| PostgresStoreError::Backend(error.to_string()))?,
                        );
                    }
                    let mut edges = Vec::new();
                    for batch in edge_ids.iter().cloned().collect::<Vec<_>>().chunks(1000) {
                        edges.extend(
                            uow.graph_projection_records(GraphProjectionRead {
                                scope: scope.clone(),
                                table: indexes.edges.clone(),
                                ids: Some(batch.to_vec()),
                                metadata: MetadataFilter::default(),
                                limit: batch.len(),
                            })
                            .await
                            .map_err(|error| PostgresStoreError::Backend(error.to_string()))?,
                        );
                    }

                    // Match Python's document lookup: current Stage-1 candidates are
                    // eligible, but only after fencing them against canonical events.
                    let mut staged_nodes = BTreeMap::new();
                    let mut staged_edges = BTreeMap::new();
                    for (kind, ids_by_doc, staged_records) in [
                        ("node", &mut node_ids_by_doc, &mut staged_nodes),
                        ("edge", &mut edge_ids_by_doc, &mut staged_edges),
                    ] {
                        let staged = uow
                            .stage1_graph_projections_for_documents(&scope.namespace, kind, &docs)
                            .await
                            .map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                        let staged = staged
                            .into_iter()
                            .filter(|row| {
                                row.namespace == scope.namespace
                                    && row.materialization_status == "pending"
                                    && row.metadata.get("doc_id").and_then(Value::as_str)
                                        .is_some_and(|doc_id| docs.iter().any(|doc| doc == doc_id))
                                    && scope.workspace_id.as_ref().is_none_or(|workspace| {
                                        row.metadata
                                            .get("workspace_id")
                                            .and_then(Value::as_str)
                                            == Some(workspace)
                                    })
                                    && scope.graph_space.as_ref().is_none_or(|graph_space| {
                                        row.metadata
                                            .get("graph_space")
                                            .and_then(Value::as_str)
                                            == Some(graph_space)
                                    })
                            })
                            .collect::<Vec<_>>();
                        if staged.len() > MAX_CANDIDATE_ENTITIES {
                            return Err(PostgresStoreError::Backend(
                                "Stage-1 proposal scan exceeds 100000 candidates".to_owned(),
                            ));
                        }
                        let staged_ids = staged
                            .iter()
                            .map(|row| row.entity_id.clone())
                            .collect::<Vec<_>>();
                        let latest = uow
                            .latest_entity_events(&scope.namespace, kind, &staged_ids)
                            .await
                            .map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                        for row in staged {
                            let Some(event) = latest.get(&row.entity_id) else {
                                continue;
                            };
                            let payload = serde_json::from_str::<Value>(&event.payload_json)
                                .map_err(|error| {
                                    PostgresStoreError::Backend(format!(
                                        "invalid canonical event payload: {error}"
                                    ))
                                })?;
                            let canonical = read_canonical_entity_revision(
                                &[EntityEvent {
                                    namespace: event.namespace.clone(),
                                    seq: event.seq,
                                    event_id: event.event_id.clone(),
                                    entity_kind: event.entity_kind.clone(),
                                    entity_id: event.entity_id.clone(),
                                    op: event.op.clone(),
                                    payload,
                                }],
                                &scope.namespace,
                                kind,
                                &row.entity_id,
                            )
                            .map_err(|error| {
                                PostgresStoreError::Backend(error.to_string())
                            })?;
                            let Some(canonical) = canonical.filter(|revision| {
                                !revision.is_deleted() && revision.revision == row.revision
                            }) else {
                                continue;
                            };
                            let expected_fingerprint =
                                kogwistar_engine::canonical_revision::canonical_revision_job_payload(
                                    &canonical,
                                );
                            let expected_fingerprint = serde_json::from_str::<Value>(
                                &expected_fingerprint,
                            )
                            .ok()
                            .and_then(|value| {
                                value.get("source_fingerprint")?.as_str().map(str::to_owned)
                            });
                            if expected_fingerprint.as_deref()
                                != Some(row.source_fingerprint.as_str())
                            {
                                continue;
                            }
                            let doc_id = row
                                .metadata
                                .get("doc_id")
                                .and_then(Value::as_str)
                                .expect("filtered Stage-1 row has a document ID")
                                .to_owned();
                            ids_by_doc
                                .entry(doc_id)
                                .or_default()
                                .insert(row.entity_id.clone());
                            staged_records.insert(
                                row.entity_id.clone(),
                                GraphRecord {
                                    id: row.entity_id,
                                    document: Some(row.document),
                                    metadata: row.metadata,
                                    embedding: None,
                                },
                            );
                        }
                    }
                    if node_ids_by_doc
                        .values()
                        .map(BTreeSet::len)
                        .sum::<usize>()
                        .saturating_add(
                            edge_ids_by_doc.values().map(BTreeSet::len).sum::<usize>(),
                        )
                        > MAX_CANDIDATE_ENTITIES
                    {
                        return Err(PostgresStoreError::Backend(
                            "brute-force proposal exceeds 100000 indexed and staged entities"
                                .to_owned(),
                        ));
                    }
                    let existing_node_ids = nodes
                        .iter()
                        .map(|record| record.id.clone())
                        .collect::<BTreeSet<_>>();
                    nodes.extend(
                        staged_nodes
                            .into_iter()
                            .filter_map(|(id, record)| (!existing_node_ids.contains(&id)).then_some(record)),
                    );
                    let existing_edge_ids = edges
                        .iter()
                        .map(|record| record.id.clone())
                        .collect::<BTreeSet<_>>();
                    edges.extend(
                        staged_edges
                            .into_iter()
                            .filter_map(|(id, record)| (!existing_edge_ids.contains(&id)).then_some(record)),
                    );
                    let entity_ids = nodes
                        .iter()
                        .chain(edges.iter())
                        .map(|record| record.id.clone())
                        .collect::<BTreeSet<_>>();
                    let mut acl_index = GraphAclIndex::default();
                    let entity_ids = entity_ids.into_iter().collect::<Vec<_>>();
                    for batch in entity_ids.chunks(10_000) {
                        let acl_records = uow
                            .graph_acl_records_for_entities(&scope, "knowledge", batch)
                            .await
                            .map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                        acl_index.extend_from_records(&acl_records, "knowledge");
                    }
                    let (nodes, edges) = graph_records_visible_by_acl_with_index(
                        &nodes,
                        &edges,
                        &acl_index,
                        &acl_principal,
                    );
                    let nodes = nodes
                        .into_iter()
                        .filter(|record| {
                            !matches!(
                                record
                                    .metadata
                                    .get("lifecycle_status")
                                    .and_then(Value::as_str),
                                Some("deleted" | "tombstoned")
                            )
                        })
                        .map(|record| (record.id.clone(), record))
                        .collect::<BTreeMap<_, _>>();
                    let edges = edges
                        .into_iter()
                        .filter(|record| {
                            !matches!(
                                record
                                    .metadata
                                    .get("lifecycle_status")
                                    .and_then(Value::as_str),
                                Some("deleted" | "tombstoned")
                            )
                        })
                        .map(|record| (record.id.clone(), record))
                        .collect::<BTreeMap<_, _>>();
                    brute_force_proposal_pairs(
                        &docs,
                        &node_ids_by_doc,
                        &edge_ids_by_doc,
                        &nodes,
                        &edges,
                        &input,
                    )
                    .map_err(PostgresStoreError::Backend)
                })
            })
            .await;
        match result {
            Ok(pairs) => json_effect(
                StatusCode::OK,
                rust_native_attested(json!({"pairs": pairs})),
            ),
            Err(error) => effect_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "KOGWISTAR_STORE_ERROR",
                error.to_string(),
            ),
        }
    }

    // PYTHON_PARITY: kogwistar/server/mcp_tools.py::_load_persisted_graph
    async fn graph_load_persisted_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Persisted graph lookup requires read_graph capability",
            );
        }
        let input = match serde_json::from_slice::<LoadPersistedGraphRequest>(&request.body) {
            Ok(input) => input,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    format!("Invalid persisted graph lookup request: {error}"),
                );
            }
        };
        if input.doc_ids.is_empty()
            || input.doc_ids.len() > 1000
            || input.doc_ids.iter().any(|doc| doc.trim().is_empty())
            || input
                .insertion_method
                .as_ref()
                .is_some_and(|method| method.trim().is_empty())
        {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                "doc_ids must contain 1 to 1000 non-empty IDs and insertion_method must be non-empty when provided",
            );
        }

        let scope_value = security_scope_value(&request.principal);
        let scope = GraphScope {
            namespace: scope_value["storage_namespace"]
                .as_str()
                .unwrap_or("default")
                .to_owned(),
            workspace_id: request
                .principal
                .get("workspace_id")
                .or_else(|| request.principal.get("workspace"))
                .and_then(Value::as_str)
                .map(str::to_owned),
            graph_space: request
                .principal
                .get("graph_space")
                .and_then(Value::as_str)
                .map(str::to_owned),
        };
        let acl_principal = graph_acl_principal_from_claims(
            &request.principal,
            scope_value["security_scope"].as_str(),
        );
        let docs = input.doc_ids.clone();
        let insertion_method = input.insertion_method.clone();
        let namespace = scope.namespace.clone();
        let result = self
            .store
            .transaction(move |uow| {
                Box::pin(async move {
                    let indexes = GraphIndexTableNames::default();
                    let mut node_ids = BTreeSet::new();
                    let mut edge_ids = BTreeSet::new();
                    let mut valid_stage1_nodes = BTreeMap::new();
                    let mut valid_stage1_edges = BTreeMap::new();
                    for doc_id in &docs {
                        let index_filter = |with_method: bool| {
                            let mut equals = BTreeMap::new();
                            equals.insert("doc_id".to_owned(), json!(doc_id));
                            if with_method
                                && let Some(method) = insertion_method.as_ref() {
                                    equals.insert("insertion_method".to_owned(), json!(method));
                                }
                            MetadataFilter { equals }
                        };
                        let node_table = if insertion_method.is_some() {
                            &indexes.node_refs
                        } else {
                            &indexes.node_docs
                        };
                        let edge_table = if insertion_method.is_some() {
                            &indexes.edge_refs
                        } else {
                            &indexes.edge_endpoints
                        };
                        let node_filter = index_filter(insertion_method.is_some());
                        let node_ids_for_doc: Vec<String> = if insertion_method.is_none() {
                            uow.graph_node_document_candidates(&node_filter, 100_001)
                                .await
                                .map(|rows| rows.into_iter().map(|row| row.node_id).collect())
                        } else {
                            uow.graph_metadata_projection_records(GraphProjectionRead {
                                scope: scope.clone(),
                                table: node_table.clone(),
                                ids: None,
                                metadata: node_filter,
                                limit: 100_001,
                            })
                            .await
                            .map(|rows| {
                                rows.iter()
                                    .filter_map(|row| graph_record_string_id(row, "node_id"))
                                    .collect()
                            })
                        }
                        .map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                        let edge_rows = uow
                            .graph_metadata_projection_records(GraphProjectionRead {
                                scope: scope.clone(),
                                table: edge_table.clone(),
                                ids: None,
                                metadata: index_filter(insertion_method.is_some()),
                                limit: 100_001,
                            })
                            .await
                            .map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                        if node_ids_for_doc.len() > 100_000 || edge_rows.len() > 100_000 {
                            return Err(PostgresStoreError::Backend(
                                "document join-index result exceeds 100000 records".to_owned(),
                            ));
                        }
                        node_ids.extend(node_ids_for_doc);
                        for row in edge_rows {
                            if let Some(id) = graph_record_string_id(&row, "edge_id") {
                                edge_ids.insert(id);
                            }
                        }
                    }

                    if insertion_method.is_none() {
                        for (kind, ids, valid_rows) in [
                            ("node", &mut node_ids, &mut valid_stage1_nodes),
                            ("edge", &mut edge_ids, &mut valid_stage1_edges),
                        ] {
                            let staged = uow
                                .stage1_graph_projections_for_documents(&namespace, kind, &docs)
                                .await.map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                            let staged = staged.into_iter().filter(|row| {
                                row.materialization_status == "pending"
                                    && row.metadata.get("doc_id").and_then(Value::as_str)
                                        .is_some_and(|doc_id| docs.iter().any(|requested| requested == doc_id))
                            }).collect::<Vec<_>>();
                            let entity_ids = staged.iter().map(|row| row.entity_id.clone()).collect::<Vec<_>>();
                            let latest = uow.latest_entity_events(&namespace, kind, &entity_ids)
                                .await.map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                            for row in staged {
                                let Some(event) = latest.get(&row.entity_id) else { continue };
                                let payload = serde_json::from_str::<Value>(&event.payload_json)
                                    .map_err(|error| PostgresStoreError::Backend(format!("invalid canonical event payload: {error}")))?;
                                let canonical = read_canonical_entity_revision(&[EntityEvent {
                                    namespace: event.namespace.clone(), seq: event.seq,
                                    event_id: event.event_id.clone(), entity_kind: event.entity_kind.clone(),
                                    entity_id: event.entity_id.clone(), op: event.op.clone(), payload,
                                }], &namespace, kind, &row.entity_id)
                                    .map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                                let Some(canonical) = canonical.filter(|revision| {
                                    !revision.is_deleted() && revision.revision == row.revision
                                }) else { continue };
                                let canonical_payload = kogwistar_engine::canonical_revision::canonical_revision_job_payload(&canonical);
                                let expected = serde_json::from_str::<Value>(&canonical_payload)
                                    .ok().and_then(|value| value.get("source_fingerprint").and_then(Value::as_str).map(str::to_owned));
                                if expected.as_deref() != Some(row.source_fingerprint.as_str()) { continue; }
                                ids.insert(row.entity_id.clone());
                                valid_rows.insert(row.entity_id.clone(), row);
                            }
                        }
                    }

                    if node_ids.len().saturating_add(edge_ids.len()) > 100_000 {
                        return Err(PostgresStoreError::Backend(
                            "persisted graph result exceeds 100000 entities".to_owned(),
                        ));
                    }
                    let read = |table: &str, ids: &[String]| GraphProjectionRead {
                        scope: scope.clone(), table: table.to_owned(),
                        ids: Some(ids.to_vec()),
                        metadata: MetadataFilter::default(), limit: ids.len(),
                    };
                    let node_ids_vec = node_ids.iter().cloned().collect::<Vec<_>>();
                    let edge_ids_vec = edge_ids.iter().cloned().collect::<Vec<_>>();
                    let mut nodes = if node_ids_vec.is_empty() {
                        Vec::new()
                    } else {
                        uow.graph_projection_records(read(&indexes.nodes, &node_ids_vec)).await
                            .map_err(|error| PostgresStoreError::Backend(error.to_string()))?
                    };
                    let edges = if edge_ids_vec.is_empty() {
                        Vec::new()
                    } else {
                        uow.graph_projection_records(read(&indexes.edges, &edge_ids_vec)).await
                            .map_err(|error| PostgresStoreError::Backend(error.to_string()))?
                    };
                    let found_node_ids = nodes.iter().map(|record| record.id.clone()).collect::<BTreeSet<_>>();
                    for (entity_id, row) in valid_stage1_nodes {
                        if node_ids.contains(&entity_id) && !found_node_ids.contains(&entity_id) {
                            nodes.push(GraphRecord { id: row.entity_id, document: Some(row.document), metadata: row.metadata, embedding: None });
                        }
                    }
                    let found_edge_ids = edges.iter().map(|record| record.id.clone()).collect::<BTreeSet<_>>();
                    let mut all_edges = edges;
                    for (entity_id, row) in valid_stage1_edges {
                        if edge_ids.contains(&entity_id) && !found_edge_ids.contains(&entity_id) {
                            all_edges.push(GraphRecord { id: row.entity_id, document: Some(row.document), metadata: row.metadata, embedding: None });
                        }
                    }
                    let endpoint_ids = all_edges.iter().flat_map(|edge| {
                        graph_record_string_ids(edge, "source_ids").into_iter()
                            .chain(graph_record_string_ids(edge, "target_ids"))
                    }).collect::<BTreeSet<_>>();
                    let selected_node_ids = node_ids.iter().cloned().collect::<BTreeSet<_>>();
                    let extra_endpoint_ids = endpoint_ids.difference(&selected_node_ids).cloned().collect::<Vec<_>>();
                    if !extra_endpoint_ids.is_empty() {
                        nodes.extend(uow.graph_projection_records(read(&indexes.nodes, &extra_endpoint_ids)).await
                            .map_err(|error| PostgresStoreError::Backend(error.to_string()))?);
                    }
                    let acl_ids = nodes.iter().chain(all_edges.iter()).map(|record| record.id.clone()).collect::<BTreeSet<_>>();
                    let mut acl_index = GraphAclIndex::default();
                    let acl_entity_ids = acl_ids.into_iter().collect::<Vec<_>>();
                    for batch in acl_entity_ids.chunks(10_000) {
                        let acl_records = uow.graph_acl_records_for_entities(
                            &scope, "knowledge", batch,
                        ).await.map_err(|error| PostgresStoreError::Backend(error.to_string()))?;
                        acl_index.extend_from_records(&acl_records, "knowledge");
                    }
                    let (visible_nodes, visible_edges) = graph_records_visible_by_acl_with_index(
                        &nodes, &all_edges, &acl_index, &acl_principal,
                    );
                    let node_ids = visible_nodes.iter().filter(|record| selected_node_ids.contains(&record.id))
                        .filter(|record| !matches!(record.metadata.get("lifecycle_status").and_then(Value::as_str), Some("deleted" | "tombstoned")))
                        .map(|record| record.id.clone()).collect::<BTreeSet<_>>();
                    let selected_edge_ids = edge_ids;
                    let edge_ids = visible_edges.iter().filter(|record| selected_edge_ids.contains(&record.id))
                        .filter(|record| !matches!(record.metadata.get("lifecycle_status").and_then(Value::as_str), Some("deleted" | "tombstoned")))
                        .map(|record| record.id.clone()).collect::<BTreeSet<_>>();
                    Ok((node_ids.into_iter().collect::<Vec<_>>(), edge_ids.into_iter().collect::<Vec<_>>()))
                })
            })
            .await;
        match result {
            Ok((node_ids, edge_ids)) => json_effect(
                StatusCode::OK,
                rust_native_attested(json!({
                    "node_ids": node_ids,
                    "edge_ids": edge_ids,
                })),
            ),
            Err(error) => effect_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "KOGWISTAR_STORE_ERROR",
                error.to_string(),
            ),
        }
    }

    // PYTHON_PARITY: kogwistar/server/bootstrap.py::build_graph_engine(graph_type=...)
}

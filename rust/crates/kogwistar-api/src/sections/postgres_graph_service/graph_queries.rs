impl PostgresRunApplicationService {
    async fn graph_neighbors_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Graph read requires read_graph capability",
            );
        }
        let input = match parse_graph_neighbors_request(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error.to_string(),
                );
            }
        };
        let rid = input.rid.trim();
        let doc_id = input.doc_id.as_deref();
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
        let (nodes, edges) = match self.graph_records_snapshot(&input.truth_graph, scope).await {
            Ok(records) => records,
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_STORE_ERROR",
                    error,
                );
            }
        };
        let resolved_rid = match input.resolve_mode {
            GraphNeighborsResolveModeV1::ActiveOnly => Some(rid.to_owned()),
            GraphNeighborsResolveModeV1::Redirect => {
                if nodes.iter().any(|node| node.id == rid) {
                    resolve_graph_node_redirect_id(rid, &nodes)
                } else {
                    resolve_graph_edge_redirect_id(rid, &edges)
                }
            }
        };
        let principal = graph_acl_principal_from_claims(
            &request.principal,
            scope_value["security_scope"].as_str(),
        );
        let (nodes, edges) =
            graph_records_visible_by_acl(&nodes, &edges, input.truth_graph.trim(), &principal);
        let neighbors = graph_neighbors_from_records(
            resolved_rid.as_deref().unwrap_or_default(),
            &nodes,
            &edges,
            doc_id,
        );
        json_effect(
            StatusCode::OK,
            rust_native_attested(json!({
                "nodes": neighbors.nodes.into_iter().collect::<Vec<_>>(),
                "edges": neighbors.edges.into_iter().collect::<Vec<_>>(),
            })),
        )
    }

    async fn authorized_vector_candidate_ids(
        &self,
        store: &PostgresStore,
        scope: &GraphScope,
        truth_graph: &str,
        entity_kind: &str,
        candidates_by_query: &[Vec<GraphRecord>],
        principal: &GraphAclPrincipal,
    ) -> Result<BTreeSet<String>, String> {
        let mut seen_candidate_ids = BTreeSet::new();
        let candidates = candidates_by_query
            .iter()
            .flatten()
            .filter(|record| seen_candidate_ids.insert(record.id.clone()))
            .cloned()
            .collect::<Vec<_>>();
        let (nodes, edges) = if entity_kind == "node" {
            (candidates, Vec::new())
        } else {
            let mut edges = candidates;
            let mut known_edge_ids = edges
                .iter()
                .map(|record| record.id.clone())
                .collect::<BTreeSet<_>>();
            let mut frontier = edges
                .iter()
                .flat_map(|record| {
                    graph_record_string_ids(record, "source_edge_ids")
                        .into_iter()
                        .chain(graph_record_string_ids(record, "target_edge_ids"))
                })
                .collect::<BTreeSet<_>>();
            while !frontier.is_empty() {
                let pending = frontier
                    .iter()
                    .filter(|edge_id| !known_edge_ids.contains(*edge_id))
                    .cloned()
                    .collect::<Vec<_>>();
                frontier.clear();
                if pending.is_empty() {
                    break;
                }
                if known_edge_ids.len().saturating_add(pending.len()) > 10_000 {
                    return Err("edge ACL dependency closure exceeds 10000 records".to_owned());
                }
                let referenced = graph_projection_records_all(
                    store,
                    GraphProjectionRead {
                        scope: scope.clone(),
                        table: "gke_edges".to_owned(),
                        ids: Some(pending),
                        metadata: MetadataFilter::default(),
                        limit: 10_000,
                    },
                )
                .await
                .map_err(|error| error.to_string())?;
                for record in referenced {
                    if !known_edge_ids.insert(record.id.clone()) {
                        continue;
                    }
                    frontier.extend(graph_record_string_ids(&record, "source_edge_ids"));
                    frontier.extend(graph_record_string_ids(&record, "target_edge_ids"));
                    edges.push(record);
                }
            }
            let node_ids = edges
                .iter()
                .flat_map(|record| {
                    graph_record_string_ids(record, "source_ids")
                        .into_iter()
                        .chain(graph_record_string_ids(record, "target_ids"))
                })
                .collect::<BTreeSet<_>>();
            let nodes = if node_ids.is_empty() {
                Vec::new()
            } else {
                graph_projection_records_all(
                    store,
                    GraphProjectionRead {
                        scope: scope.clone(),
                        table: "gke_nodes".to_owned(),
                        ids: Some(node_ids.into_iter().collect()),
                        metadata: MetadataFilter::default(),
                        limit: 10_000,
                    },
                )
                .await
                .map_err(|error| error.to_string())?
            };
            (nodes, edges)
        };
        let entity_ids = nodes
            .iter()
            .chain(edges.iter())
            .map(|record| record.id.clone())
            .collect::<BTreeSet<_>>();
        let acl_records = store
            .graph_acl_records_for_entities(
                scope,
                truth_graph,
                &entity_ids.into_iter().collect::<Vec<_>>(),
            )
            .await
            .map_err(|error| error.to_string())?;
        let mut acl_index = GraphAclIndex::default();
        acl_index.extend_from_records(&acl_records, truth_graph);
        let (visible_nodes, visible_edges) =
            graph_records_visible_by_acl_with_index(&nodes, &edges, &acl_index, principal);
        Ok(visible_nodes
            .iter()
            .chain(visible_edges.iter())
            .map(|record| record.id.clone())
            .collect())
    }

    async fn search_index_hybrid_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Search-index query requires read_graph capability",
            );
        }
        let (query, limit, resolve_node) =
            match crate::search_index_fts::parse_hybrid_search_query(&request.path_and_query) {
                Ok(parsed) => parsed,
                Err(error) => {
                    return effect_error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "KOGWISTAR_INVALID_REQUEST",
                        error,
                    );
                }
            };
        let (Some(provider), Some(fts)) = (
            self.embedding_provider.as_ref(),
            self.search_index_fts.as_ref(),
        ) else {
            return effect_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "KOGWISTAR_SEARCH_INDEX_UNAVAILABLE",
                "Search-index embedding or FTS storage is not configured",
            );
        };
        let graph_store = self.graph_store_for_type(&self.graph_role);
        let hits = match crate::search_index_fts::hybrid_search(
            fts,
            graph_store,
            "gke_node_index",
            provider.as_ref(),
            &query,
            limit,
        )
        .await
        {
            Ok(hits) => hits,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_SEARCH_INDEX_ERROR",
                    error,
                );
            }
        };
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
        let node_ids = hits
            .iter()
            .map(|hit| hit.node_id.clone())
            .filter(|id| !id.is_empty())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let mut canonical_nodes = if node_ids.is_empty() {
            Vec::new()
        } else {
            match graph_projection_records_all(
                graph_store,
                GraphProjectionRead {
                    scope: scope.clone(),
                    table: "gke_nodes".to_owned(),
                    ids: Some(node_ids.clone()),
                    metadata: MetadataFilter::default(),
                    limit: node_ids.len(),
                },
            )
            .await
            {
                Ok(nodes) => nodes,
                Err(error) => {
                    return effect_error(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "KOGWISTAR_GRAPH_READ_ERROR",
                        error.to_string(),
                    );
                }
            }
        };
        canonical_nodes.retain(|record| {
            !matches!(
                record
                    .metadata
                    .get("lifecycle_status")
                    .and_then(Value::as_str),
                Some("tombstoned" | "deleted")
            )
        });
        let principal = graph_acl_principal_from_claims(
            &request.principal,
            scope_value["security_scope"].as_str(),
        );
        let visible_ids = match self
            .authorized_vector_candidate_ids(
                graph_store,
                &scope,
                &self.graph_role,
                "node",
                &[canonical_nodes.clone()],
                &principal,
            )
            .await
        {
            Ok(ids) => ids,
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_ACL_QUERY_ERROR",
                    error,
                );
            }
        };
        canonical_nodes.retain(|record| visible_ids.contains(&record.id));
        json_effect(
            StatusCode::OK,
            crate::search_index_fts::project_hybrid_search_result(
                &query,
                &hits,
                &canonical_nodes,
                resolve_node,
                limit,
            ),
        )
    }

    // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/postgres_graph_service.rs#graph_vector_query_effect; python=kogwistar/engine_core/subsystems/acl.py#ACLAwareReadSubsystem.query_nodes; fixture=contracts/golden/graph-acl-vector-query-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/graph_query_contracts.rs#postgres_graph_vector_query_is_scoped_acl_filtered_and_rank_stable_when_dsn_available; python_test=tests/mcp/test_chat_mcp_graph_reads.py#test_acl_vector_query_matches_shared_python_rust_ranking_fixture
    async fn graph_vector_query_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Graph vector query requires read_graph capability",
            );
        }
        let input = match parse_graph_vector_query_request(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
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
        let table = if input.entity_kind == "node" {
            "gke_nodes"
        } else {
            "gke_edges"
        };
        let principal = graph_acl_principal_from_claims(
            &request.principal,
            scope_value["security_scope"].as_str(),
        );

        let mut all_ids = Vec::with_capacity(input.query_embeddings.len());
        let mut all_documents = Vec::with_capacity(input.query_embeddings.len());
        let mut all_metadatas = Vec::with_capacity(input.query_embeddings.len());
        let mut all_embeddings = Vec::with_capacity(input.query_embeddings.len());
        let mut all_distances = Vec::with_capacity(input.query_embeddings.len());
        let queries = input
            .query_embeddings
            .iter()
            .map(|embedding| GraphProjectionVectorQuery {
                scope: scope.clone(),
                table: table.to_owned(),
                query: VectorQuery {
                    embedding: embedding.clone(),
                    limit: input.n_results,
                    metadata: input.where_filter.clone(),
                    metric: input.metric,
                },
                embedding_dim: embedding.len(),
            })
            .collect();
        let graph_store = self.graph_store_for_type(&input.truth_graph);
        let matches_by_query = match graph_store
            .graph_projection_vector_query_batch_excluding_metadata(
                queries,
                BTreeMap::from([("entity_type".to_owned(), json!("acl_record"))]),
            )
            .await
        {
            Ok(matches) => matches,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_VECTOR_QUERY_ERROR",
                    error.to_string(),
                );
            }
        };
        let candidate_rows = matches_by_query
            .iter()
            .map(|matches| {
                matches
                    .iter()
                    .map(|matched| matched.record.clone())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let visible_ids = match self
            .authorized_vector_candidate_ids(
                graph_store,
                &scope,
                &input.truth_graph,
                &input.entity_kind,
                &candidate_rows,
                &principal,
            )
            .await
        {
            Ok(ids) => ids,
            Err(error) => {
                return effect_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "KOGWISTAR_ACL_QUERY_ERROR",
                    error,
                );
            }
        };
        for matches in matches_by_query {
            let visible_matches = matches
                .into_iter()
                .filter(|matched| {
                    !matched
                        .record
                        .metadata
                        .get("lifecycle_status")
                        .and_then(Value::as_str)
                        .is_some_and(|status| matches!(status, "tombstoned" | "deleted"))
                        && visible_ids.contains(&matched.record.id)
                })
                .collect::<Vec<_>>();
            all_ids.push(
                visible_matches
                    .iter()
                    .map(|matched| json!(matched.record.id))
                    .collect::<Vec<_>>(),
            );
            if input.include.iter().any(|field| field == "documents") {
                all_documents.push(
                    visible_matches
                        .iter()
                        .map(|matched| json!(matched.record.document))
                        .collect::<Vec<_>>(),
                );
            }
            if input.include.iter().any(|field| field == "metadatas") {
                all_metadatas.push(
                    visible_matches
                        .iter()
                        .map(|matched| json!(matched.record.metadata))
                        .collect::<Vec<_>>(),
                );
            }
            if input.include.iter().any(|field| field == "embeddings") {
                all_embeddings.push(
                    visible_matches
                        .iter()
                        .map(|matched| json!(matched.record.embedding))
                        .collect::<Vec<_>>(),
                );
            }
            if input.include.iter().any(|field| field == "distances") {
                all_distances.push(
                    visible_matches
                        .iter()
                        .map(|matched| json!(matched.distance))
                        .collect::<Vec<_>>(),
                );
            }
        }
        let mut response = serde_json::Map::new();
        response.insert("ids".to_owned(), json!(all_ids));
        if input.include.iter().any(|field| field == "documents") {
            response.insert("documents".to_owned(), json!(all_documents));
        }
        if input.include.iter().any(|field| field == "metadatas") {
            response.insert("metadatas".to_owned(), json!(all_metadatas));
        }
        if input.include.iter().any(|field| field == "embeddings") {
            response.insert("embeddings".to_owned(), json!(all_embeddings));
        }
        if input.include.iter().any(|field| field == "distances") {
            response.insert("distances".to_owned(), json!(all_distances));
        }
        json_effect(
            StatusCode::OK,
            rust_native_attested(Value::Object(response)),
        )
    }

    async fn graph_find_edges_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Graph read requires read_graph capability",
            );
        }
        let input = match parse_graph_find_edges_request(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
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
        let (nodes, edges) = match self.graph_records_snapshot("knowledge", scope).await {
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
        let (nodes, edges) = graph_records_visible_by_acl(&nodes, &edges, "knowledge", &principal);
        let query = GraphFindEdgesQuery {
            relation: input.relation,
            src_label_contains: input.src_label_contains,
            tgt_label_contains: input.tgt_label_contains,
            doc_id: input.doc_id,
        };
        json_effect(
            StatusCode::OK,
            rust_native_attested(json!({
                "edges": graph_find_edges_from_records(&query, &nodes, &edges),
            })),
        )
    }

    async fn graph_shortest_path_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Graph read requires read_graph capability",
            );
        }
        let input: GraphShortestPathRequest = match serde_json::from_slice(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error.to_string(),
                );
            }
        };
        if input.src_id.trim().is_empty() || input.dst_id.trim().is_empty() || input.max_depth > 128
        {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                "src_id and dst_id are required and max_depth must be <= 128",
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
        let (nodes, edges) = match self.graph_records_snapshot("knowledge", scope).await {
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
        let (nodes, edges) = graph_records_visible_by_acl(&nodes, &edges, "knowledge", &principal);
        let query = GraphShortestPathQuery {
            src_id: input.src_id,
            dst_id: input.dst_id,
            doc_id: input.doc_id,
            max_depth: input.max_depth,
        };
        json_effect(
            StatusCode::OK,
            rust_native_attested(json!({
                "path": graph_shortest_path_from_records(&query, &nodes, &edges),
            })),
        )
    }

    async fn graph_k_hop_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Graph read requires read_graph capability",
            );
        }
        let input: GraphKHopRequest = match serde_json::from_slice(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error.to_string(),
                );
            }
        };
        if input.start_ids.is_empty() || input.start_ids.iter().any(|id| id.trim().is_empty()) {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                "start_ids must contain at least one non-empty ID",
            );
        }
        if input.k > 32 {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                "k must be <= 32",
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
        let (nodes, edges) = match self.graph_records_snapshot("knowledge", scope).await {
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
        let (nodes, edges) = graph_records_visible_by_acl(&nodes, &edges, "knowledge", &principal);
        let query = GraphKHopQuery {
            start_ids: input.start_ids,
            k: input.k,
            doc_id: input.doc_id,
        };
        let layers = graph_k_hop_from_records(&query, &nodes, &edges)
            .into_iter()
            .map(|layer| {
                json!({
                    "nodes": layer.nodes.into_iter().collect::<Vec<_>>(),
                    "edges": layer.edges.into_iter().collect::<Vec<_>>(),
                })
            })
            .collect::<Vec<_>>();
        json_effect(
            StatusCode::OK,
            rust_native_attested(json!({
                "layers": layers,
            })),
        )
    }

    async fn graph_visualization_effect(
        &self,
        request: &ApiEffectRequest,
        cytoscape: bool,
    ) -> ApiEffectResponse {
        if !capability_allowed(request, &self.capabilities, "read_graph", &["read_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Graph read requires read_graph capability",
            );
        }
        let input: GraphVisualizationRequest = match serde_json::from_slice(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error.to_string(),
                );
            }
        };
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
        let truth_graph = input.truth_graph();
        let store = self.graph_store_for_type(truth_graph);
        let (nodes, edges) = match self.graph_records_snapshot_from(store, scope).await {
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
        let (nodes, edges) = graph_records_visible_by_acl(&nodes, &edges, truth_graph, &principal);
        let result = if cytoscape {
            graph_viz_cytoscape_from_records(
                &nodes,
                &edges,
                input.doc_id.as_deref(),
                &input.mode,
                input.insertion_method.as_deref(),
            )
        } else {
            graph_viz_d3_from_records(
                &nodes,
                &edges,
                input.doc_id.as_deref(),
                &input.mode,
                input.insertion_method.as_deref(),
            )
        };
        json_effect(StatusCode::OK, rust_native_attested(result))
    }
}

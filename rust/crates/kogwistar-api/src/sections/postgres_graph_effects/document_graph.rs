impl PostgresRunApplicationService {
    async fn execute_document_graph_effects(
        &self,
        request: &ApiEffectRequest,
    ) -> Option<ApiEffectResponse> {
        if request.method == "POST" && request.path_and_query == INTERNAL_DOCUMENT_LOOKUP_ROUTE {
            return Some(document_id_lookup_effect(request, &self.store, &self.capabilities).await);
        }
        if is_document_projection_route(&request.method, &request.path_and_query) {
            let public_upsert =
                request.path_and_query.split('?').next() == Some(PUBLIC_DOCUMENT_UPSERT_ROUTE);
            let response = self.document_projection_effect(request).await;
            if public_upsert && response.status == StatusCode::OK {
                return Some(json_effect(StatusCode::OK, json!({"status": "ok"})));
            }
            return Some(response);
        }
        if is_public_document_tree_upsert_route(&request.method, &request.path_and_query) {
            return Some(self.public_document_tree_upsert_effect(request).await);
        }
        if is_public_graph_upsert_route(&request.method, &request.path_and_query) {
            return Some(self.public_graph_upsert_effect(request).await);
        }
        if is_public_wisdom_graph_upsert_route(&request.method, &request.path_and_query) {
            return Some(self.public_wisdom_graph_upsert_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == WISDOM_SEMANTIC_SEED_EXPAND_ROUTE {
            return Some(self.wisdom_semantic_seed_expand_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == GRAPH_SEMANTIC_SEED_EXPAND_ROUTE {
            return Some(self.graph_semantic_seed_expand_effect(request).await);
        }
        if let Some(response) = visualization_shell_effect(request) {
            return Some(response);
        }
        if let Some(response) = document_graph_validation_effect(request) {
            return Some(response);
        }
        if let Some(response) = capability_effect(request, &self.capabilities) {
            return Some(response);
        }
        if let Some(response) = syscall_read_effect(request, &self.capabilities) {
            return Some(response);
        }
        if request.method == "POST"
            && let Some(op) = syscall_operation(&request.path_and_query)
        {
            return Some(self.syscall_effect(request, &op).await);
        }
        if let Some(response) = designer_capabilities_effect(request, &self.capabilities) {
            return Some(response);
        }
        if let Some((workflow_id, route)) = workflow_design_route(&request.path_and_query) {
            return Some(
                self.workflow_design_effect(request, &workflow_id, route)
                    .await,
            );
        }
        if let Some(response) = self.service_read(request).await {
            return Some(response);
        }
        if request.method == "POST"
            && request.path_and_query.split('?').next() == Some("/api/workflow/services")
        {
            return Some(self.declare_service(request).await);
        }
        if request.method == "POST"
            && let Some(service_id) = service_trigger_route(&request.path_and_query)
        {
            return Some(self.trigger_service(request, &service_id).await);
        }
        if request.method == "POST"
            && let Some(service_id) = service_repair_route(&request.path_and_query)
        {
            return Some(
                self.repair_service_projections(request, service_id.as_deref())
                    .await,
            );
        }
        if request.method == "POST"
            && let Some((service_id, enabled)) = service_enabled_route(&request.path_and_query)
        {
            return Some(
                self.set_service_enabled(request, &service_id, enabled)
                    .await,
            );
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
            return Some(self.record_service_heartbeat(request, service_id).await);
        }
        if request.method == "POST"
            && let Some(run_id) = dead_letter_replay_run_id(&request.path_and_query)
        {
            return Some(self.replay_dead_letter(request, &run_id).await);
        }
        if request.method == "POST"
            && request.path_and_query.split('?').next()
                == Some("/api/workflow/messages/repair-orphans")
        {
            return Some(self.repair_orphaned_messages(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_RUNTIME_CLAIM_ROUTE {
            return Some(self.claim_runtime_work(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_RUNTIME_RESULTS_ROUTE {
            return Some(self.apply_runtime_result(request).await);
        }
        if request.method == "POST"
            && request.path_and_query == INTERNAL_RUNTIME_NATIVE_EXECUTE_ROUTE
        {
            return Some(self.execute_native_runtime_step(request).await);
        }
        if request.method == "POST"
            && request.path_and_query == INTERNAL_CONVERSATION_TRANSCRIPT_ROUTE
        {
            return Some(self.internal_conversation_transcript_effect(request).await);
        }
        if request.method == "POST"
            && request.path_and_query == INTERNAL_CONVERSATION_CONTEXT_SNAPSHOT_ROUTE
        {
            return Some(self.internal_context_snapshot_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_MUTATIONS_ROUTE {
            return Some(self.apply_internal_graph_mutations(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_LOAD_PERSISTED_ROUTE
        {
            return Some(self.graph_load_persisted_effect(request).await);
        }
        if request.method == "POST"
            && request.path_and_query == INTERNAL_GRAPH_PROPOSE_BRUTE_FORCE_ROUTE
        {
            return Some(self.graph_propose_bruteforce_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_PROPOSE_VECTOR_ROUTE
        {
            return Some(self.graph_propose_vector_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_NEIGHBORS_ROUTE {
            return Some(self.graph_neighbors_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_VECTOR_QUERY_ROUTE {
            return Some(self.graph_vector_query_effect(request).await);
        }
        if request.method == "POST"
            && request.path_and_query.split('?').next() == Some("/api/add_index_entries")
        {
            return Some(
                crate::search_index_fts::search_index_upsert_effect(
                    request,
                    &self.capabilities,
                    &self.store,
                    &self.store,
                    "gke_node_index",
                    self.search_index_fts.as_deref(),
                    self.embedding_provider.as_deref(),
                )
                .await,
            );
        }
        if request.method == "GET"
            && request.path_and_query.split('?').next() == Some("/api/search_index_hybrid")
        {
            return Some(self.search_index_hybrid_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_FIND_EDGES_ROUTE {
            return Some(self.graph_find_edges_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_SHORTEST_PATH_ROUTE
        {
            return Some(self.graph_shortest_path_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_K_HOP_ROUTE {
            return Some(self.graph_k_hop_effect(request).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_VIZ_D3_ROUTE {
            return Some(self.graph_visualization_effect(request, false).await);
        }
        if request.method == "POST" && request.path_and_query == INTERNAL_GRAPH_VIZ_CYTOSCAPE_ROUTE
        {
            return Some(self.graph_visualization_effect(request, true).await);
        }
        None
    }
}

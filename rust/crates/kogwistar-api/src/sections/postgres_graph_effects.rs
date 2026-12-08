// Internal graph mutations, indexing, document projection, and effect dispatch.
// Python counterparts: engine_core.subsystems.write/embed and ChatRunService
// effect dispatch; public upsert operations live in the adjacent section.
impl PostgresRunApplicationService {
    async fn apply_internal_graph_mutations(
        &self,
        request: &ApiEffectRequest,
    ) -> ApiEffectResponse {
        let graph_store = self.graph_store_for_type(&self.graph_role);
        if !graph_store
            .graph_authority_capability()
            .supports_atomic_index_jobs()
        {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED",
                "This service does not provide atomic graph authority with index jobs",
            );
        }
        if !capability_allowed(request, &self.capabilities, "write_graph", &["write_graph"]) {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Graph mutation requires write_graph capability",
            );
        }
        let mut input: GraphMutationBatchInput = match serde_json::from_slice(&request.body) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error.to_string(),
                );
            }
        };
        if let Err(error) = input.validate() {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error.to_string(),
            );
        }
        let mutations = match graph_mutation_batch_value(input.clone()) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
        if let Err(error) = validate_graph_mutation_envelopes(&input, &mutations) {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error,
            );
        }
        let security_scope = security_scope_value(&request.principal);
        if mutations
            .iter()
            .any(|mutation| !graph_mutation_scope_allowed(&mutation.scope, &security_scope))
        {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_SCOPE_FORBIDDEN",
                "Graph mutation scope is outside the principal storage scope",
            );
        }
        if let Err(error) = self.embed_missing_graph_vectors(&mut input).await {
            return effect_error(StatusCode::BAD_GATEWAY, "KOGWISTAR_EMBEDDING_FAILED", error);
        }
        let mutations = match graph_mutation_batch_value(input.clone()) {
            Ok(value) => value,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
        if let Err(error) = validate_graph_mutation_envelopes(&input, &mutations) {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error,
            );
        }
        let applied = if input.index_jobs.is_empty() {
            graph_store.apply_graph_mutations_atomic(mutations).await
        } else {
            let index_jobs = match graph_index_jobs_value(&input, &mutations) {
                Ok(value) => value,
                Err(error) => {
                    return effect_error(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        "KOGWISTAR_INVALID_REQUEST",
                        error,
                    );
                }
            };
            graph_store
                .apply_graph_mutations_with_index_jobs_atomic(GraphMutationBatch {
                    mutations,
                    index_jobs,
                })
                .await
        };
        match applied {
            Ok(results) => json_effect(
                StatusCode::OK,
                rust_native_attested(json!({
                    "contract_version": 1,
                    "atomic": true,
                    "results": results.into_iter().map(|result| json!({
                        "event": {
                            "namespace": result.event.namespace,
                            "seq": result.event.seq,
                            "event_id": result.event.event_id,
                            "entity_kind": result.event.entity_kind,
                            "entity_id": result.event.entity_id,
                            "op": result.event.op,
                            "payload": result.event.payload,
                        },
                        "inserted": result.inserted,
                        "mutated": result.mutated,
                    })).collect::<Vec<_>>(),
                })),
            ),
            Err(error) => effect_error(
                StatusCode::CONFLICT,
                "KOGWISTAR_GRAPH_MUTATION_CONFLICT",
                error.to_string(),
            ),
        }
    }

    async fn embed_missing_graph_vectors(
        &self,
        input: &mut GraphMutationBatchInput,
    ) -> Result<(), String> {
        // A batch with index intents intentionally remains Stage 1 and is
        // embedded by the durable worker, never synchronously promoted here.
        if !input.index_jobs.is_empty() {
            return Ok(());
        }
        let Some(provider) = self.embedding_provider.as_ref() else {
            return Ok(());
        };
        let profile = provider.profile();
        profile.validate().map_err(|error| error.to_string())?;

        let mut positions = Vec::new();
        let mut texts = Vec::new();
        for (position, mutation) in input.mutations.iter_mut().enumerate() {
            if !matches!(mutation.op.as_str(), "ADD" | "REPLACE")
                || mutation.record.embedding.is_some()
                || mutation
                    .record
                    .metadata
                    .get("entity_type")
                    .and_then(Value::as_str)
                    == Some("acl_record")
            {
                continue;
            }
            if mutation.embedding_dim != 0 && mutation.embedding_dim != profile.dimension {
                return Err("embedding profile dimension conflicts with graph mutation".to_owned());
            }
            let text = mutation
                .record
                .document
                .as_ref()
                .ok_or_else(|| "missing graph document for embedding generation".to_owned())?;
            positions.push(position);
            texts.push(text.clone());
        }
        if texts.is_empty() {
            return Ok(());
        }

        let vectors = provider
            .embed(&texts)
            .await
            .map_err(|_| "embedding provider failed".to_owned())?;
        if vectors.len() != positions.len() {
            return Err("embedding provider returned an unexpected vector count".to_owned());
        }
        for (position, vector) in positions.into_iter().zip(vectors) {
            if vector.len() != profile.dimension || vector.iter().any(|value| !value.is_finite()) {
                return Err("embedding provider returned an invalid vector".to_owned());
            }
            let vector = vector
                .into_iter()
                .map(|value| value as f32)
                .collect::<Vec<_>>();
            if vector.iter().any(|value| !value.is_finite()) {
                return Err("embedding provider vector exceeds graph storage range".to_owned());
            }
            input.mutations[position].record.embedding = Some(vector);
            input.mutations[position].embedding_dim = profile.dimension;
        }
        input.validate().map_err(|error| error.to_string())
    }

    async fn document_projection_effect(&self, request: &ApiEffectRequest) -> ApiEffectResponse {
        let prepared = match document_projection_write(request, &self.capabilities) {
            Ok(write) => write,
            Err(response) => return response,
        };
        if !self
            .document_authority_capability()
            .supports_projection_upsert()
        {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_DOCUMENT_AUTHORITY_UNSUPPORTED",
                "The selected Rust store does not own document projections",
            );
        }
        let write =
            match embed_document_projection(prepared.write, self.embedding_provider.as_deref())
                .await
            {
                Ok(write) => write,
                Err(()) => {
                    return effect_error(
                        StatusCode::BAD_GATEWAY,
                        "KOGWISTAR_EMBEDDING_FAILED",
                        "An embedding provider is required and must return a valid result",
                    );
                }
            };
        match self.store.upsert_document_projection(write).await {
            Ok(()) => {
                self.change_events.publish(
                    "doc.upsert",
                    prepared.change_payload,
                    json!({
                        "kind": "doc_node",
                        "id": prepared.doc_id,
                        "kg_graph_type": self.graph_role,
                        "url": null
                    }),
                );
                json_effect(StatusCode::OK, json!({"ok": true}))
            }
            Err(error) => effect_error(
                StatusCode::CONFLICT,
                "KOGWISTAR_DOCUMENT_PROJECTION_FAILED",
                error.to_string(),
            ),
        }
    }

    async fn execute_async(&self, request: ApiEffectRequest) -> ApiEffectResponse {
        if let Some(response) = self.execute_conversation_effects(&request).await {
            return response;
        }
        if let Some(response) = self.execute_document_graph_effects(&request).await {
            return response;
        }
        if let Some(response) = self.execute_workflow_service_effects(&request).await {
            return response;
        }
        if let Some(response) = self.execute_runtime_route_effects(&request).await {
            return response;
        }
        if let Some(response) = self.execute_run_registry_effects(&request).await {
            return response;
        }
        unavailable_effect(request)
    }
}
include!("postgres_graph_effects/conversation.rs");
include!("postgres_graph_effects/document_graph.rs");
include!("postgres_graph_effects/workflow_services.rs");
include!("postgres_graph_effects/runtime_routes.rs");
include!("postgres_graph_effects/run_registry.rs");

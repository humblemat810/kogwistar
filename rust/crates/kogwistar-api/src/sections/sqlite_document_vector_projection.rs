// SQLite document embeddings and Chroma eventual projection.
// Python counterpart: kogwistar/engine_core/subsystems/write.py::WriteSubsystem.add_document.

use kogwistar_store::IndexJob;

fn scoped_document_vector_id(scope: &GraphScope, document_id: &str) -> String {
    let identity = json!([
        scope.namespace,
        scope.workspace_id,
        scope.graph_space,
        document_id
    ])
    .to_string();
    let digest = Sha256::digest(identity.as_bytes());
    format!(
        "document-vector-v1:{}",
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(digest)
    )
}

async fn sqlite_document_delete_with_vector_job(
    request: &ApiEffectRequest,
    store: &SqliteStore,
    document_id: &str,
) -> ApiEffectResponse {
    if principal_role(&request.principal) != "rw" {
        return effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_ROLE_FORBIDDEN",
            "Document deletion requires rw role",
        );
    }
    if document_id.trim().is_empty() {
        return effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            "doc_id must be a non-empty string",
        );
    }
    let security_scope = security_scope_value(&request.principal);
    let namespace = security_scope["storage_namespace"]
        .as_str()
        .unwrap_or("default")
        .to_owned();
    if !principal_strings(&request.principal, "ns")
        .iter()
        .any(|allowed| allowed == "*" || allowed == &namespace)
    {
        return effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_NAMESPACE_FORBIDDEN",
            "Document deletion is outside the principal namespace",
        );
    }
    let scope = GraphScope {
        namespace,
        workspace_id: request
            .principal
            .get("workspace_id")
            .or_else(|| request.principal.get("workspace"))
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned),
        graph_space: request
            .principal
            .get("graph_space")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned),
    };
    let deleted_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .to_string();
    let operation_id = format!("admin-document-delete:{}", uuid::Uuid::new_v4());
    let rollback = match store.rollback_document_with_vector_delete_job(
        scope,
        document_id.to_owned(),
        operation_id,
        deleted_at,
        500,
    ) {
        Ok(rollback) => rollback,
        Err(error) => {
            return effect_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "KOGWISTAR_DOCUMENT_ROLLBACK_FAILED",
                error.to_string(),
            );
        }
    };
    json_effect(
        StatusCode::OK,
        json!({
            "ok": true,
            "doc_id": document_id,
            "deleted": {
                "nodes": rollback.removed_node_ids.len(),
                "edges": rollback.removed_edge_ids.len(),
            }
        }),
    )
}

fn document_vector_job_scope(job: &IndexJob) -> Result<GraphScope, String> {
    let raw = job
        .payload_json
        .as_deref()
        .ok_or_else(|| "document-vector job scope is missing".to_owned())?;
    let value: Value = serde_json::from_str(raw)
        .map_err(|_| "document-vector job scope is invalid".to_owned())?;
    let object = value
        .as_object()
        .filter(|object| {
            object.len() == 2
                && object.contains_key("workspace_id")
                && object.contains_key("graph_space")
        })
        .ok_or_else(|| "document-vector job scope has missing or unknown fields".to_owned())?;
    let optional_scope = |field: &str| -> Result<Option<String>, String> {
        match object.get(field) {
            Some(Value::Null) => Ok(None),
            Some(Value::String(value)) => Ok(Some(value.clone())),
            _ => Err(format!("document-vector job scope field {field} is invalid")),
        }
    };
    Ok(GraphScope {
        namespace: job.namespace.clone(),
        workspace_id: optional_scope("workspace_id")?,
        graph_space: optional_scope("graph_space")?,
    })
}

async fn retry_document_vector_job(
    store: &SqliteStore,
    job: &IndexJob,
    message: &str,
) -> Result<bool, String> {
    IndexJobWriteStore::bump_retry_and_requeue(
        store,
        &job.job_id,
        message,
        0,
        job.claim_token.as_deref(),
    )
    .await
    .map_err(|error| error.to_string())?;
    Ok(job.retry_count + 1 >= job.max_retries)
}

impl SqliteRunApplicationService {
    // Python reference: WriteSubsystem.add_document embeds and calls backend.document_add.
    // Rust durably queues this derived write after committing its canonical source row.
    // Test references: tests::sqlite_document_vector_worker_* and the HTTP test below.
    /// Promote durable SQLite document-vector jobs to the configured Chroma collection.
    /// SQLite remains canonical; Chroma is an eventual, idempotent projection.
    pub async fn run_document_embedding_projection_jobs_once(
        &self,
        limit: usize,
        lease_seconds: i64,
        namespace: Option<&str>,
    ) -> Result<kogwistar_engine::projection_worker::ProjectionWorkerSummary, String> {
        let index = self
            .chroma_document_index
            .as_ref()
            .ok_or_else(|| "Rust Chroma document-vector projection is not configured".to_owned())?;
        Self::run_sqlite_document_vector_projection_jobs_once(
            &self.store,
            index,
            &self.chroma_document_collection,
            limit,
            lease_seconds,
            namespace,
        )
        .await
    }

    async fn run_sqlite_document_vector_projection_jobs_once<V: VectorCollectionStore>(
        store: &SqliteStore,
        vectors: &V,
        collection: &str,
        limit: usize,
        lease_seconds: i64,
        namespace: Option<&str>,
    ) -> Result<kogwistar_engine::projection_worker::ProjectionWorkerSummary, String> {
        if limit == 0 || limit > 1000 || lease_seconds <= 0 {
            return Err("limit must be 1..=1000 and lease_seconds must be positive".to_owned());
        }
        if namespace.is_some_and(|value| value.trim().is_empty()) || collection.trim().is_empty() {
            return Err("namespace and collection must not be empty".to_owned());
        }
        let jobs = IndexJobWriteStore::claim_index_jobs_filtered(
            store,
            limit,
            lease_seconds,
            IndexJobClaimFilter {
                namespace: namespace.map(str::to_owned),
                index_kinds: vec!["document_embedding".to_owned()],
            },
        )
        .await
        .map_err(|error| error.to_string())?;
        let mut summary = kogwistar_engine::projection_worker::ProjectionWorkerSummary {
            claimed: jobs.len(),
            ..Default::default()
        };
        for job in jobs {
            let operation = job.op.to_ascii_uppercase();
            if job.entity_kind != "document"
                || job.index_kind != "document_embedding"
                || !matches!(operation.as_str(), "UPSERT" | "ADD" | "REPLACE" | "DELETE")
            {
                if retry_document_vector_job(store, &job, "unsupported document-vector job contract")
                    .await?
                {
                    summary.failed += 1;
                } else {
                    summary.retried += 1;
                }
                continue;
            }
            let scope = match document_vector_job_scope(&job) {
                Ok(scope) => scope,
                Err(message) => {
                    if retry_document_vector_job(store, &job, &message).await? {
                        summary.failed += 1;
                    } else {
                        summary.retried += 1;
                    }
                    continue;
                }
            };
            if operation == "DELETE" {
                match vectors
                    .delete_vector_collection_records(
                        &job.namespace,
                        collection,
                        vec![scoped_document_vector_id(&scope, &job.entity_id)],
                    )
                    .await
                {
                    Ok(()) => {
                        if IndexJobWriteStore::mark_index_job_done(
                            store,
                            &job.job_id,
                            job.claim_token.as_deref(),
                        )
                        .await
                        .map_err(|error| error.to_string())?
                        {
                            summary.projected += 1;
                        } else {
                            summary.claim_lost += 1;
                        }
                    }
                    Err(error) => {
                        if retry_document_vector_job(store, &job, &error.to_string()).await? {
                            summary.failed += 1;
                        } else {
                            summary.retried += 1;
                        }
                    }
                }
                continue;
            }
            let record = match store.source_document_projection(&scope, &job.entity_id) {
                Ok(Some(record)) if record.embedding.is_some() => record,
                Ok(_) => {
                    if retry_document_vector_job(
                        store,
                        &job,
                        "scoped canonical source document or embedding is missing",
                    )
                    .await?
                    {
                        summary.failed += 1;
                    } else {
                        summary.retried += 1;
                    }
                    continue;
                }
                Err(error) => {
                    if retry_document_vector_job(store, &job, &error.to_string()).await? {
                        summary.failed += 1;
                    } else {
                        summary.retried += 1;
                    }
                    continue;
                }
            };
            let mut record = record;
            record.metadata.insert(
                "source_document_id".to_owned(),
                Value::String(job.entity_id.clone()),
            );
            record.id = scoped_document_vector_id(&scope, &job.entity_id);
            if let Some(workspace) = &scope.workspace_id {
                record.metadata.insert(
                    "workspace_id".to_owned(),
                    Value::String(workspace.clone()),
                );
            } else {
                record.metadata.remove("workspace_id");
            }
            if let Some(graph_space) = &scope.graph_space {
                record.metadata.insert(
                    "graph_space".to_owned(),
                    Value::String(graph_space.clone()),
                );
            } else {
                record.metadata.remove("graph_space");
            }
            match vectors
                .upsert_vector_collection(&job.namespace, collection, vec![record])
                .await
            {
                Ok(()) => {
                    if IndexJobWriteStore::mark_index_job_done(
                        store,
                        &job.job_id,
                        job.claim_token.as_deref(),
                    )
                    .await
                    .map_err(|error| error.to_string())?
                    {
                        summary.projected += 1;
                    } else {
                        summary.claim_lost += 1;
                    }
                }
                Err(error) => {
                    if retry_document_vector_job(store, &job, &error.to_string()).await? {
                        summary.failed += 1;
                    } else {
                        summary.retried += 1;
                    }
                }
            }
        }
        Ok(summary)
    }
}

// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-pglite/src/graph_mutation.rs; python=kogwistar/engine_core/rust_postgres_session.py
//! Authoritative graph mutations over PGlite.

use kogwistar_store::EventWriteStore;
use kogwistar_store::{
    AppliedGraphMutation, GraphAuthorityCapability, GraphMutation, GraphMutationBatch,
    GraphMutationStore, GraphProjectionRead, GraphProjectionVectorQuery, GraphReadStore,
    NewEntityEvent, NewIndexJob, StoreError, StoreResult, VectorMatch, validate_graph_mutation,
    validate_graph_mutation_batch, validate_graph_mutation_replay,
};
use serde_json::Value;

use crate::store::PgliteStore;
use crate::transport::PgliteTransport;

impl<T: PgliteTransport> PgliteStore<T> {
    async fn apply_validated_graph_mutation(
        &self,
        mutation: GraphMutation,
    ) -> StoreResult<AppliedGraphMutation> {
        let namespace = mutation.scope.namespace.clone();
        let event = NewEntityEvent {
            event_id: mutation.event_id.clone(),
            entity_kind: mutation.entity_kind.clone(),
            entity_id: mutation.record.id.clone(),
            op: mutation.op.clone(),
            payload: mutation.payload.clone(),
        };
        let appended = self.append_entity_event(&namespace, event).await?;
        if !appended.inserted {
            validate_graph_mutation_replay(&mutation, &appended.event)?;
            return Ok(AppliedGraphMutation {
                event: appended.event,
                inserted: false,
                mutated: false,
            });
        }

        let mut metadata = mutation.record.metadata.clone();
        metadata.insert("namespace".to_owned(), Value::String(namespace.clone()));
        if let Some(workspace_id) = &mutation.scope.workspace_id {
            metadata.insert(
                "workspace_id".to_owned(),
                Value::String(workspace_id.clone()),
            );
        }
        if let Some(graph_space) = &mutation.scope.graph_space {
            metadata.insert("graph_space".to_owned(), Value::String(graph_space.clone()));
        }
        let embedding_dim = mutation.record.embedding.as_ref().map_or(0, Vec::len);
        let statement = crate::upsert_graph_projection_statement(
            &self.tables().schema,
            &mutation.table,
            &kogwistar_store::GraphRecord {
                id: mutation.record.id.clone(),
                document: mutation.record.document.clone(),
                metadata,
                embedding: mutation.record.embedding.clone(),
            },
            embedding_dim,
            false,
        )
        .map_err(|error| StoreError::Backend {
            backend: "pglite-graph-mutation".to_owned(),
            message: error.to_string(),
        })?;
        self.transport()
            .query(&statement)
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite-graph-mutation".to_owned(),
                message: error.to_string(),
            })?;
        Ok(AppliedGraphMutation {
            event: appended.event,
            inserted: true,
            mutated: true,
        })
    }

    async fn enqueue_index_job_in_transaction(&self, job: NewIndexJob) -> StoreResult<()> {
        let coalesce_key = job.coalesce_key();
        self.transport()
            .query(&crate::Statement {
                sql: "SELECT pg_advisory_xact_lock(hashtextextended($1::TEXT, $2::TEXT::BIGINT))::TEXT AS locked"
                    .to_owned(),
                params: vec![
                    Value::String(format!(
                        "index-job\u{1f}{}\u{1f}{}",
                        job.namespace, coalesce_key
                    )),
                    Value::Number(serde_json::Number::from(2)),
                ],
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite-index-jobs".to_owned(),
                message: error.to_string(),
            })?;
        let existing = self
            .transport()
            .query(&crate::Statement {
                sql: format!(
                    "SELECT job_id FROM {} WHERE namespace=$1 AND coalesce_key=$2 AND status='PENDING' FOR UPDATE",
                    self.tables().index_jobs
                ),
                params: vec![
                    Value::String(job.namespace.clone()),
                    Value::String(coalesce_key.clone()),
                ],
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite-index-jobs".to_owned(),
                message: error.to_string(),
            })?;
        if let Some(existing) = existing
            .first()
            .and_then(|row| row.get("job_id"))
            .and_then(Value::as_str)
            .map(str::to_owned)
        {
            self.transport()
                .query(&crate::Statement {
                    sql: format!(
                        "UPDATE {} SET op=CASE WHEN $1='DELETE' OR op='DELETE' THEN 'DELETE' ELSE $1 END, \
                         payload_json=$2,updated_at=NOW() WHERE job_id=$3 RETURNING job_id",
                        self.tables().index_jobs
                    ),
                    params: vec![
                        Value::String(job.op.clone()),
                        job.payload_json.clone().map_or(Value::Null, Value::String),
                        Value::String(existing),
                    ],
                })
                .await
                .map_err(|error| StoreError::Backend {
                    backend: "pglite-index-jobs".to_owned(),
                    message: error.to_string(),
                })?;
            return Ok(());
        }
        self.transport()
            .query(&crate::Statement {
                sql: format!(
                    "INSERT INTO {}(job_id,namespace,entity_kind,entity_id,index_kind,\
                     coalesce_key,op,status,lease_until,next_run_at,max_retries,retry_count,\
                     last_error,payload_json,created_at,updated_at,claim_token,claim_attempts) \
                     VALUES ($1,$2,$3,$4,$5,$6,$7,'PENDING',NULL,NULL,$8::TEXT::INTEGER,0,NULL,$9,NOW(),NOW(),NULL,0) \
                     RETURNING job_id",
                    self.tables().index_jobs
                ),
                params: vec![
                    Value::String(job.job_id.clone()),
                    Value::String(job.namespace.clone()),
                    Value::String(job.entity_kind.clone()),
                    Value::String(job.entity_id.clone()),
                    Value::String(job.index_kind.clone()),
                    Value::String(coalesce_key),
                    Value::String(job.op.clone()),
                    Value::Number(serde_json::Number::from(job.max_retries)),
                    job.payload_json.map_or(Value::Null, Value::String),
                ],
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite-index-jobs".to_owned(),
                message: error.to_string(),
            })?;
        Ok(())
    }
}

impl<T: PgliteTransport> GraphMutationStore for PgliteStore<T> {
    fn graph_authority_capability(&self) -> GraphAuthorityCapability {
        GraphAuthorityCapability::AtomicBatchWithIndexJobs
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-pglite/src/graph_mutation.rs#apply_graph_mutation; python=kogwistar/engine_core/rust_postgres_session.py#RustEnginePostgresMetaStore.apply_graph_mutation
    async fn apply_graph_mutation(
        &self,
        mutation: GraphMutation,
    ) -> StoreResult<AppliedGraphMutation> {
        validate_graph_mutation(&mutation)?;
        self.in_transaction(|store| {
            Box::pin(async move { store.apply_validated_graph_mutation(mutation).await })
        })
        .await
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-pglite/src/graph_mutation.rs#apply_graph_mutations_atomic; python=kogwistar/engine_core/rust_postgres_session.py#RustEnginePostgresMetaStore.apply_graph_mutations_atomic
    async fn apply_graph_mutations_atomic(
        &self,
        mutations: Vec<GraphMutation>,
    ) -> StoreResult<Vec<AppliedGraphMutation>> {
        let batch = GraphMutationBatch {
            mutations,
            index_jobs: Vec::new(),
        };
        self.apply_graph_mutations_with_index_jobs_atomic(batch)
            .await
    }

    async fn apply_graph_mutations_with_index_jobs_atomic(
        &self,
        batch: GraphMutationBatch,
    ) -> StoreResult<Vec<AppliedGraphMutation>> {
        validate_graph_mutation_batch(&batch)?;
        self.in_transaction(|store| {
            Box::pin(async move {
                let mut applied = Vec::with_capacity(batch.mutations.len());
                for mutation in batch.mutations {
                    applied.push(store.apply_validated_graph_mutation(mutation).await?);
                }
                for job in batch.index_jobs {
                    store.enqueue_index_job_in_transaction(job).await?;
                }
                Ok(applied)
            })
        })
        .await
    }

    async fn graph_projection_records(
        &self,
        read: GraphProjectionRead,
    ) -> StoreResult<Vec<kogwistar_store::GraphRecord>> {
        self.graph_records_of_kind(
            &read.scope.namespace,
            if read.table == "gke_edges" {
                kogwistar_store::GraphEntityKind::Edge
            } else {
                kogwistar_store::GraphEntityKind::Node
            },
            &read.metadata,
        )
        .await
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-pglite/src/graph_mutation.rs#graph_projection_vector_query; python=kogwistar/engine_core/rust_postgres_session.py#RustEnginePostgresMetaStore.graph_projection_vector_query
    async fn graph_projection_vector_query(
        &self,
        query: GraphProjectionVectorQuery,
    ) -> StoreResult<Vec<VectorMatch>> {
        self.vector_query_of_kind(
            &query.scope.namespace,
            if query.table == "gke_edges" {
                kogwistar_store::GraphEntityKind::Edge
            } else {
                kogwistar_store::GraphEntityKind::Node
            },
            &kogwistar_store::VectorQuery {
                embedding: query.query.embedding,
                limit: query.query.limit,
                metadata: query.query.metadata,
                metric: query.query.metric,
            },
        )
        .await
    }
}

use super::super::*;

impl SqliteStore {
    /// Roll back a source document and its graph contributions in one SQLite
    /// transaction. Python parity: `RollbackSubsystem.rollback_document`.
    pub fn rollback_document(
        &self,
        scope: GraphScope,
        document_id: String,
        operation_id: String,
        deleted_at: String,
        page_size: usize,
    ) -> SqliteStoreResult<AppliedDocumentRollback> {
        self.immediate_transaction(|uow| {
            uow.apply_document_rollback(&scope, &document_id, &operation_id, &deleted_at, page_size)
        })
    }

    /// Roll back canonical document state and durably enqueue its eventual
    /// vector deletion in the same SQLite transaction.
    pub fn rollback_document_with_vector_delete_job(
        &self,
        scope: GraphScope,
        document_id: String,
        operation_id: String,
        deleted_at: String,
        page_size: usize,
    ) -> SqliteStoreResult<AppliedDocumentRollback> {
        self.immediate_transaction(|uow| {
            let rollback = uow.apply_document_rollback(
                &scope,
                &document_id,
                &operation_id,
                &deleted_at,
                page_size,
            )?;
            uow.enqueue_index_job(NewIndexJob {
                job_id: format!("document-vector-delete:{operation_id}"),
                namespace: scope.namespace.clone(),
                entity_kind: "document".to_owned(),
                entity_id: document_id,
                index_kind: "document_embedding".to_owned(),
                op: "DELETE".to_owned(),
                payload_json: Some(
                    serde_json::json!({
                        "workspace_id": scope.workspace_id,
                        "graph_space": scope.graph_space,
                    })
                    .to_string(),
                ),
                max_retries: 5,
            })?;
            Ok(rollback)
        })
    }

    pub fn apply_canonical_graph_mutation_batch(
        &self,
        batch: GraphMutationBatch,
    ) -> SqliteStoreResult<Vec<AppliedGraphMutation>> {
        self.immediate_transaction(|uow| uow.apply_canonical_graph_mutation_batch(batch))
    }
}

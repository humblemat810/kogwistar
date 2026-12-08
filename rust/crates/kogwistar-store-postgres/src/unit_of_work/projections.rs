use super::*;

/// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-postgres/src/unit_of_work/projections.rs#PostgresUnitOfWork; python=kogwistar/engine_core/postgres_backend.py#PostgresUnitOfWork
impl PostgresUnitOfWork<'_> {
    pub async fn replace_named_projection(
        &mut self,
        namespace: &str,
        key: &str,
        projection: NamedProjectionWrite,
    ) -> PostgresStoreResult<()> {
        replace_named_projection(&self.transaction, &self.tables, namespace, key, projection).await
    }

    pub async fn get_named_projection(
        &mut self,
        namespace: &str,
        key: &str,
    ) -> PostgresStoreResult<Option<NamedProjection>> {
        named_projection(&self.transaction, &self.tables, namespace, key).await
    }

    pub async fn lock_named_projection(
        &mut self,
        namespace: &str,
        key: &str,
    ) -> PostgresStoreResult<Option<NamedProjection>> {
        named_projection_for_update(&self.transaction, &self.tables, namespace, key).await
    }

    pub async fn compare_and_swap_named_projection(
        &mut self,
        namespace: &str,
        key: &str,
        expected_last_authoritative_seq: Option<i64>,
        expected_last_materialized_seq: Option<i64>,
        projection: NamedProjectionWrite,
    ) -> PostgresStoreResult<bool> {
        compare_and_swap_named_projection(
            &self.transaction,
            &self.tables,
            namespace,
            key,
            expected_last_authoritative_seq,
            expected_last_materialized_seq,
            projection,
        )
        .await
    }

    /// Atomically compare-and-swaps a set of named projections.
    pub async fn compare_and_swap_named_projections(
        &mut self,
        updates: Vec<NamedProjectionCas>,
    ) -> PostgresStoreResult<bool> {
        compare_and_swap_named_projections(&self.transaction, &self.tables, updates).await
    }

    pub async fn clear_named_projection(
        &mut self,
        namespace: &str,
        key: &str,
    ) -> PostgresStoreResult<()> {
        clear_named_projection(&self.transaction, &self.tables, namespace, key).await
    }

    pub async fn clear_projection_namespace(&mut self, namespace: &str) -> PostgresStoreResult<()> {
        clear_projection_namespace(&self.transaction, &self.tables, namespace).await
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-postgres/src/unit_of_work/projections.rs#delete_document_projections_by_source_id; python=kogwistar/engine_core/rust_postgres_session.py#RustEnginePostgresMetaStore.delete_document_projections_by_source_id
    /// Delete source-document rows within this unit of work.
    /// Python parity: `PgVectorBackend.document_delete(where={"doc_id": ...})`.
    pub async fn delete_document_projections_by_source_id(
        &mut self,
        scope: GraphScope,
        source_document_id: String,
    ) -> PostgresStoreResult<Vec<String>> {
        crate::graph::delete_source_document_projections_by_source_id(
            &self.transaction,
            &self.tables,
            &scope,
            &source_document_id,
        )
        .await
    }
}

use super::*;

/// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-postgres/src/unit_of_work/recorded_runtime.rs#PostgresUnitOfWork; python=kogwistar/engine_core/postgres_backend.py#PostgresUnitOfWork
impl PostgresUnitOfWork<'_> {
    pub async fn apply_recorded_runtime_transition(
        &mut self,
        transition: RecordedRuntimeTransition,
        abort_after_writes: bool,
    ) -> PostgresStoreResult<RecordedTransitionResult> {
        apply_recorded_runtime_transition(
            &self.transaction,
            &self.tables,
            transition,
            abort_after_writes,
        )
        .await
    }

    pub async fn apply_claimed_recorded_runtime_transition(
        &mut self,
        handoff: RecordedWorkerHandoff,
        transition: RecordedRuntimeTransition,
        abort_after_writes: bool,
    ) -> PostgresStoreResult<RecordedTransitionResult> {
        apply_claimed_recorded_runtime_transition(
            &self.transaction,
            &self.tables,
            handoff,
            transition,
            abort_after_writes,
        )
        .await
    }

    pub async fn apply_claimed_recorded_worker_effect(
        &mut self,
        handoff: RecordedWorkerHandoff,
        effect: RecordedWorkerSuccessEffect,
    ) -> PostgresStoreResult<RecordedTransitionResult> {
        apply_claimed_recorded_worker_effect(&self.transaction, &self.tables, handoff, effect).await
    }
}

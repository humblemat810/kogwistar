use super::*;

impl ServerRunReadStore for InMemoryStore {
    async fn server_run(&self, run_id: &str) -> StoreResult<Option<ServerRun>> {
        Ok(self
            .state
            .read()
            .expect("in-memory store lock poisoned")
            .server_runs
            .get(run_id)
            .cloned())
    }

    async fn server_runs(
        &self,
        status: Option<&str>,
        workflow_id: Option<&str>,
        conversation_id: Option<&str>,
        limit: usize,
    ) -> StoreResult<Vec<ServerRun>> {
        let mut rows = self
            .state
            .read()
            .expect("in-memory store lock poisoned")
            .server_runs
            .values()
            .filter(|row| status.is_none_or(|value| row.status == value))
            .filter(|row| workflow_id.is_none_or(|value| row.workflow_id == value))
            .filter(|row| conversation_id.is_none_or(|value| row.conversation_id == value))
            .cloned()
            .collect::<Vec<_>>();
        // Python in-memory meta store is ascending, unlike SQL backends.
        rows.sort_by(|a, b| (a.created_at_ms, &a.run_id).cmp(&(b.created_at_ms, &b.run_id)));
        rows.truncate(limit);
        Ok(rows)
    }

    async fn server_run_events(
        &self,
        run_id: &str,
        after_seq: i64,
        limit: usize,
    ) -> StoreResult<Vec<ServerRunEvent>> {
        let mut rows = self
            .state
            .read()
            .expect("in-memory store lock poisoned")
            .server_run_events
            .get(run_id)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .filter(|row| row.seq > after_seq)
            .collect::<Vec<_>>();
        rows.sort_by_key(|row| row.seq);
        rows.truncate(limit);
        Ok(rows)
    }
}

impl ServerRunWriteStore for InMemoryStore {
    async fn create_server_run(&self, run: ServerRunCreate) -> StoreResult<()> {
        let now = now_ms();
        // Python memory behavior: duplicate id replaces prior row.
        self.state
            .write()
            .expect("in-memory store lock poisoned")
            .server_runs
            .insert(
                run.run_id.clone(),
                ServerRun {
                    run_id: run.run_id,
                    conversation_id: run.conversation_id,
                    workflow_id: run.workflow_id,
                    user_id: run.user_id,
                    user_turn_node_id: Some(run.user_turn_node_id),
                    assistant_turn_node_id: None,
                    status: run.status,
                    cancel_requested: false,
                    result_json: None,
                    error_json: None,
                    created_at_ms: now,
                    updated_at_ms: now,
                    started_at_ms: None,
                    finished_at_ms: None,
                },
            );
        Ok(())
    }

    async fn append_server_run_event(
        &self,
        run_id: &str,
        event_type: &str,
        payload_json: String,
    ) -> StoreResult<ServerRunEvent> {
        let now = now_ms();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let events = state
            .server_run_events
            .entry(run_id.to_owned())
            .or_default();
        let event = ServerRunEvent {
            seq: events.last().map_or(1, |row| row.seq + 1),
            run_id: run_id.to_owned(),
            event_type: event_type.to_owned(),
            payload_json,
            created_at_ms: now,
        };
        events.push(event.clone());
        Ok(event)
    }

    async fn update_server_run(&self, run_id: &str, update: ServerRunUpdate) -> StoreResult<()> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        if let Some(row) = state.server_runs.get_mut(run_id) {
            row.status = update.status;
            row.assistant_turn_node_id = update.assistant_turn_node_id;
            row.result_json = update.result_json;
            row.error_json = update.error_json;
            row.started_at_ms = update.started_at_ms;
            row.finished_at_ms = update.finished_at_ms;
            if let Some(value) = update.cancel_requested {
                row.cancel_requested = value;
            }
            row.updated_at_ms = now_ms();
        }
        Ok(())
    }

    async fn request_server_run_cancel(&self, run_id: &str) -> StoreResult<()> {
        self.cancel_recorded_runtime_run(run_id)
    }
}

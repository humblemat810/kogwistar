use super::*;

impl EventReadStore for InMemoryStore {
    async fn replay_events(
        &self,
        ns: &str,
        after: i64,
        limit: usize,
    ) -> StoreResult<Vec<EntityEvent>> {
        namespace(ns)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        Ok(Self::scope(&state, ns)
            .map(|scope| {
                scope
                    .events
                    .iter()
                    .filter(|event| event.seq > after)
                    .take(limit)
                    .cloned()
                    .collect()
            })
            .unwrap_or_default())
    }
    async fn replay_cursor(&self, ns: &str, consumer: &str) -> StoreResult<ReplayCursor> {
        namespace(ns)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        let last_seq = Self::scope(&state, ns)
            .and_then(|scope| scope.cursors.get(consumer))
            .copied()
            .unwrap_or(0);
        Ok(ReplayCursor {
            namespace: ns.to_owned(),
            consumer: consumer.to_owned(),
            last_seq,
        })
    }
    async fn latest_event_seq(&self, ns: &str) -> StoreResult<i64> {
        namespace(ns)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        Ok(Self::scope(&state, ns)
            .and_then(|scope| scope.events.last().map(|event| event.seq))
            .unwrap_or(0))
    }
}

impl EventPruneStore for InMemoryStore {
    async fn prune_entity_events_after(&self, ns: &str, to_seq: i64) -> StoreResult<u64> {
        namespace(ns)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let Some(scope) = state.namespaces.get_mut(ns) else {
            return Ok(0);
        };
        let first_removed = scope.events.partition_point(|event| event.seq <= to_seq);
        let deleted = scope.events.len() - first_removed;
        if deleted == 0 {
            return Ok(0);
        }
        for event in scope.events.drain(first_removed..) {
            scope.event_seq_by_id.remove(&event.event_id);
        }
        Ok(u64::try_from(deleted).expect("collection length exceeds u64"))
    }
}

impl WorkflowDesignHistoryReadStore for InMemoryStore {
    async fn workflow_design_snapshot(
        &self,
        workflow_id: &str,
        max_version: i64,
        schema_version: i64,
    ) -> StoreResult<Option<WorkflowDesignSnapshot>> {
        let state = self.state.read().expect("in-memory store lock poisoned");
        Ok(state
            .workflow_design_snapshots
            .range((workflow_id.to_owned(), i64::MIN)..=(workflow_id.to_owned(), max_version))
            .rev()
            .find(|(_, snapshot)| snapshot.schema_version == schema_version)
            .map(|(_, snapshot)| snapshot.clone()))
    }

    async fn workflow_design_delta(
        &self,
        workflow_id: &str,
        version: i64,
        schema_version: i64,
    ) -> StoreResult<Option<WorkflowDesignDelta>> {
        let state = self.state.read().expect("in-memory store lock poisoned");
        Ok(state
            .workflow_design_deltas
            .get(&(workflow_id.to_owned(), version))
            .filter(|delta| delta.schema_version == schema_version)
            .cloned())
    }
}

impl WorkflowDesignHistoryWriteStore for InMemoryStore {
    async fn put_workflow_design_snapshot(
        &self,
        workflow_id: &str,
        snapshot: WorkflowDesignSnapshotWrite,
    ) -> StoreResult<()> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        state.workflow_design_snapshots.insert(
            (workflow_id.to_owned(), snapshot.version),
            WorkflowDesignSnapshot {
                workflow_id: workflow_id.to_owned(),
                version: snapshot.version,
                seq: snapshot.seq,
                payload_json: snapshot.payload_json,
                schema_version: snapshot.schema_version,
                created_at_ms: now_ms(),
            },
        );
        Ok(())
    }

    async fn clear_workflow_design_snapshots(&self, workflow_id: &str) -> StoreResult<()> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        state
            .workflow_design_snapshots
            .retain(|(stored_workflow_id, _), _| stored_workflow_id != workflow_id);
        Ok(())
    }

    async fn put_workflow_design_delta(
        &self,
        workflow_id: &str,
        delta: WorkflowDesignDeltaWrite,
    ) -> StoreResult<()> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        state.workflow_design_deltas.insert(
            (workflow_id.to_owned(), delta.version),
            WorkflowDesignDelta {
                workflow_id: workflow_id.to_owned(),
                version: delta.version,
                prev_version: delta.prev_version,
                target_seq: delta.target_seq,
                forward_json: delta.forward_json,
                inverse_json: delta.inverse_json,
                schema_version: delta.schema_version,
                created_at_ms: now_ms(),
            },
        );
        Ok(())
    }

    async fn clear_workflow_design_deltas(&self, workflow_id: &str) -> StoreResult<()> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        state
            .workflow_design_deltas
            .retain(|(stored_workflow_id, _), _| stored_workflow_id != workflow_id);
        Ok(())
    }
}

impl EventWriteStore for InMemoryStore {
    async fn append_entity_event(
        &self,
        ns: &str,
        event: NewEntityEvent,
    ) -> StoreResult<AppendedEvent> {
        namespace(ns)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let scope = Self::scope_mut(&mut state, ns);
        if let Some(seq) = scope.event_seq_by_id.get(&event.event_id) {
            let existing = scope
                .events
                .iter()
                .find(|current| current.seq == *seq)
                .expect("event identity index must reference an event")
                .clone();
            return Ok(AppendedEvent {
                event: existing,
                inserted: false,
            });
        }
        let seq = scope.next_event_seq + 1;
        scope.next_event_seq = seq;
        let envelope = EntityEventEnvelope {
            namespace: ns.to_owned(),
            seq,
            event_id: event.event_id.clone(),
            entity_kind: event.entity_kind,
            entity_id: event.entity_id,
            op: event.op,
            payload: event.payload,
        };
        scope.event_seq_by_id.insert(event.event_id, seq);
        scope.events.push(envelope.clone());
        Ok(AppendedEvent {
            event: envelope,
            inserted: true,
        })
    }
    async fn advance_replay_cursor(
        &self,
        ns: &str,
        consumer: &str,
        last_seq: i64,
    ) -> StoreResult<ReplayCursor> {
        namespace(ns)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let scope = Self::scope_mut(&mut state, ns);
        if last_seq > scope.next_event_seq {
            return Err(StoreError::CursorOutOfRange {
                cursor: last_seq,
                latest: scope.next_event_seq,
            });
        }
        let current = scope.cursors.get(consumer).copied().unwrap_or(0);
        if last_seq < current {
            return Err(StoreError::CursorRegresses {
                current,
                requested: last_seq,
            });
        }
        scope.cursors.insert(consumer.to_owned(), last_seq);
        Ok(ReplayCursor {
            namespace: ns.to_owned(),
            consumer: consumer.to_owned(),
            last_seq,
        })
    }
}

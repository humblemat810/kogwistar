use super::*;

impl InMemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-memory/src/graph_projection.rs#apply_graph_mutation; python=kogwistar/engine_core/rust_postgres_session.py#RustEnginePostgresMetaStore.apply_graph_mutation
    /// Atomic in-memory analogue of the Phase-3 graph mutation UoW.  It is
    /// intentionally a capability method rather than a new general backend:
    /// SQLite remains event/meta only until its own projection slice lands.
    pub async fn apply_graph_mutation(
        &self,
        mutation: GraphMutation,
    ) -> StoreResult<AppliedGraphMutation> {
        validate_graph_mutation(&mutation)?;
        namespace(&mutation.scope.namespace)?;
        let record = mutation.record;
        if record.id.is_empty() {
            return Err(StoreError::EmptyRecordId);
        }
        if mutation.event_id.is_empty() {
            return Err(StoreError::Backend {
                backend: "memory".to_owned(),
                message: "graph mutation event id must not be empty".to_owned(),
            });
        }
        if mutation.op != "ADD" && mutation.op != "REPLACE" && mutation.op != "TOMBSTONE" {
            return Err(StoreError::Backend {
                backend: "memory".to_owned(),
                message: "graph mutation op must be ADD, REPLACE, or TOMBSTONE".to_owned(),
            });
        }
        if let Some(embedding) = &record.embedding {
            finite(embedding)?;
            if embedding.len() != mutation.embedding_dim {
                return Err(StoreError::VectorDimensionMismatch {
                    expected: mutation.embedding_dim,
                    actual: embedding.len(),
                });
            }
        }
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let existing_event = state
            .namespaces
            .get(&mutation.scope.namespace)
            .and_then(|scope| {
                scope
                    .event_seq_by_id
                    .get(&mutation.event_id)
                    .and_then(|seq| scope.events.iter().find(|event| event.seq == *seq).cloned())
            });
        if let Some(event) = existing_event {
            return Ok(AppliedGraphMutation {
                event,
                inserted: false,
                mutated: false,
            });
        }
        let namespace_state = Self::scope_mut(&mut state, &mutation.scope.namespace);
        let seq = namespace_state.next_event_seq + 1;
        let event = EntityEvent {
            namespace: mutation.scope.namespace.clone(),
            seq,
            event_id: mutation.event_id,
            entity_kind: mutation.entity_kind,
            entity_id: record.id.clone(),
            op: mutation.op,
            payload: mutation.payload,
        };
        namespace_state.next_event_seq = seq;
        namespace_state
            .event_seq_by_id
            .insert(event.event_id.clone(), seq);
        namespace_state.events.push(event.clone());
        let projection = state.graph_projections.entry(mutation.scope).or_default();
        let record_key = (mutation.table, record.id.clone());
        if !projection.records.contains_key(&record_key) {
            projection.record_order.push(record_key.clone());
        }
        projection.records.insert(record_key, record);
        Ok(AppliedGraphMutation {
            event,
            inserted: true,
            mutated: true,
        })
    }

    /// Apply a graph mutation group and its explicit indexing intents under
    /// one in-memory write lock. This is atomic within this process, not durable.
    pub async fn apply_graph_mutations_with_index_jobs_atomic(
        &self,
        batch: GraphMutationBatch,
    ) -> StoreResult<Vec<AppliedGraphMutation>> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        apply_graph_mutation_batch_to_state(&mut state, batch)
    }

    /// Apply a batch only when its namespace-local uniqueness predicates still
    /// hold. Workspace and graph-space do not weaken canonical entity identity.
    /// Checks and graph/index-job writes share the same process lock.
    pub async fn apply_graph_mutations_with_index_jobs_if_absent(
        &self,
        batch: GraphMutationBatch,
        unique_record_ids: &[(GraphScope, String, String)],
        unique_metadata: &[GraphProjectionRead],
    ) -> StoreResult<Vec<AppliedGraphMutation>> {
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        for (scope, table, id) in unique_record_ids {
            if state
                .graph_projections
                .iter()
                .any(|(candidate_scope, projection)| {
                    candidate_scope.namespace == scope.namespace
                        && projection
                            .records
                            .contains_key(&(table.clone(), id.clone()))
                })
            {
                return Err(StoreError::Backend {
                    backend: "memory-graph-write".to_owned(),
                    message: format!("unique graph record already exists: {table}/{id}"),
                });
            }
        }
        for read in unique_metadata {
            let exists = state
                .graph_projections
                .iter()
                .any(|(candidate_scope, projection)| {
                    candidate_scope.namespace == read.scope.namespace
                        && projection.records.iter().any(|((table, _), record)| {
                            table == &read.table && read.metadata.matches(&record.metadata)
                        })
                });
            if exists {
                return Err(StoreError::Backend {
                    backend: "memory-graph-write".to_owned(),
                    message: format!("unique graph metadata already exists: {}", read.table),
                });
            }
        }
        apply_graph_mutation_batch_to_state(&mut state, batch)
    }

    /// Restore an isolated event snapshot without exposing restore semantics on
    /// authoritative store traits. Retained namespace-local sequences may start
    /// above one and contain gaps, but must be positive and strictly increasing.
    /// Cursor values are restored verbatim, including values beyond retained
    /// events; ordinary cursor advancement remains bounded by its write trait.
    pub fn restore_event_snapshot(
        &self,
        events: Vec<EntityEvent>,
        cursors: Vec<ReplayCursor>,
    ) -> StoreResult<()> {
        let mut restored = BTreeMap::<String, NamespaceState>::new();
        for event in events {
            namespace(&event.namespace)?;
            let scope = restored.entry(event.namespace.clone()).or_default();
            if event.seq <= 0
                || scope
                    .events
                    .last()
                    .is_some_and(|last| last.seq >= event.seq)
            {
                return Err(StoreError::InvalidRestoredEventSequence {
                    namespace: event.namespace,
                    seq: event.seq,
                });
            }
            if scope.event_seq_by_id.contains_key(&event.event_id) {
                return Err(StoreError::DuplicateRestoredEventId {
                    namespace: event.namespace,
                    event_id: event.event_id,
                });
            }
            scope.next_event_seq = event.seq;
            scope
                .event_seq_by_id
                .insert(event.event_id.clone(), event.seq);
            scope.events.push(event);
        }
        for cursor in cursors {
            namespace(&cursor.namespace)?;
            restored
                .entry(cursor.namespace)
                .or_default()
                .cursors
                .insert(cursor.consumer, cursor.last_seq);
        }

        let mut state = self.state.write().expect("in-memory store lock poisoned");
        for scope in state.namespaces.values_mut() {
            scope.events.clear();
            scope.event_seq_by_id.clear();
            scope.cursors.clear();
            scope.next_event_seq = 0;
        }
        for (namespace, restored_scope) in restored {
            let scope = Self::scope_mut(&mut state, &namespace);
            scope.events = restored_scope.events;
            scope.event_seq_by_id = restored_scope.event_seq_by_id;
            scope.cursors = restored_scope.cursors;
            scope.next_event_seq = restored_scope.next_event_seq;
        }
        Ok(())
    }

    /// Restore isolated named-projection rows for read inspection only. This
    /// inherent API intentionally does not add projection mutation to store traits.
    pub fn restore_projection_snapshot(
        &self,
        projections: Vec<NamedProjection>,
    ) -> StoreResult<()> {
        let mut restored = BTreeMap::<String, BTreeMap<String, NamedProjection>>::new();
        for projection in projections {
            namespace(&projection.namespace)?;
            let namespace = projection.namespace.clone();
            let key = projection.key.clone();
            if restored
                .entry(namespace.clone())
                .or_default()
                .insert(key.clone(), projection)
                .is_some()
            {
                return Err(StoreError::DuplicateRestoredProjection { namespace, key });
            }
        }
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        for scope in state.namespaces.values_mut() {
            scope.projections.clear();
        }
        for (namespace, projections) in restored {
            Self::scope_mut(&mut state, &namespace).projections = projections;
        }
        Ok(())
    }

    /// Read node and edge projections under one lock so readers cannot combine
    /// opposite sides of an atomic graph-mutation batch from different states.
    pub fn graph_node_edge_snapshot(
        &self,
        scope: &GraphScope,
        limit: usize,
    ) -> StoreResult<(Vec<GraphRecord>, Vec<GraphRecord>)> {
        namespace(&scope.namespace)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        let projection = state.graph_projections.get(scope);
        let rows_for_table = |table: &str| {
            projection
                .map(|projection| {
                    projection
                        .record_order
                        .iter()
                        .filter(|(record_table, _)| record_table == table)
                        .filter_map(|key| projection.records.get(key))
                        .take(limit)
                        .cloned()
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        };
        Ok((rows_for_table("gke_nodes"), rows_for_table("gke_edges")))
    }

    // PYTHON_REFERENCE_V1: rust=rust/crates/kogwistar-store-memory/src/graph_projection.rs#claim_visible_provider_event; python=kogwistar/agent/event_journal.py#claim_one,kogwistar/messaging/service.py#claim_pending_attempt; fixture=contracts/golden/agent-durable-provider-event-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/in_memory_provider_events.rs#in_memory_native_receive_claims_visible_event_and_routes_it; python_test=tests/agent/test_agent_event_journal.py#test_event_journal_persists_semantic_event_then_acknowledges_after_handler; note=ACL visibility and queue claim share one in-memory writer lock.
    /// Claim one provider-event lane only while holding the same lock used by
    /// graph projection writes, so ACL revocation cannot race visibility and
    /// claim in this process-local backend.
    pub fn claim_visible_provider_event(
        &self,
        scope: &GraphScope,
        conversation_id: &str,
        principal: &kogwistar_store::GraphAclPrincipal,
        filter: LaneMessageClaimFilter,
    ) -> StoreResult<Vec<ProjectedLaneMessage>> {
        if filter.namespace != scope.namespace || filter.limit == 0 {
            return Ok(Vec::new());
        }
        let now = now_seconds();
        let allowed_ids = filter
            .message_ids
            .as_ref()
            .map(|ids| ids.iter().collect::<std::collections::HashSet<_>>());
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let projection = state.graph_projections.get(scope);
        let graph_nodes = projection
            .into_iter()
            .flat_map(|projection| projection.record_order.iter())
            .filter(|(table, _)| table == "gke_nodes")
            .filter_map(|key| projection.and_then(|projection| projection.records.get(key)))
            .cloned()
            .collect::<Vec<_>>();
        let graph_edges = projection
            .into_iter()
            .flat_map(|projection| projection.record_order.iter())
            .filter(|(table, _)| table == "gke_edges")
            .filter_map(|key| projection.and_then(|projection| projection.records.get(key)))
            .cloned()
            .collect::<Vec<_>>();
        let eligible = |row: &&ProjectedLaneMessage| {
            row.namespace == filter.namespace
                && row.purpose == "agent_event"
                && row.inbox_id == filter.inbox_id
                && row.conversation_id == conversation_id
                && row.sender_id == "agent-runtime"
                && allowed_ids
                    .as_ref()
                    .is_none_or(|ids| ids.contains(&row.message_id))
                && filter
                    .run_id
                    .as_ref()
                    .is_none_or(|value| row.run_id.as_deref() == Some(value))
                && filter
                    .msg_type
                    .as_ref()
                    .is_none_or(|value| row.msg_type == *value)
                && filter
                    .recipient_id
                    .as_ref()
                    .is_none_or(|value| row.recipient_id == *value)
                && ((row.status == "pending" && row.available_at <= now)
                    || (row.status == "claimed"
                        && row
                            .lease_until
                            .as_ref()
                            .is_some_and(|value| timestamp_i64(value) < now)))
        };
        let candidate_lanes = state
            .lane_messages
            .values()
            .filter(eligible)
            .cloned()
            .collect::<Vec<_>>();
        if candidate_lanes.len() > 20_000 {
            return Err(StoreError::Backend {
                backend: "memory-provider-event-claim".to_owned(),
                message: "provider-event receive exceeded its 20000-candidate safety bound"
                    .to_owned(),
            });
        }
        let candidate_ids = candidate_lanes
            .iter()
            .map(|lane| lane.message_id.clone())
            .collect::<std::collections::BTreeSet<_>>();
        let mut acl_nodes = graph_nodes.clone();
        acl_nodes.extend(candidate_lanes.iter().map(|lane| {
            let mut candidate = GraphRecord::new(lane.message_id.clone());
            candidate.metadata = serde_json::json!({
                "entity_type": "lane_message",
                "mentions": []
            })
            .as_object()
            .expect("lane candidate metadata is an object")
            .clone();
            candidate
        }));
        let (visible_nodes, _) = kogwistar_store::graph_records_visible_by_acl(
            &acl_nodes,
            &graph_edges,
            "conversation",
            principal,
        );
        let visible_ids = visible_nodes
            .into_iter()
            .filter(|node| candidate_ids.contains(&node.id))
            .map(|node| node.id)
            .collect::<std::collections::BTreeSet<_>>();
        let mut ids = state
            .lane_messages
            .values()
            .filter(eligible)
            .filter(|row| visible_ids.contains(&row.message_id))
            .map(|row| row.message_id.clone())
            .collect::<Vec<_>>();
        ids.sort_by_key(|id| {
            let row = &state.lane_messages[id];
            (row.seq, row.created_at)
        });
        ids.truncate(filter.limit);
        for id in &ids {
            let row = state
                .lane_messages
                .get_mut(id)
                .expect("selected provider event lane disappeared");
            row.status = "claimed".to_owned();
            row.claimed_by = Some(filter.claimed_by.clone());
            row.lease_until = Some(integer_timestamp(now + filter.lease_seconds));
        }
        Ok(ids
            .into_iter()
            .map(|id| state.lane_messages[&id].clone())
            .collect())
    }

    /// Read graph rows and their vector candidates from one projection revision.
    /// ACL filtering can then use the returned rows without racing a concurrent
    /// atomic graph mutation between topology and vector-index reads.
    pub fn graph_node_edge_vector_snapshot(
        &self,
        scope: &GraphScope,
        limit: usize,
        table: &str,
        queries: &[VectorQuery],
    ) -> StoreResult<GraphNodeEdgeVectorSnapshot> {
        if !matches!(table, "gke_nodes" | "gke_edges") {
            return Err(StoreError::Backend {
                backend: "memory-graph-snapshot".to_owned(),
                message: "vector snapshot table must be gke_nodes or gke_edges".to_owned(),
            });
        }
        namespace(&scope.namespace)?;
        for query in queries {
            finite(&query.embedding)?;
        }
        let state = self.state.read().expect("in-memory store lock poisoned");
        let projection = state.graph_projections.get(scope);
        let rows_for_table = |table: &str| {
            projection
                .map(|projection| {
                    projection
                        .record_order
                        .iter()
                        .filter(|(record_table, _)| record_table == table)
                        .filter_map(|key| projection.records.get(key))
                        .take(limit)
                        .cloned()
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        };
        let nodes = rows_for_table("gke_nodes");
        let edges = rows_for_table("gke_edges");
        let matches = queries
            .iter()
            .map(|query| graph_projection_vector_matches(projection, table, query))
            .collect::<StoreResult<Vec<_>>>()?;
        Ok((nodes, edges, matches))
    }

    pub(super) fn graph_projection_rows(
        &self,
        read: &GraphProjectionRead,
    ) -> StoreResult<Vec<GraphRecord>> {
        namespace(&read.scope.namespace)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        let mut rows = state
            .graph_projections
            .get(&read.scope)
            .map(|projection| {
                projection
                    .record_order
                    .iter()
                    .filter(|(table, _)| table == &read.table)
                    .filter_map(|key| projection.records.get(key))
                    .filter(|record| read.metadata.matches(&record.metadata))
                    .cloned()
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if let Some(ids) = &read.ids {
            rows.retain(|record| ids.contains(&record.id));
        }
        Ok(rows)
    }

    pub(super) fn scope<'a>(state: &'a State, ns: &str) -> Option<&'a NamespaceState> {
        state.namespaces.get(ns)
    }
    pub(super) fn scope_mut<'a>(state: &'a mut State, ns: &str) -> &'a mut NamespaceState {
        state.namespaces.entry(ns.to_owned()).or_default()
    }
}

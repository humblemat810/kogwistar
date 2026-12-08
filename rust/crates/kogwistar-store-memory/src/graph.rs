// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-memory/src/graph.rs; python=kogwistar/engine_core/rust_postgres_session.py
use super::*;

impl GraphReadStore for InMemoryStore {
    async fn graph_record(&self, ns: &str, id: &str) -> StoreResult<Option<GraphRecord>> {
        namespace(ns)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        let matches = Self::scope(&state, ns)
            .into_iter()
            .flat_map(|scope| scope.record_order.iter())
            .filter(|(_, record_id)| record_id == id)
            .filter_map(|key| Self::scope(&state, ns)?.records.get(key))
            .cloned()
            .collect::<Vec<_>>();
        match matches.as_slice() {
            [] => Ok(None),
            [record] => Ok(Some(record.clone())),
            _ => Err(StoreError::Backend {
                backend: "memory-graph-read".to_owned(),
                message: "record ID is ambiguous across entity kinds; use a kind-aware read"
                    .to_owned(),
            }),
        }
    }

    async fn graph_record_of_kind(
        &self,
        ns: &str,
        kind: GraphEntityKind,
        id: &str,
    ) -> StoreResult<Option<GraphRecord>> {
        namespace(ns)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        let key = (graph_kind_name(kind).to_owned(), id.to_owned());
        Ok(Self::scope(&state, ns)
            .and_then(|scope| scope.records.get(&key))
            .cloned())
    }
    async fn graph_records(
        &self,
        ns: &str,
        filter: &MetadataFilter,
    ) -> StoreResult<Vec<GraphRecord>> {
        namespace(ns)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        Ok(Self::scope(&state, ns)
            .map(|scope| {
                scope
                    .record_order
                    .iter()
                    .filter_map(|key| scope.records.get(key))
                    .filter(|record| filter.matches(&record.metadata))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default())
    }
    async fn graph_records_of_kind(
        &self,
        ns: &str,
        kind: GraphEntityKind,
        filter: &MetadataFilter,
    ) -> StoreResult<Vec<GraphRecord>> {
        namespace(ns)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        Ok(Self::scope(&state, ns)
            .map(|scope| {
                scope
                    .record_order
                    .iter()
                    .filter(|(record_kind, _)| record_kind == graph_kind_name(kind))
                    .filter_map(|key| scope.records.get(key))
                    .filter(|record| filter.matches(&record.metadata))
                    .cloned()
                    .collect()
            })
            .unwrap_or_default())
    }
    async fn vector_query(&self, ns: &str, query: &VectorQuery) -> StoreResult<Vec<VectorMatch>> {
        namespace(ns)?;
        finite(&query.embedding)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        let mut results = match query.metric {
            DistanceMetric::Cosine => Self::scope(&state, ns)
                .into_iter()
                .flat_map(|scope| {
                    scope
                        .record_order
                        .iter()
                        .filter_map(|key| scope.records.get(key))
                })
                .filter(|record| query.metadata.matches(&record.metadata))
                .filter(|record| record.embedding.is_some())
                .map(|record| VectorMatch {
                    record: record.clone(),
                    distance: cosine_memory_distance(&query.embedding, record.embedding.as_deref()),
                })
                .collect(),
            DistanceMetric::L2 | DistanceMetric::InnerProduct => Self::scope(&state, ns)
                .into_iter()
                .flat_map(|scope| {
                    scope
                        .record_order
                        .iter()
                        .filter_map(|key| scope.records.get(key))
                })
                .filter(|record| query.metadata.matches(&record.metadata))
                .filter_map(|record| {
                    record.embedding.as_deref().map(|vector| {
                        distance(query.metric, &query.embedding, vector).map(|distance| {
                            VectorMatch {
                                record: record.clone(),
                                distance,
                            }
                        })
                    })
                })
                .collect::<StoreResult<Vec<_>>>()?,
        };
        // `sort_by` is stable, so equal distances retain namespace insertion order.
        results.sort_by(|left, right| left.distance.total_cmp(&right.distance));
        results.truncate(query.limit);
        Ok(results)
    }

    async fn vector_query_of_kind(
        &self,
        ns: &str,
        kind: GraphEntityKind,
        query: &VectorQuery,
    ) -> StoreResult<Vec<VectorMatch>> {
        namespace(ns)?;
        finite(&query.embedding)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        let records = Self::scope(&state, ns)
            .into_iter()
            .flat_map(|scope| {
                scope
                    .record_order
                    .iter()
                    .filter(|(record_kind, _)| record_kind == graph_kind_name(kind))
                    .filter_map(|key| scope.records.get(key))
            })
            .filter(|record| query.metadata.matches(&record.metadata));
        let mut results = match query.metric {
            DistanceMetric::Cosine => records
                .filter(|record| record.embedding.is_some())
                .map(|record| VectorMatch {
                    record: record.clone(),
                    distance: cosine_memory_distance(&query.embedding, record.embedding.as_deref()),
                })
                .collect(),
            DistanceMetric::L2 | DistanceMetric::InnerProduct => records
                .filter_map(|record| {
                    record.embedding.as_deref().map(|vector| {
                        distance(query.metric, &query.embedding, vector).map(|distance| {
                            VectorMatch {
                                record: record.clone(),
                                distance,
                            }
                        })
                    })
                })
                .collect::<StoreResult<Vec<_>>>()?,
        };
        results.sort_by(|left, right| left.distance.total_cmp(&right.distance));
        results.truncate(query.limit);
        Ok(results)
    }

    async fn vector_query_of_kind_numeric_lte(
        &self,
        ns: &str,
        kind: GraphEntityKind,
        query: &VectorQuery,
        field: &str,
        maximum: f64,
    ) -> StoreResult<Vec<VectorMatch>> {
        if field.trim().is_empty() || !maximum.is_finite() {
            return Err(StoreError::Backend {
                backend: "memory-graph-read".to_owned(),
                message: "invalid numeric metadata bound".to_owned(),
            });
        }
        let mut bounded_query = query.clone();
        bounded_query.limit = usize::MAX;
        let mut matches = self.vector_query_of_kind(ns, kind, &bounded_query).await?;
        matches.retain(|matched| {
            matched
                .record
                .metadata
                .get(field)
                .and_then(Value::as_f64)
                .is_some_and(|value| value <= maximum)
        });
        matches.truncate(query.limit);
        Ok(matches)
    }
}

impl GraphWriteStore for InMemoryStore {
    async fn upsert_graph_record(&self, ns: &str, record: GraphRecord) -> StoreResult<()> {
        namespace(ns)?;
        if record.id.is_empty() {
            return Err(StoreError::EmptyRecordId);
        }
        if let Some(vector) = &record.embedding {
            finite(vector)?;
        }
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let scope = Self::scope_mut(&mut state, ns);
        let key = (String::new(), record.id.clone());
        if !scope.records.contains_key(&key) {
            scope.record_order.push(key.clone());
        }
        scope.records.insert(key, record);
        Ok(())
    }
    async fn delete_graph_record(&self, ns: &str, id: &str) -> StoreResult<bool> {
        namespace(ns)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let scope = Self::scope_mut(&mut state, ns);
        let matching_keys = scope
            .record_order
            .iter()
            .filter(|(_, record_id)| record_id == id)
            .cloned()
            .collect::<Vec<_>>();
        if matching_keys.len() > 1 {
            return Err(StoreError::Backend {
                backend: "memory-graph-write".to_owned(),
                message: "record ID is ambiguous across entity kinds; use a kind-aware delete"
                    .to_owned(),
            });
        }
        let Some(key) = matching_keys.first() else {
            return Ok(false);
        };
        scope.record_order.retain(|record_key| record_key != key);
        Ok(scope.records.remove(key).is_some())
    }

    async fn upsert_graph_record_of_kind(
        &self,
        ns: &str,
        kind: GraphEntityKind,
        record: GraphRecord,
    ) -> StoreResult<()> {
        namespace(ns)?;
        if record.id.is_empty() {
            return Err(StoreError::EmptyRecordId);
        }
        if let Some(vector) = &record.embedding {
            finite(vector)?;
        }
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let scope = Self::scope_mut(&mut state, ns);
        let key = (graph_kind_name(kind).to_owned(), record.id.clone());
        if !scope.records.contains_key(&key) {
            scope.record_order.push(key.clone());
        }
        scope.records.insert(key, record);
        Ok(())
    }

    async fn delete_graph_record_of_kind(
        &self,
        ns: &str,
        kind: GraphEntityKind,
        id: &str,
    ) -> StoreResult<bool> {
        namespace(ns)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let scope = Self::scope_mut(&mut state, ns);
        let key = (graph_kind_name(kind).to_owned(), id.to_owned());
        scope.record_order.retain(|record_key| record_key != &key);
        Ok(scope.records.remove(&key).is_some())
    }
}

impl GraphProjectionWriteStore for InMemoryStore {
    async fn upsert_graph_projection_record(
        &self,
        namespace: &str,
        entity_kind: &str,
        record: GraphRecord,
    ) -> StoreResult<()> {
        let kind = projection_entity_kind(entity_kind)?;
        self.upsert_graph_record_of_kind(namespace, kind, record)
            .await
    }

    async fn delete_graph_projection_record(
        &self,
        namespace: &str,
        entity_kind: &str,
        id: &str,
    ) -> StoreResult<bool> {
        let kind = projection_entity_kind(entity_kind)?;
        self.delete_graph_record_of_kind(namespace, kind, id).await
    }
}

impl GraphMutationStore for InMemoryStore {
    fn graph_authority_capability(&self) -> GraphAuthorityCapability {
        GraphAuthorityCapability::AtomicBatchWithIndexJobs
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-memory/src/graph.rs#apply_graph_mutation; python=kogwistar/engine_core/rust_postgres_session.py#RustEnginePostgresMetaStore.apply_graph_mutation
    async fn apply_graph_mutation(
        &self,
        mutation: GraphMutation,
    ) -> StoreResult<AppliedGraphMutation> {
        InMemoryStore::apply_graph_mutation(self, mutation).await
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-memory/src/graph.rs#apply_graph_mutations_atomic; python=kogwistar/engine_core/rust_postgres_session.py#RustEnginePostgresMetaStore.apply_graph_mutations_atomic
    async fn apply_graph_mutations_atomic(
        &self,
        mutations: Vec<GraphMutation>,
    ) -> StoreResult<Vec<AppliedGraphMutation>> {
        self.apply_graph_mutations_with_index_jobs_atomic(GraphMutationBatch {
            mutations,
            index_jobs: Vec::new(),
        })
        .await
    }

    async fn apply_graph_mutations_with_index_jobs_atomic(
        &self,
        batch: GraphMutationBatch,
    ) -> StoreResult<Vec<AppliedGraphMutation>> {
        InMemoryStore::apply_graph_mutations_with_index_jobs_atomic(self, batch).await
    }

    async fn graph_projection_records(
        &self,
        read: GraphProjectionRead,
    ) -> StoreResult<Vec<GraphRecord>> {
        let mut rows = self.graph_projection_rows(&read)?;
        rows.truncate(read.limit);
        Ok(rows)
    }

    async fn graph_projection_page(
        &self,
        page: GraphProjectionPageRead,
    ) -> StoreResult<Vec<GraphRecord>> {
        let GraphProjectionPageRead { read, after_id } = page;
        let mut rows = self.graph_projection_rows(&read)?;
        if let Some(after_id) = after_id {
            rows.retain(|record| record.id > after_id);
        }
        rows.sort_by(|left, right| left.id.cmp(&right.id));
        rows.truncate(read.limit);
        Ok(rows)
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-store-memory/src/graph.rs#graph_projection_vector_query; python=kogwistar/engine_core/rust_postgres_session.py#RustEnginePostgresMetaStore.graph_projection_vector_query
    async fn graph_projection_vector_query(
        &self,
        query: GraphProjectionVectorQuery,
    ) -> StoreResult<Vec<VectorMatch>> {
        if query.query.embedding.len() != query.embedding_dim {
            return Err(StoreError::VectorDimensionMismatch {
                expected: query.embedding_dim,
                actual: query.query.embedding.len(),
            });
        }
        namespace(&query.scope.namespace)?;
        finite(&query.query.embedding)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        let projection = state.graph_projections.get(&query.scope);
        graph_projection_vector_matches(projection, &query.table, &query.query)
    }
}

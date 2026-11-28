use super::*;

impl ProjectionReadStore for InMemoryStore {
    async fn named_projection(&self, ns: &str, key: &str) -> StoreResult<Option<NamedProjection>> {
        namespace(ns)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        Ok(Self::scope(&state, ns)
            .and_then(|scope| scope.projections.get(key))
            .cloned())
    }

    async fn named_projections(&self, ns: &str) -> StoreResult<Vec<NamedProjection>> {
        namespace(ns)?;
        let state = self.state.read().expect("in-memory store lock poisoned");
        Ok(Self::scope(&state, ns)
            .map(|scope| scope.projections.values().cloned().collect())
            .unwrap_or_default())
    }
}

impl ProjectionWriteStore for InMemoryStore {
    async fn replace_named_projection(
        &self,
        ns: &str,
        key: &str,
        projection: NamedProjectionWrite,
    ) -> StoreResult<()> {
        namespace(ns)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        Self::scope_mut(&mut state, ns).projections.insert(
            key.to_owned(),
            NamedProjection {
                namespace: ns.to_owned(),
                key: key.to_owned(),
                payload: projection.payload,
                last_authoritative_seq: projection.last_authoritative_seq,
                last_materialized_seq: projection.last_materialized_seq,
                projection_schema_version: projection.projection_schema_version,
                materialization_status: projection.materialization_status,
                updated_at_ms: now_ms(),
            },
        );
        Ok(())
    }

    async fn compare_and_swap_named_projection(
        &self,
        ns: &str,
        key: &str,
        expected_last_authoritative_seq: Option<i64>,
        expected_last_materialized_seq: Option<i64>,
        projection: NamedProjectionWrite,
    ) -> StoreResult<bool> {
        namespace(ns)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let existing = Self::scope(&state, ns)
            .and_then(|scope| scope.projections.get(key))
            .cloned();
        let matches = match (
            expected_last_authoritative_seq,
            expected_last_materialized_seq,
            existing.as_ref(),
        ) {
            (None, None, None) => true,
            (Some(authoritative), Some(materialized), Some(row)) => {
                row.last_authoritative_seq == authoritative
                    && row.last_materialized_seq == materialized
            }
            _ => false,
        };
        if !matches {
            return Ok(false);
        }
        Self::scope_mut(&mut state, ns).projections.insert(
            key.to_owned(),
            NamedProjection {
                namespace: ns.to_owned(),
                key: key.to_owned(),
                payload: projection.payload,
                last_authoritative_seq: projection.last_authoritative_seq,
                last_materialized_seq: projection.last_materialized_seq,
                projection_schema_version: projection.projection_schema_version,
                materialization_status: projection.materialization_status,
                updated_at_ms: now_ms(),
            },
        );
        Ok(true)
    }

    async fn compare_and_swap_named_projections(
        &self,
        mut updates: Vec<NamedProjectionCas>,
    ) -> StoreResult<bool> {
        updates.sort_by(|left, right| {
            (&left.namespace, &left.key).cmp(&(&right.namespace, &right.key))
        });
        let mut seen = BTreeSet::new();
        for update in &updates {
            namespace(&update.namespace)?;
            if !seen.insert((update.namespace.as_str(), update.key.as_str())) {
                return Err(StoreError::DuplicateRestoredProjection {
                    namespace: update.namespace.clone(),
                    key: update.key.clone(),
                });
            }
        }

        let mut state = self.state.write().expect("in-memory store lock poisoned");
        for update in &updates {
            let existing = Self::scope(&state, &update.namespace)
                .and_then(|scope| scope.projections.get(&update.key));
            let matches = match (
                update.expected_last_authoritative_seq,
                update.expected_last_materialized_seq,
                existing,
            ) {
                (None, None, None) => true,
                (Some(authoritative), Some(materialized), Some(row)) => {
                    row.last_authoritative_seq == authoritative
                        && row.last_materialized_seq == materialized
                }
                _ => false,
            };
            if !matches {
                return Ok(false);
            }
        }

        for update in updates {
            Self::scope_mut(&mut state, &update.namespace)
                .projections
                .insert(
                    update.key.clone(),
                    NamedProjection {
                        namespace: update.namespace,
                        key: update.key,
                        payload: update.projection.payload,
                        last_authoritative_seq: update.projection.last_authoritative_seq,
                        last_materialized_seq: update.projection.last_materialized_seq,
                        projection_schema_version: update.projection.projection_schema_version,
                        materialization_status: update.projection.materialization_status,
                        updated_at_ms: now_ms(),
                    },
                );
        }
        Ok(true)
    }

    async fn clear_named_projection(&self, ns: &str, key: &str) -> StoreResult<()> {
        namespace(ns)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        if let Some(scope) = state.namespaces.get_mut(ns) {
            scope.projections.remove(key);
        }
        Ok(())
    }

    async fn clear_projection_namespace(&self, ns: &str) -> StoreResult<()> {
        namespace(ns)?;
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        if let Some(scope) = state.namespaces.get_mut(ns) {
            scope.projections.clear();
        }
        Ok(())
    }
}

use super::*;

impl VectorCollectionStore for InMemoryStore {
    async fn upsert_vector_collection(
        &self,
        ns: &str,
        collection: &str,
        records: Vec<GraphRecord>,
    ) -> StoreResult<()> {
        namespace(ns)?;
        collection_name(collection)?;
        if records.len() > 10_000 {
            return Err(StoreError::Backend {
                backend: "memory-vector-collection".to_owned(),
                message: "upsert batch exceeds the 10000-record limit".to_owned(),
            });
        }
        for record in &records {
            if record.id.trim().is_empty() || record.id.contains('\0') {
                return Err(StoreError::InvalidIdentifier {
                    identifier: "vector collection record id",
                });
            }
            if let Some(embedding) = &record.embedding {
                finite(embedding)?;
            }
        }
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        let collection_records = state
            .vector_collections
            .entry((ns.to_owned(), collection.to_owned()))
            .or_default();
        for record in records {
            if let Some(existing) = collection_records
                .iter_mut()
                .find(|existing| existing.id == record.id)
            {
                *existing = record;
            } else {
                collection_records.push(record);
            }
        }
        Ok(())
    }

    async fn delete_vector_collection_records(
        &self,
        ns: &str,
        collection: &str,
        ids: Vec<String>,
    ) -> StoreResult<()> {
        namespace(ns)?;
        collection_name(collection)?;
        if ids.len() > 10_000 {
            return Err(StoreError::Backend {
                backend: "memory-vector-collection".to_owned(),
                message: "delete batch exceeds the 10000-record limit".to_owned(),
            });
        }
        if ids
            .iter()
            .any(|id| id.trim().is_empty() || id.contains('\0'))
        {
            return Err(StoreError::InvalidIdentifier {
                identifier: "vector collection record id",
            });
        }
        let ids = ids.into_iter().collect::<std::collections::BTreeSet<_>>();
        let mut state = self.state.write().expect("in-memory store lock poisoned");
        if let Some(records) = state
            .vector_collections
            .get_mut(&(ns.to_owned(), collection.to_owned()))
        {
            records.retain(|record| !ids.contains(&record.id));
        }
        Ok(())
    }

    async fn query_vector_collection(
        &self,
        ns: &str,
        collection: &str,
        query: &VectorQuery,
    ) -> StoreResult<Vec<VectorMatch>> {
        namespace(ns)?;
        collection_name(collection)?;
        finite(&query.embedding)?;
        if query.limit > 10_000 {
            return Err(StoreError::Backend {
                backend: "memory-vector-collection".to_owned(),
                message: "query limit exceeds the 10000-record limit".to_owned(),
            });
        }
        let state = self.state.read().expect("in-memory store lock poisoned");
        let Some(records) = state
            .vector_collections
            .get(&(ns.to_owned(), collection.to_owned()))
        else {
            return Ok(Vec::new());
        };
        let mut matches = records
            .iter()
            .filter(|record| query.metadata.matches(&record.metadata))
            .map(|record| {
                let distance = match query.metric {
                    DistanceMetric::Cosine => {
                        cosine_memory_distance(&query.embedding, record.embedding.as_deref())
                    }
                    metric => match record.embedding.as_deref() {
                        Some(embedding) => distance(metric, &query.embedding, embedding)?,
                        None => 2.0,
                    },
                };
                Ok(VectorMatch {
                    record: record.clone(),
                    distance,
                })
            })
            .collect::<StoreResult<Vec<_>>>()?;
        matches.sort_by(|left, right| left.distance.total_cmp(&right.distance));
        matches.truncate(query.limit);
        Ok(matches)
    }
}

impl NodeIndexStore for InMemoryStore {
    async fn upsert_node_index(&self, index: &str, records: Vec<GraphRecord>) -> StoreResult<()> {
        self.upsert_vector_collection("__node_index__", index, records)
            .await
    }

    async fn get_node_index(&self, index: &str, ids: &[String]) -> StoreResult<Vec<GraphRecord>> {
        collection_name(index)?;
        if ids.len() > 10_000 {
            return Err(StoreError::Backend {
                backend: "memory-node-index".to_owned(),
                message: "lookup exceeds the 10000-ID limit".to_owned(),
            });
        }
        let state = self.state.read().expect("in-memory store lock poisoned");
        let records = state
            .vector_collections
            .get(&("__node_index__".to_owned(), index.to_owned()));
        let Some(records) = records else {
            return Ok(Vec::new());
        };
        let by_id = records
            .iter()
            .map(|record| (record.id.as_str(), record))
            .collect::<BTreeMap<_, _>>();
        Ok(ids
            .iter()
            .filter_map(|id| by_id.get(id.as_str()).map(|record| (*record).clone()))
            .collect())
    }

    async fn query_node_index(
        &self,
        index: &str,
        query: &VectorQuery,
    ) -> StoreResult<Vec<VectorMatch>> {
        self.query_vector_collection("__node_index__", index, query)
            .await
    }
}

//! Canonical graph writes and the node-index projection over PGlite.

use kogwistar_store::{
    GraphEntityKind, GraphProjectionWriteStore, GraphRecord, GraphScope, GraphWriteStore,
    NodeIndexStore, StoreError, StoreResult, VectorMatch, VectorQuery,
};
use serde_json::{Map, Value};

use crate::graph_record_from_row;
use crate::store::PgliteStore;
use crate::transport::PgliteTransport;

fn namespace_predicate(start: usize) -> String {
    format!("COALESCE(metadata->>'namespace', 'default') = ${start}")
}

fn table_for(kind: GraphEntityKind) -> &'static str {
    match kind {
        GraphEntityKind::Node => "gke_nodes",
        GraphEntityKind::Edge => "gke_edges",
    }
}

impl<T: PgliteTransport> GraphWriteStore for PgliteStore<T> {
    async fn upsert_graph_record(&self, namespace: &str, record: GraphRecord) -> StoreResult<()> {
        self.upsert_graph_record_of_kind(namespace, GraphEntityKind::Node, record)
            .await
    }

    async fn upsert_graph_record_of_kind(
        &self,
        namespace: &str,
        kind: GraphEntityKind,
        record: GraphRecord,
    ) -> StoreResult<()> {
        kogwistar_store_sql::require_namespace(namespace)?;
        if record.id.is_empty() {
            return Err(StoreError::EmptyRecordId);
        }

        let table = table_for(kind);
        let embedding_dim = record.embedding.as_ref().map_or(0, Vec::len);
        let mut metadata = record.metadata.clone();
        metadata.insert("namespace".to_owned(), Value::String(namespace.to_owned()));
        let statement = crate::upsert_graph_projection_statement(
            &self.tables().schema,
            table,
            &GraphRecord {
                id: record.id.clone(),
                document: record.document.clone(),
                metadata,
                embedding: record.embedding.clone(),
            },
            embedding_dim,
            false,
        )
        .map_err(|error| StoreError::Backend {
            backend: "pglite".to_owned(),
            message: error.to_string(),
        })?;
        self.transport()
            .query(&statement)
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: error.to_string(),
            })?;
        Ok(())
    }

    async fn delete_graph_record(&self, namespace: &str, id: &str) -> StoreResult<bool> {
        self.delete_graph_record_of_kind(namespace, GraphEntityKind::Node, id)
            .await
    }

    async fn delete_graph_record_of_kind(
        &self,
        namespace: &str,
        kind: GraphEntityKind,
        id: &str,
    ) -> StoreResult<bool> {
        kogwistar_store_sql::require_namespace(namespace)?;
        if id.is_empty() {
            return Err(StoreError::EmptyRecordId);
        }

        let relation = crate::graph_table(&self.tables().schema, table_for(kind))?;
        let row = self
            .transport()
            .query(&crate::Statement {
                sql: format!(
                    "SELECT metadata::TEXT FROM {relation} WHERE id = $1 AND {}",
                    namespace_predicate(2)
                ),
                params: vec![
                    Value::String(id.to_owned()),
                    Value::String(namespace.to_owned()),
                ],
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: error.to_string(),
            })?
            .into_iter()
            .next();
        let Some(row) = row else {
            return Ok(false);
        };
        let metadata_json = row["metadata"].as_str().unwrap_or_default();
        let metadata: Map<String, Value> =
            serde_json::from_str(metadata_json).map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: format!("graph metadata is not valid JSON: {error}"),
            })?;
        let scope = GraphScope {
            namespace: namespace.to_owned(),
            workspace_id: metadata
                .get("workspace_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            graph_space: metadata
                .get("graph_space")
                .and_then(Value::as_str)
                .map(str::to_owned),
        };
        self.transport()
            .query(&crate::Statement {
                sql: format!(
                    "DELETE FROM {relation} WHERE id = $1 AND {}",
                    kogwistar_store_sql::graph::graph_scope_identity_predicate(2)
                ),
                params: vec![
                    Value::String(id.to_owned()),
                    Value::String(scope.namespace),
                    Value::String(scope.workspace_id.unwrap_or_default()),
                    Value::String(scope.graph_space.unwrap_or_default()),
                ],
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: error.to_string(),
            })?;
        Ok(true)
    }
}

impl<T: PgliteTransport> GraphProjectionWriteStore for PgliteStore<T> {
    async fn upsert_graph_projection_record(
        &self,
        namespace: &str,
        entity_kind: &str,
        record: GraphRecord,
    ) -> StoreResult<()> {
        let kind = match entity_kind {
            "node" => GraphEntityKind::Node,
            "edge" => GraphEntityKind::Edge,
            _ => {
                return Err(StoreError::InvalidEntityEventPayload {
                    message: "projection upsert supports node or edge only".to_owned(),
                });
            }
        };
        if record.embedding.as_ref().is_none_or(Vec::is_empty) {
            return Err(StoreError::InvalidEntityEventPayload {
                message: "embedding promotion requires a non-empty vector".to_owned(),
            });
        }
        self.upsert_graph_record_of_kind(namespace, kind, record)
            .await
    }

    async fn delete_graph_projection_record(
        &self,
        namespace: &str,
        entity_kind: &str,
        id: &str,
    ) -> StoreResult<bool> {
        kogwistar_store_sql::require_namespace(namespace)?;
        if id.is_empty() {
            return Err(StoreError::EmptyRecordId);
        }
        let relation = match entity_kind {
            "node" => crate::graph_table(&self.tables().schema, "gke_nodes")?,
            "edge" => crate::graph_table(&self.tables().schema, "gke_edges")?,
            _ => {
                return Err(StoreError::InvalidEntityEventPayload {
                    message: "projection deletion supports node or edge only".to_owned(),
                });
            }
        };
        let row = self
            .transport()
            .query(&crate::Statement {
                sql: format!(
                    "SELECT metadata::TEXT FROM {relation} WHERE id = $1 AND {namespace_where}",
                    namespace_where = namespace_predicate(2)
                ),
                params: vec![
                    Value::String(id.to_owned()),
                    Value::String(namespace.to_owned()),
                ],
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: error.to_string(),
            })?
            .into_iter()
            .next();
        let Some(row) = row else {
            return Ok(false);
        };
        let metadata_json = row["metadata"].as_str().unwrap_or_default();
        let metadata: Map<String, Value> =
            serde_json::from_str(metadata_json).map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: format!("graph metadata is not valid JSON: {error}"),
            })?;
        if !crate::store::canonical_tombstone_present(&metadata) {
            return Ok(false);
        }
        let scope = GraphScope {
            namespace: namespace.to_owned(),
            workspace_id: metadata
                .get("workspace_id")
                .and_then(Value::as_str)
                .map(str::to_owned),
            graph_space: metadata
                .get("graph_space")
                .and_then(Value::as_str)
                .map(str::to_owned),
        };
        self.transport()
            .query(&crate::Statement {
                sql: format!(
                    "DELETE FROM {relation} WHERE id = $1 AND {}",
                    kogwistar_store_sql::graph::graph_scope_identity_predicate(2)
                ),
                params: vec![
                    Value::String(id.to_owned()),
                    Value::String(scope.namespace),
                    Value::String(scope.workspace_id.unwrap_or_default()),
                    Value::String(scope.graph_space.unwrap_or_default()),
                ],
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: error.to_string(),
            })?;
        Ok(true)
    }
}

impl<T: PgliteTransport> NodeIndexStore for PgliteStore<T> {
    async fn upsert_node_index(&self, index: &str, records: Vec<GraphRecord>) -> StoreResult<()> {
        kogwistar_store_sql::require_namespace(index)?;
        let table = crate::graph_table(&self.tables().schema, "gke_node_index")?;
        for record in &records {
            let embedding = record
                .embedding
                .as_deref()
                .ok_or_else(|| StoreError::Backend {
                    backend: "pglite-node-index".to_owned(),
                    message: "node index records require embeddings".to_owned(),
                })?;
            let mut metadata = record.metadata.clone();
            metadata.insert("namespace".to_owned(), Value::String(index.to_owned()));
            let metadata_json =
                serde_json::to_string(&metadata).map_err(|error| StoreError::Backend {
                    backend: "pglite-node-index".to_owned(),
                    message: format!("metadata is not serializable: {error}"),
                })?;
            let embedding_text = kogwistar_store_sql::graph::vector_literal(embedding);
            self.transport()
                .query(&crate::Statement {
                    sql: format!(
                        "INSERT INTO {table}(id, document, metadata, embedding) \
                         VALUES ($1, $2, $3::TEXT::JSONB, $4) \
                         ON CONFLICT (id) DO UPDATE SET \
                         document = EXCLUDED.document, metadata = EXCLUDED.metadata, \
                         embedding = EXCLUDED.embedding, updated_at = NOW()"
                    ),
                    params: vec![
                        Value::String(record.id.clone()),
                        record
                            .document
                            .clone()
                            .map(Value::String)
                            .unwrap_or(Value::Null),
                        Value::String(metadata_json),
                        Value::String(embedding_text),
                    ],
                })
                .await
                .map_err(|error| StoreError::Backend {
                    backend: "pglite-node-index".to_owned(),
                    message: error.to_string(),
                })?;
        }
        Ok(())
    }

    async fn get_node_index(&self, index: &str, ids: &[String]) -> StoreResult<Vec<GraphRecord>> {
        kogwistar_store_sql::require_namespace(index)?;
        let table = crate::graph_table(&self.tables().schema, "gke_node_index")?;
        let mut records = Vec::with_capacity(ids.len());
        for id in ids {
            let rows = self
                .transport()
                .query(&crate::Statement {
                    sql: format!(
                        "SELECT id, document, metadata::TEXT, embedding::TEXT \
                         FROM {table} WHERE id = $1 AND metadata->>'namespace' = $2"
                    ),
                    params: vec![Value::String(id.clone()), Value::String(index.to_owned())],
                })
                .await
                .map_err(|error| StoreError::Backend {
                    backend: "pglite-node-index".to_owned(),
                    message: error.to_string(),
                })?;
            for row in &rows {
                records.push(
                    graph_record_from_row(row).map_err(|error| StoreError::Backend {
                        backend: "pglite-node-index".to_owned(),
                        message: error.to_string(),
                    })?,
                );
            }
        }
        Ok(records)
    }

    async fn query_node_index(
        &self,
        index: &str,
        query: &VectorQuery,
    ) -> StoreResult<Vec<VectorMatch>> {
        kogwistar_store_sql::require_namespace(index)?;
        if query.limit == 0 {
            return Ok(Vec::new());
        }
        let table = crate::graph_table(&self.tables().schema, "gke_node_index")?;
        let rows = self
            .transport()
            .query(&crate::Statement {
                sql: format!(
                    "SELECT id, document, metadata::TEXT, embedding::TEXT, \
                     0.0::DOUBLE PRECISION AS distance \
                     FROM {table} WHERE metadata->>'namespace' = $1 \
                     ORDER BY id ASC LIMIT $2::TEXT::BIGINT"
                ),
                params: vec![
                    Value::String(index.to_owned()),
                    Value::Number(serde_json::Number::from(query.limit)),
                ],
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite-node-index".to_owned(),
                message: error.to_string(),
            })?;
        rows.iter()
            .map(|row| {
                let record = graph_record_from_row(row).map_err(|error| StoreError::Backend {
                    backend: "pglite-node-index".to_owned(),
                    message: error.to_string(),
                })?;
                let distance = row.get("distance").and_then(Value::as_f64).unwrap_or(0.0);
                Ok(VectorMatch { record, distance })
            })
            .collect()
    }
}

//! The graph read and vector collection store contracts over PGlite.
//!
//! These are the read-side store traits the workbench needs: the graph reads
//! feed the renderer, and the vector collections feed the search lanes.

use kogwistar_store::{
    GraphEntityKind, GraphProjectionRead, GraphProjectionVectorQuery, GraphReadStore, GraphRecord,
    GraphScope, MetadataFilter, StoreError, StoreResult, VectorCollectionStore, VectorMatch,
    VectorQuery,
};
use serde_json::Value;

use crate::store::PgliteStore;
use crate::transport::PgliteTransport;
use crate::{
    graph_projection_records_statement, graph_projection_vector_query_statement,
    graph_record_from_row, vector_match_from_row,
};

fn scope_for(namespace: &str) -> GraphScope {
    GraphScope {
        namespace: namespace.to_owned(),
        workspace_id: None,
        graph_space: None,
    }
}

fn table_for(kind: GraphEntityKind) -> &'static str {
    match kind {
        GraphEntityKind::Node => "gke_nodes",
        GraphEntityKind::Edge => "gke_edges",
    }
}

fn read_statement(
    schema: &str,
    namespace: &str,
    table: &str,
    ids: Option<&[String]>,
    metadata: &MetadataFilter,
    limit: usize,
) -> Result<crate::Statement, crate::PgliteSqlError> {
    let read = GraphProjectionRead {
        scope: scope_for(namespace),
        table: table.to_owned(),
        ids: ids.map(|ids| ids.to_vec()),
        metadata: metadata.clone(),
        limit,
    };
    graph_projection_records_statement(schema, &read)
}

async fn query_rows<T: PgliteTransport>(
    store: &PgliteStore<T>,
    statement: &crate::Statement,
) -> StoreResult<Vec<serde_json::Map<String, Value>>> {
    store
        .transport()
        .query(statement)
        .await
        .map_err(|error| StoreError::Backend {
            backend: "pglite".to_owned(),
            message: error.to_string(),
        })
}

fn decode_records(rows: &[serde_json::Map<String, Value>]) -> StoreResult<Vec<GraphRecord>> {
    rows.iter()
        .map(graph_record_from_row)
        .collect::<Result<Vec<_>, crate::PgliteSqlError>>()
        .map_err(StoreError::from)
}

fn decode_matches(rows: &[serde_json::Map<String, Value>]) -> StoreResult<Vec<VectorMatch>> {
    rows.iter()
        .map(|row| {
            vector_match_from_row(row)
                .map(|(record, distance)| VectorMatch { record, distance })
                .map_err(StoreError::from)
        })
        .collect()
}

impl<T: PgliteTransport> GraphReadStore for PgliteStore<T> {
    async fn graph_record(&self, namespace: &str, id: &str) -> StoreResult<Option<GraphRecord>> {
        let statement = read_statement(
            &self.tables().schema,
            namespace,
            "gke_nodes",
            Some(&[id.to_owned()]),
            &MetadataFilter::default(),
            10,
        )?;
        let rows = query_rows(self, &statement).await?;
        let records: Vec<GraphRecord> = rows
            .iter()
            .map(graph_record_from_row)
            .collect::<Result<_, _>>()
            .map_err(|e| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: e.to_string(),
            })?;
        Ok(records.into_iter().next())
    }

    async fn graph_records(
        &self,
        namespace: &str,
        metadata: &MetadataFilter,
    ) -> StoreResult<Vec<GraphRecord>> {
        let statement = read_statement(
            &self.tables().schema,
            namespace,
            "gke_nodes",
            None,
            metadata,
            10_000,
        )?;
        let rows = query_rows(self, &statement).await?;
        decode_records(&rows)
    }

    async fn graph_records_of_kind(
        &self,
        namespace: &str,
        kind: GraphEntityKind,
        metadata: &MetadataFilter,
    ) -> StoreResult<Vec<GraphRecord>> {
        let statement = read_statement(
            &self.tables().schema,
            namespace,
            table_for(kind),
            None,
            metadata,
            10_000,
        )?;
        let rows = query_rows(self, &statement).await?;
        decode_records(&rows)
    }

    async fn vector_query(
        &self,
        namespace: &str,
        query: &VectorQuery,
    ) -> StoreResult<Vec<VectorMatch>> {
        self.vector_query_of_kind(namespace, GraphEntityKind::Node, query)
            .await
    }

    async fn vector_query_of_kind(
        &self,
        namespace: &str,
        kind: GraphEntityKind,
        query: &VectorQuery,
    ) -> StoreResult<Vec<VectorMatch>> {
        if query.limit == 0 {
            return Ok(Vec::new());
        }
        let embedding_dim = query.embedding.len();
        let vector_query = GraphProjectionVectorQuery {
            scope: scope_for(namespace),
            table: table_for(kind).to_owned(),
            query: query.clone(),
            embedding_dim,
        };
        let statement =
            graph_projection_vector_query_statement(&self.tables().schema, &vector_query, false)
                .map_err(|error| StoreError::Backend {
                    backend: "pglite".to_owned(),
                    message: error.to_string(),
                })?;
        let rows = query_rows(self, &statement).await?;
        decode_matches(&rows)
    }
}

impl<T: PgliteTransport> VectorCollectionStore for PgliteStore<T> {
    async fn upsert_vector_collection(
        &self,
        namespace: &str,
        collection: &str,
        records: Vec<GraphRecord>,
    ) -> StoreResult<()> {
        if records.len() > 10_000 {
            return Err(StoreError::Backend {
                backend: "pglite-vector-collection".to_owned(),
                message: "upsert batch exceeds the 10000-record limit".to_owned(),
            });
        }
        let table = crate::graph_table(&self.tables().schema, "gke_vector_collection_records")?;
        for record in &records {
            let embedding = record
                .embedding
                .as_deref()
                .ok_or_else(|| StoreError::Backend {
                    backend: "pglite-vector-collection".to_owned(),
                    message: "vector collection records require embeddings".to_owned(),
                })?;
            let mut metadata = record.metadata.clone();
            metadata.insert("namespace".to_owned(), Value::String(namespace.to_owned()));
            metadata.insert(
                "collection".to_owned(),
                Value::String(collection.to_owned()),
            );
            let metadata_json =
                serde_json::to_string(&metadata).map_err(|error| StoreError::Backend {
                    backend: "pglite-vector-collection".to_owned(),
                    message: format!("metadata is not serializable: {error}"),
                })?;
            let embedding_text = kogwistar_store_sql::graph::vector_literal(embedding);
            let statement = crate::Statement {
                sql: format!(
                    "INSERT INTO {table}(namespace, collection, id, document, metadata, embedding) \
                     VALUES ($1, $2, $3, $4, $5::TEXT::JSONB, $6) \
                     ON CONFLICT (namespace, collection, id) DO UPDATE SET \
                     document = EXCLUDED.document, metadata = EXCLUDED.metadata, \
                     embedding = EXCLUDED.embedding, updated_at = NOW()"
                ),
                params: vec![
                    Value::String(namespace.to_owned()),
                    Value::String(collection.to_owned()),
                    Value::String(record.id.clone()),
                    record
                        .document
                        .clone()
                        .map(Value::String)
                        .unwrap_or(Value::Null),
                    Value::String(metadata_json),
                    Value::String(embedding_text),
                ],
            };
            self.transport()
                .query(&statement)
                .await
                .map_err(|error| StoreError::Backend {
                    backend: "pglite-vector-collection".to_owned(),
                    message: error.to_string(),
                })?;
        }
        Ok(())
    }

    async fn delete_vector_collection_records(
        &self,
        namespace: &str,
        collection: &str,
        ids: Vec<String>,
    ) -> StoreResult<()> {
        let table = crate::graph_table(&self.tables().schema, "gke_vector_collection_records")?;
        for id in &ids {
            let statement = crate::Statement {
                sql: format!(
                    "DELETE FROM {table} WHERE namespace = $1 AND collection = $2 AND id = $3"
                ),
                params: vec![
                    Value::String(namespace.to_owned()),
                    Value::String(collection.to_owned()),
                    Value::String(id.clone()),
                ],
            };
            self.transport()
                .query(&statement)
                .await
                .map_err(|error| StoreError::Backend {
                    backend: "pglite-vector-collection".to_owned(),
                    message: error.to_string(),
                })?;
        }
        Ok(())
    }

    async fn query_vector_collection(
        &self,
        namespace: &str,
        collection: &str,
        query: &VectorQuery,
    ) -> StoreResult<Vec<VectorMatch>> {
        if query.limit == 0 {
            return Ok(Vec::new());
        }
        let table = crate::graph_table(&self.tables().schema, "gke_vector_collection_records")?;
        let embedding_text = kogwistar_store_sql::graph::vector_literal(&query.embedding);
        // Without pgvector the vector query degrades to id-ordered results with
        // zero distance, matching the Rust PGlite graph projection behaviour.
        let statement = crate::Statement {
            sql: format!(
                "SELECT id, document, metadata::TEXT, embedding::TEXT, \
                 0.0::DOUBLE PRECISION AS distance \
                 FROM {table} WHERE namespace = $1 AND collection = $2 \
                 ORDER BY id ASC LIMIT $3"
            ),
            params: vec![
                Value::String(namespace.to_owned()),
                Value::String(collection.to_owned()),
                Value::Number(serde_json::Number::from(query.limit)),
            ],
        };
        let _ = embedding_text;
        let rows =
            self.transport()
                .query(&statement)
                .await
                .map_err(|error| StoreError::Backend {
                    backend: "pglite-vector-collection".to_owned(),
                    message: error.to_string(),
                })?;
        rows.iter()
            .map(|row| {
                let record =
                    crate::graph_record_from_row(row).map_err(|error| StoreError::Backend {
                        backend: "pglite-vector-collection".to_owned(),
                        message: error.to_string(),
                    })?;
                let distance = row.get("distance").and_then(Value::as_f64).unwrap_or(0.0);
                Ok(VectorMatch { record, distance })
            })
            .collect()
    }
}

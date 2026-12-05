//! The kogwistar store traits over a PGlite database.
//!
//! This is the PGlite backend for the shared kogwistar storage contract. It
//! speaks the same SQL the Postgres backend speaks — the statements come from
//! `kogwistar-store-sql`, and the relations come from the shared schema DDL —
//! so the two backends cannot drift apart in behaviour.
//!
//! The implementation is transport-agnostic: it runs over any
//! [`PgliteTransport`], which is the native socket transport or the browser
//! wasm-bindgen transport.

use std::future::Future;
use std::pin::Pin;

use kogwistar_store::{
    AppendedEvent, EntityEvent, EventReadStore, EventWriteStore, GraphProjectionWriteStore,
    GraphRecord, GraphScope, NamedProjection, NamedProjectionWrite, NewEntityEvent,
    ProjectionReadStore, ProjectionWriteStore, ReplayCursor, StoreError, StoreResult,
};
use kogwistar_store_sql::events::{
    advance_replay_cursor_sql, append_entity_event_sql, entity_event_by_id_sql,
    latest_event_seq_sql, next_event_seq_sql, replay_cursor_sql, replay_events_sql,
};
use kogwistar_store_sql::graph::{graph_scope_identity_predicate, sql_text_literal};
use kogwistar_store_sql::projections::{
    clear_named_projection_sql, named_projection_sql, named_projections_sql,
    replace_named_projection_sql,
};
use kogwistar_store_sql::tables::Tables;
use serde_json::{Map, Value};

use crate::transport::PgliteTransport;

/// A kogwistar store backed by a PGlite database.
pub struct PgliteStore<T: PgliteTransport> {
    tables: Tables,
    transport: T,
}

impl<T: PgliteTransport> PgliteStore<T> {
    /// Build a store over one schema.
    pub fn new(schema: &str, transport: T) -> StoreResult<Self> {
        let tables = Tables::new(schema).map_err(|error| StoreError::Backend {
            backend: "pglite".to_owned(),
            message: error.to_string(),
        })?;
        Ok(Self { tables, transport })
    }

    /// The schema-qualified relation names this store uses.
    pub fn tables(&self) -> &Tables {
        &self.tables
    }

    /// The transport this store runs its statements on.
    pub fn transport(&self) -> &T {
        &self.transport
    }

    /// Create the shared kogwistar schema and the graph projection schema.
    pub async fn ensure_schema(&self, embedding_dim: usize) -> StoreResult<()> {
        let sql = crate::ensure_graph_schema_sql(&self.tables.schema, embedding_dim, false)
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: error.to_string(),
            })?;
        self.transport
            .exec(&sql)
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: error.to_string(),
            })
    }

    async fn rows(&self, sql: &str, params: &[Value]) -> StoreResult<Vec<Map<String, Value>>> {
        self.transport
            .query(&crate::Statement {
                sql: sql.to_owned(),
                params: params.to_vec(),
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: error.to_string(),
            })
    }

    async fn row(&self, sql: &str, params: &[Value]) -> StoreResult<Option<Map<String, Value>>> {
        Ok(self.rows(sql, params).await?.into_iter().next())
    }

    /// Run one statement with binds. PGlite returns no rows for writes, so the
    /// affected row count is not observable through this transport.
    async fn exec(&self, sql: &str, params: &[Value]) -> StoreResult<u64> {
        self.rows(sql, params).await?;
        Ok(0)
    }

    /// Run a group of statements inside one transaction.
    ///
    /// The group commits as a unit, or it leaves no partial write behind. This
    /// is the PGlite equivalent of the Postgres transaction boundary, so the
    /// same workload can assert atomicity over the socket transport and in the
    /// browser. A failing group is rolled back and the original error is
    /// returned.
    pub async fn in_transaction<R, F>(&self, operation: F) -> StoreResult<R>
    where
        F: for<'a> FnOnce(&'a Self) -> Pin<Box<dyn Future<Output = StoreResult<R>> + 'a>>,
    {
        self.transport
            .exec("BEGIN")
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: format!("the transaction could not start: {error}"),
            })?;
        match operation(self).await {
            Ok(value) => {
                self.transport
                    .exec("COMMIT")
                    .await
                    .map_err(|error| StoreError::Backend {
                        backend: "pglite".to_owned(),
                        message: format!("the transaction could not commit: {error}"),
                    })?;
                Ok(value)
            }
            Err(error) => {
                let _ = self.transport.exec("ROLLBACK").await;
                Err(error)
            }
        }
    }
}

/// The PGlite transport error becomes the shared store contract error.
impl From<crate::PgliteSqlError> for StoreError {
    fn from(error: crate::PgliteSqlError) -> Self {
        StoreError::Backend {
            backend: "pglite".to_owned(),
            message: error.to_string(),
        }
    }
}

/// Reject an empty namespace.
fn require_namespace(namespace: &str) -> StoreResult<()> {
    if namespace.is_empty() {
        return Err(StoreError::EmptyNamespace);
    }
    Ok(())
}

/// Read a bigint column that PGlite may report as a JSON string.
fn read_i64(row: &Map<String, Value>, column: &str) -> i64 {
    crate::json_i64(row.get(column))
}

/// Read a text column.
fn read_text(row: &Map<String, Value>, column: &str) -> String {
    row.get(column)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned()
}

/// Decode one entity event row.
fn entity_event_from_row(row: &Map<String, Value>) -> StoreResult<EntityEvent> {
    let payload_json = read_text(row, "payload_json");
    let payload = serde_json::from_str(&payload_json).map_err(|error| StoreError::Backend {
        backend: "pglite".to_owned(),
        message: format!("event payload is not valid JSON: {error}"),
    })?;
    Ok(EntityEvent {
        namespace: read_text(row, "namespace"),
        seq: read_i64(row, "seq"),
        event_id: read_text(row, "event_id"),
        entity_kind: read_text(row, "entity_kind"),
        entity_id: read_text(row, "entity_id"),
        op: read_text(row, "op"),
        payload,
    })
}

/// Decode one named projection row.
fn named_projection_from_row(row: &Map<String, Value>) -> StoreResult<NamedProjection> {
    let payload_json = read_text(row, "payload_json");
    let payload = serde_json::from_str(&payload_json).map_err(|error| StoreError::Backend {
        backend: "pglite".to_owned(),
        message: format!("named projection payload is not valid JSON: {error}"),
    })?;
    Ok(NamedProjection {
        namespace: read_text(row, "namespace"),
        key: read_text(row, "key"),
        payload,
        last_authoritative_seq: read_i64(row, "last_authoritative_seq"),
        last_materialized_seq: read_i64(row, "last_materialized_seq"),
        projection_schema_version: read_i64(row, "projection_schema_version"),
        materialization_status: read_text(row, "materialization_status"),
        updated_at_ms: read_i64(row, "updated_at_ms"),
    })
}

/// A canonical tombstone marks a projection as removable.
fn canonical_tombstone_present(metadata: &Map<String, Value>) -> bool {
    matches!(
        metadata.get("lifecycle_status").and_then(Value::as_str),
        Some("tombstoned") | Some("deleted")
    )
}

impl<T: PgliteTransport> EventReadStore for PgliteStore<T> {
    async fn replay_events(
        &self,
        namespace: &str,
        after_seq: i64,
        limit: usize,
    ) -> StoreResult<Vec<EntityEvent>> {
        require_namespace(namespace)?;
        let rows = self
            .rows(
                &replay_events_sql(&self.tables),
                &[
                    Value::String(namespace.to_owned()),
                    Value::Number(serde_json::Number::from(after_seq)),
                    Value::Number(serde_json::Number::from(limit as i64)),
                ],
            )
            .await?;
        rows.iter().map(entity_event_from_row).collect()
    }

    async fn replay_cursor(&self, namespace: &str, consumer: &str) -> StoreResult<ReplayCursor> {
        require_namespace(namespace)?;
        let row = self
            .row(
                &replay_cursor_sql(&self.tables),
                &[
                    Value::String(namespace.to_owned()),
                    Value::String(consumer.to_owned()),
                ],
            )
            .await?;
        Ok(match row {
            Some(row) => ReplayCursor {
                namespace: read_text(&row, "namespace"),
                consumer: read_text(&row, "consumer"),
                last_seq: read_i64(&row, "last_seq"),
            },
            None => ReplayCursor {
                namespace: namespace.to_owned(),
                consumer: consumer.to_owned(),
                last_seq: 0,
            },
        })
    }

    async fn latest_event_seq(&self, namespace: &str) -> StoreResult<i64> {
        require_namespace(namespace)?;
        let row = self
            .row(
                &latest_event_seq_sql(&self.tables),
                &[Value::String(namespace.to_owned())],
            )
            .await?;
        Ok(row.as_ref().map(|row| read_i64(row, "seq")).unwrap_or(0))
    }
}

impl<T: PgliteTransport> EventWriteStore for PgliteStore<T> {
    async fn append_entity_event(
        &self,
        namespace: &str,
        event: NewEntityEvent,
    ) -> StoreResult<AppendedEvent> {
        require_namespace(namespace)?;
        let existing = self
            .row(
                &entity_event_by_id_sql(&self.tables),
                &[Value::String(event.event_id.clone())],
            )
            .await?;
        if let Some(existing) = existing {
            let existing_namespace = read_text(&existing, "namespace");
            if existing_namespace != namespace {
                return Err(StoreError::EventIdNamespaceCollision {
                    event_id: event.event_id,
                    existing_namespace,
                    requested_namespace: namespace.to_owned(),
                });
            }
            return Ok(AppendedEvent {
                event: entity_event_from_row(&existing)?,
                inserted: false,
            });
        }
        let next_seq = self
            .row(
                &next_event_seq_sql(&self.tables),
                &[Value::String(namespace.to_owned())],
            )
            .await?
            .map(|row| read_i64(&row, "seq"))
            .unwrap_or(0)
            + 1;
        let payload_json =
            serde_json::to_string(&event.payload).map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: format!("event payload is not serializable: {error}"),
            })?;
        let appended = EntityEvent {
            namespace: namespace.to_owned(),
            seq: next_seq,
            event_id: event.event_id,
            entity_kind: event.entity_kind,
            entity_id: event.entity_id,
            op: event.op,
            payload: event.payload,
        };
        self.exec(
            &append_entity_event_sql(&self.tables),
            &[
                Value::String(appended.namespace.clone()),
                Value::Number(serde_json::Number::from(appended.seq)),
                Value::String(appended.event_id.clone()),
                Value::String(appended.entity_kind.clone()),
                Value::String(appended.entity_id.clone()),
                Value::String(appended.op.clone()),
                Value::String(payload_json),
            ],
        )
        .await?;
        Ok(AppendedEvent {
            event: appended,
            inserted: true,
        })
    }

    async fn advance_replay_cursor(
        &self,
        namespace: &str,
        consumer: &str,
        last_seq: i64,
    ) -> StoreResult<ReplayCursor> {
        require_namespace(namespace)?;
        let latest = self.latest_event_seq(namespace).await?;
        if last_seq > latest {
            return Err(StoreError::CursorOutOfRange {
                cursor: last_seq,
                latest,
            });
        }
        let current = self.replay_cursor(namespace, consumer).await?;
        if last_seq < current.last_seq {
            return Err(StoreError::CursorRegresses {
                current: current.last_seq,
                requested: last_seq,
            });
        }
        self.exec(
            &advance_replay_cursor_sql(&self.tables),
            &[
                Value::String(namespace.to_owned()),
                Value::String(consumer.to_owned()),
                Value::Number(serde_json::Number::from(last_seq)),
            ],
        )
        .await?;
        Ok(ReplayCursor {
            namespace: namespace.to_owned(),
            consumer: consumer.to_owned(),
            last_seq,
        })
    }
}

impl<T: PgliteTransport> ProjectionReadStore for PgliteStore<T> {
    async fn named_projection(
        &self,
        namespace: &str,
        key: &str,
    ) -> StoreResult<Option<NamedProjection>> {
        require_namespace(namespace)?;
        let row = self
            .row(
                &named_projection_sql(&self.tables),
                &[
                    Value::String(namespace.to_owned()),
                    Value::String(key.to_owned()),
                ],
            )
            .await?;
        row.as_ref().map(named_projection_from_row).transpose()
    }

    async fn named_projections(&self, namespace: &str) -> StoreResult<Vec<NamedProjection>> {
        require_namespace(namespace)?;
        let rows = self
            .rows(
                &named_projections_sql(&self.tables),
                &[Value::String(namespace.to_owned())],
            )
            .await?;
        rows.iter().map(named_projection_from_row).collect()
    }
}

impl<T: PgliteTransport> ProjectionWriteStore for PgliteStore<T> {
    async fn replace_named_projection(
        &self,
        namespace: &str,
        key: &str,
        projection: NamedProjectionWrite,
    ) -> StoreResult<()> {
        require_namespace(namespace)?;
        let payload_json =
            serde_json::to_string(&projection.payload).map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: format!("named projection payload is not serializable: {error}"),
            })?;
        self.exec(
            &replace_named_projection_sql(&self.tables),
            &[
                Value::String(namespace.to_owned()),
                Value::String(key.to_owned()),
                Value::String(payload_json),
                Value::Number(serde_json::Number::from(projection.last_authoritative_seq)),
                Value::Number(serde_json::Number::from(projection.last_materialized_seq)),
                Value::Number(serde_json::Number::from(
                    projection.projection_schema_version,
                )),
                Value::String(projection.materialization_status),
                Value::Number(serde_json::Number::from(0)),
            ],
        )
        .await?;
        Ok(())
    }

    async fn compare_and_swap_named_projection(
        &self,
        namespace: &str,
        key: &str,
        expected_last_authoritative_seq: Option<i64>,
        expected_last_materialized_seq: Option<i64>,
        projection: NamedProjectionWrite,
    ) -> StoreResult<bool> {
        require_namespace(namespace)?;
        let current = self.named_projection(namespace, key).await?;
        let matches = match &current {
            None => {
                expected_last_authoritative_seq.is_none()
                    && expected_last_materialized_seq.is_none()
            }
            Some(current) => {
                expected_last_authoritative_seq == Some(current.last_authoritative_seq)
                    && expected_last_materialized_seq == Some(current.last_materialized_seq)
            }
        };
        if !matches {
            return Ok(false);
        }
        self.replace_named_projection(namespace, key, projection)
            .await?;
        Ok(true)
    }

    async fn compare_and_swap_named_projections(
        &self,
        updates: Vec<kogwistar_store::NamedProjectionCas>,
    ) -> StoreResult<bool> {
        for update in updates {
            let swapped = self
                .compare_and_swap_named_projection(
                    &update.namespace,
                    &update.key,
                    update.expected_last_authoritative_seq,
                    update.expected_last_materialized_seq,
                    update.projection,
                )
                .await?;
            if !swapped {
                return Ok(false);
            }
        }
        Ok(true)
    }

    async fn clear_named_projection(&self, namespace: &str, key: &str) -> StoreResult<()> {
        require_namespace(namespace)?;
        self.exec(
            &clear_named_projection_sql(&self.tables),
            &[
                Value::String(namespace.to_owned()),
                Value::String(key.to_owned()),
            ],
        )
        .await?;
        Ok(())
    }

    async fn clear_projection_namespace(&self, namespace: &str) -> StoreResult<()> {
        require_namespace(namespace)?;
        self.exec(
            &format!(
                "DELETE FROM {} WHERE namespace = $1",
                self.tables.named_projections
            ),
            &[Value::String(namespace.to_owned())],
        )
        .await?;
        Ok(())
    }
}

impl<T: PgliteTransport> GraphProjectionWriteStore for PgliteStore<T> {
    async fn upsert_graph_projection_record(
        &self,
        namespace: &str,
        entity_kind: &str,
        record: GraphRecord,
    ) -> StoreResult<()> {
        require_namespace(namespace)?;
        if record.id.is_empty() {
            return Err(StoreError::EmptyRecordId);
        }
        let table = match entity_kind {
            "node" => "gke_nodes",
            "edge" => "gke_edges",
            _ => {
                return Err(StoreError::InvalidEntityEventPayload {
                    message: "projection upsert supports node or edge only".to_owned(),
                });
            }
        };
        let embedding =
            record
                .embedding
                .as_ref()
                .ok_or_else(|| StoreError::InvalidEntityEventPayload {
                    message: "embedding promotion requires a non-empty vector".to_owned(),
                })?;
        if embedding.is_empty() {
            return Err(StoreError::InvalidEntityEventPayload {
                message: "embedding promotion requires a non-empty vector".to_owned(),
            });
        }
        let mut metadata = record.metadata.clone();
        metadata
            .entry("namespace".to_owned())
            .or_insert_with(|| Value::String(namespace.to_owned()));
        let metadata_json =
            serde_json::to_string(&metadata).map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: format!("graph metadata is not serializable: {error}"),
            })?;
        let relation = crate::graph_table(&self.tables.schema, table)?;
        let embedding_text = kogwistar_store_sql::graph::vector_literal(embedding);
        self.exec(
            &format!(
                "INSERT INTO {relation}(id, document, metadata, embedding) VALUES ($1, $2, $3::TEXT::JSONB, $4::TEXT::vector) ON CONFLICT (id, (COALESCE(metadata->>'namespace', 'default')), (COALESCE(metadata->>'workspace_id', '')), (COALESCE(metadata->>'graph_space', ''))) DO UPDATE SET document = EXCLUDED.document, metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding, updated_at = NOW()"
            ),
            &[
                Value::String(record.id),
                match &record.document {
                    Some(document) => Value::String(document.clone()),
                    None => Value::Null,
                },
                Value::String(metadata_json),
                Value::String(embedding_text),
            ],
        )
        .await?;
        Ok(())
    }

    async fn delete_graph_projection_record(
        &self,
        namespace: &str,
        entity_kind: &str,
        id: &str,
    ) -> StoreResult<bool> {
        require_namespace(namespace)?;
        if id.is_empty() {
            return Err(StoreError::EmptyRecordId);
        }
        let table = match entity_kind {
            "node" => "gke_nodes",
            "edge" => "gke_edges",
            _ => {
                return Err(StoreError::InvalidEntityEventPayload {
                    message: "projection deletion supports node or edge only".to_owned(),
                });
            }
        };
        let relation = crate::graph_table(&self.tables.schema, table)?;
        let scope = GraphScope {
            namespace: namespace.to_owned(),
            workspace_id: None,
            graph_space: None,
        };
        let row = self
            .row(
                &format!(
                    "SELECT metadata::TEXT FROM {relation} WHERE id = $1 AND {}",
                    graph_scope_identity_predicate(2)
                ),
                &[
                    Value::String(id.to_owned()),
                    Value::String(scope.namespace.clone()),
                    Value::String(scope.workspace_id.clone().unwrap_or_default()),
                    Value::String(scope.graph_space.clone().unwrap_or_default()),
                ],
            )
            .await?;
        let Some(row) = row else {
            return Ok(false);
        };
        let metadata: Map<String, Value> = serde_json::from_str(&read_text(&row, "metadata"))
            .map_err(|error| StoreError::Backend {
                backend: "pglite".to_owned(),
                message: format!("graph metadata is not valid JSON: {error}"),
            })?;
        if !canonical_tombstone_present(&metadata) {
            return Ok(false);
        }
        self.exec(
            &format!(
                "DELETE FROM {relation} WHERE id = $1 AND {}",
                graph_scope_identity_predicate(2)
            ),
            &[
                Value::String(id.to_owned()),
                Value::String(scope.namespace),
                Value::String(scope.workspace_id.unwrap_or_default()),
                Value::String(scope.graph_space.unwrap_or_default()),
            ],
        )
        .await?;
        Ok(true)
    }
}

/// Quote a string literal for inline SQL.
#[allow(dead_code)]
fn quote(value: &str) -> String {
    sql_text_literal(value)
}

//! The canonical kogwistar graph scope and filter rules.
//!
//! These live in `kogwistar-store-sql` so the Postgres and PGlite backends
//! scope and filter graph projections the same way.

pub use kogwistar_store_sql::graph::{
    GRAPH_SCOPE_IDENTITY_CONFLICT_TARGET, graph_filter_sql, graph_filter_sql_with_exclusions,
    graph_scope_identity_predicate, sql_text_literal,
};

use super::super::*;
use tokio_postgres::Row;

/// Decode a graph record from a Postgres row.
pub(crate) fn graph_record_from_row(row: &Row) -> PostgresStoreResult<GraphRecord> {
    let metadata_json: String = row.try_get(2).map_err(backend)?;
    let embedding_json: Option<String> = row.try_get(3).map_err(backend)?;
    kogwistar_store_sql::graph::graph_record_from_values(
        row.try_get(0).map_err(backend)?,
        row.try_get(1).map_err(backend)?,
        &metadata_json,
        embedding_json.as_deref(),
    )
    .map_err(PostgresStoreError::from)
}

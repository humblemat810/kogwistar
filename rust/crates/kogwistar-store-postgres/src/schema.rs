//! The canonical kogwistar SQL contract lives in `kogwistar-store-sql`.
//!
//! This module keeps the Postgres backend's public surface while the shared
//! crate owns the statement text, so the Postgres and PGlite backends cannot
//! drift apart in semantics.

use super::*;

pub use kogwistar_store_sql::{qualified, schema::schema_sql};

/// Strict ASCII PostgreSQL identifier validation, then always quote it.
pub fn quote_identifier(identifier: &str) -> PostgresStoreResult<String> {
    kogwistar_store_sql::quote_identifier(identifier).map_err(PostgresStoreError::from)
}

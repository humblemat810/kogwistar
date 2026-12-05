//! The transport that carries the shared kogwistar SQL to a PGlite database.
//!
//! The same workload code runs over the native socket transport and over the
//! browser wasm-bindgen transport, so the browser and the native paths prove
//! the same behaviour.

use crate::{PgliteSqlError, Statement};
use serde_json::{Map, Value};
use std::future::Future;

#[cfg(feature = "native")]
pub mod tcp;

/// A transport that can run kogwistar SQL against a PGlite database.
pub trait PgliteTransport: Send + Sync {
    /// Run one statement and return its rows.
    fn query(
        &self,
        statement: &Statement,
    ) -> impl Future<Output = Result<Vec<Map<String, Value>>, PgliteSqlError>> + Send;

    /// Run one or more statements without returning rows.
    fn exec(&self, sql: &str) -> impl Future<Output = Result<(), PgliteSqlError>> + Send;
}

/// Decode the rows of a statement into JSON objects.
///
/// The browser receives plain JavaScript objects, so both transports decode to
/// the same JSON shape and the workload assertions are identical.
pub fn rows_to_maps(rows: Vec<Map<String, Value>>) -> Vec<Map<String, Value>> {
    rows
}

/// Read one string column from a row.
pub fn row_string(row: &Map<String, Value>, column: &str) -> Option<String> {
    row.get(column).and_then(Value::as_str).map(str::to_owned)
}

/// Read one integer column from a row.
pub fn row_i64(row: &Map<String, Value>, column: &str) -> Option<i64> {
    row.get(column).and_then(Value::as_i64)
}

//! The canonical kogwistar named-projection statements.
//!
//! Named projections hold the durable reducer state that the engine's
//! projection workers advance. The Postgres backend owns the equivalent
//! statements inside its store; the differential parity test asserts the two
//! agree.

use crate::tables::Tables;

/// The statement that reads one named projection.
pub fn named_projection_sql(tables: &Tables) -> String {
    format!(
        "SELECT namespace, key, payload_json, last_authoritative_seq, last_materialized_seq, projection_schema_version, materialization_status, updated_at_ms FROM {} WHERE namespace = $1 AND key = $2",
        tables.named_projections
    )
}

/// The statement that lists named projections for a namespace.
pub fn named_projections_sql(tables: &Tables) -> String {
    format!(
        "SELECT namespace, key, payload_json, last_authoritative_seq, last_materialized_seq, projection_schema_version, materialization_status, updated_at_ms FROM {} WHERE namespace = $1 ORDER BY key ASC",
        tables.named_projections
    )
}

/// The statement that replaces one named projection.
pub fn replace_named_projection_sql(tables: &Tables) -> String {
    format!(
        "INSERT INTO {}(namespace, key, payload_json, last_authoritative_seq, last_materialized_seq, projection_schema_version, materialization_status, updated_at_ms) VALUES ($1, $2, $3, $4::TEXT::BIGINT, $5::TEXT::BIGINT, $6::TEXT::BIGINT, $7, $8::TEXT::BIGINT) ON CONFLICT (namespace, key) DO UPDATE SET payload_json = EXCLUDED.payload_json, last_authoritative_seq = EXCLUDED.last_authoritative_seq, last_materialized_seq = EXCLUDED.last_materialized_seq, projection_schema_version = EXCLUDED.projection_schema_version, materialization_status = EXCLUDED.materialization_status, updated_at_ms = EXCLUDED.updated_at_ms",
        tables.named_projections
    )
}

/// The statement that clears one named projection.
pub fn clear_named_projection_sql(tables: &Tables) -> String {
    format!(
        "DELETE FROM {} WHERE namespace = $1 AND key = $2",
        tables.named_projections
    )
}

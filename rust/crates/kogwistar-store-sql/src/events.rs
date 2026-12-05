//! The canonical kogwistar event-store statements.
//!
//! These are the statements the PGlite backend issues for the append-only
//! event log. The Postgres backend owns the equivalent statements inside its
//! store; the differential parity test asserts the two agree.

use crate::tables::Tables;

/// The statement that reads the next namespace-local event sequence.
pub fn next_event_seq_sql(tables: &Tables) -> String {
    format!(
        "SELECT COALESCE(MAX(seq), 0) AS seq FROM {} WHERE namespace = $1",
        tables.entity_events
    )
}

/// The statement that appends one entity event.
pub fn append_entity_event_sql(tables: &Tables) -> String {
    format!(
        "INSERT INTO {}(namespace, seq, event_id, entity_kind, entity_id, op, payload_json) VALUES ($1, $2::TEXT::BIGINT, $3, $4, $5, $6, $7)",
        tables.entity_events
    )
}

/// The statement that reads events after a sequence, ascending.
pub fn replay_events_sql(tables: &Tables) -> String {
    format!(
        "SELECT namespace, seq, event_id, entity_kind, entity_id, op, payload_json FROM {} WHERE namespace = $1 AND seq > $2::TEXT::BIGINT ORDER BY seq ASC LIMIT $3::TEXT::BIGINT",
        tables.entity_events
    )
}

/// The statement that reads the event row for one event id.
pub fn entity_event_by_id_sql(tables: &Tables) -> String {
    format!(
        "SELECT namespace, seq, event_id, entity_kind, entity_id, op, payload_json FROM {} WHERE event_id = $1",
        tables.entity_events
    )
}

/// The statement that reads the latest event sequence for a namespace.
pub fn latest_event_seq_sql(tables: &Tables) -> String {
    format!(
        "SELECT COALESCE(MAX(seq), 0) AS seq FROM {} WHERE namespace = $1",
        tables.entity_events
    )
}

/// The statement that reads one replay cursor.
pub fn replay_cursor_sql(tables: &Tables) -> String {
    format!(
        "SELECT namespace, consumer, last_seq FROM {} WHERE namespace = $1 AND consumer = $2",
        tables.replay_cursors
    )
}

/// The statement that advances one replay cursor.
pub fn advance_replay_cursor_sql(tables: &Tables) -> String {
    format!(
        "INSERT INTO {}(namespace, consumer, last_seq, updated_at) VALUES ($1, $2, $3::TEXT::BIGINT, NOW()) ON CONFLICT (namespace, consumer) DO UPDATE SET last_seq = EXCLUDED.last_seq, updated_at = NOW()",
        tables.replay_cursors
    )
}

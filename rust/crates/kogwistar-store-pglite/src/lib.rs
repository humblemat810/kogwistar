//! The PGlite-backed graph store contract.
//!
//! PGlite is Postgres compiled to WebAssembly, so this crate speaks the same
//! SQL as the Postgres backend. The statement text, scope filters, identifier
//! rules and row decoding all come from `kogwistar-store-sql`, which is the
//! single source of truth shared with `kogwistar-store-postgres`. The browser
//! and the native Postgres path therefore cannot drift apart in semantics.

use kogwistar_store::{
    DistanceMetric, GraphProjectionRead, GraphProjectionVectorQuery, GraphRecord, GraphScope,
    MetadataFilter, NewEntityEvent,
};
use kogwistar_store_sql::graph::{
    graph_filter_sql, graph_scope_pairs, sql_text_literal, vector_literal,
};
use kogwistar_store_sql::graph_schema::{graph_schema_sql, graph_scope_identity_index_sql};
use kogwistar_store_sql::schema::schema_sql;
use kogwistar_store_sql::tables::Tables;
use kogwistar_store_sql::{GraphTableNames, qualified};
use serde_json::{Map, Value};
use std::collections::BTreeSet;

pub mod auth;
pub mod graph_mutation;
pub mod graph_read;
pub mod graph_write;
pub mod queue;
pub mod runtime;
pub mod store;
pub mod transport;
pub mod workflow_graph;
pub mod workload;

/// The shared graph projection relations.
pub const GRAPH_TABLES: [&str; 4] = ["gke_nodes", "gke_edges", "gke_documents", "gke_domains"];

/// The auxiliary graph projection relations.
pub const GRAPH_AUX_TABLES: [&str; 4] = [
    "gke_edge_endpoints",
    "gke_node_docs",
    "gke_node_refs",
    "gke_edge_refs",
];

/// The node index vector collection table.
pub const NODE_INDEX_TABLE: &str = "gke_node_index";

/// A SQL statement plus its bind parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct Statement {
    /// The statement text, using PostgreSQL `$n` placeholders.
    pub sql: String,
    /// The bind parameters, in placeholder order.
    pub params: Vec<Value>,
}

/// Errors raised while building PGlite statements.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum PgliteSqlError {
    /// The requested graph table is not part of the kogwistar graph schema.
    #[error("unsupported graph table: {0}")]
    UnsupportedTable(String),
    /// The identifier cannot be safely quoted.
    #[error("invalid identifier: {0}")]
    InvalidIdentifier(String),
    /// The query vector length differs from the declared embedding dimension.
    #[error("vector dimension mismatch: expected {expected}, got {actual}")]
    VectorDimensionMismatch {
        /// The declared embedding dimension.
        expected: usize,
        /// The supplied vector length.
        actual: usize,
    },
    /// The vector contains a NaN or infinite component.
    #[error("vector contains a non-finite component")]
    NonFiniteVector,
    /// The graph embedding dimension must be positive.
    #[error("graph embedding dimension must be positive")]
    ZeroEmbeddingDimension,
    /// A returned row could not be interpreted.
    #[error("failed to read row: {0}")]
    Row(String),
    /// The shared SQL contract rejected the request.
    #[error("shared SQL contract rejected the request: {0}")]
    Contract(String),
}

/// Resolve a graph table name, rejecting tables outside the kogwistar schema.
pub fn graph_table(schema: &str, table: &str) -> Result<String, PgliteSqlError> {
    if !GRAPH_TABLES.contains(&table)
        && !GRAPH_AUX_TABLES.contains(&table)
        && table != NODE_INDEX_TABLE
    {
        return Err(PgliteSqlError::UnsupportedTable(table.to_owned()));
    }
    let tables = Tables::new(schema)
        .map_err(|error| PgliteSqlError::InvalidIdentifier(error.to_string()))?;
    qualified(&tables.quoted_schema, table)
        .map_err(|error| PgliteSqlError::InvalidIdentifier(error.to_string()))
}

/// The scope metadata kogwistar stores beside every graph projection.
pub fn graph_metadata(scope: &GraphScope) -> Map<String, Value> {
    graph_scope_pairs(scope)
        .unwrap_or_default()
        .into_iter()
        .collect()
}

/// Build the kogwistar schema and graph projection DDL.
///
/// This is the same statement the Postgres backend runs: the shared meta-store
/// schema, the shared graph projection schema, and the shared scoped identity
/// indexes.
pub fn ensure_graph_schema_sql(
    schema: &str,
    embedding_dim: usize,
    use_pgvector: bool,
) -> Result<String, PgliteSqlError> {
    if embedding_dim == 0 {
        return Err(PgliteSqlError::ZeroEmbeddingDimension);
    }
    let tables =
        Tables::new(schema).map_err(|error| PgliteSqlError::Contract(error.to_string()))?;
    let plan = graph_schema_sql(
        &tables,
        embedding_dim,
        GraphTableNames::default(),
        NODE_INDEX_TABLE,
        use_pgvector,
    )
    .map_err(|error| PgliteSqlError::Contract(error.to_string()))?;
    let mut sql = schema_sql(&tables);
    sql.push(' ');
    sql.push_str(&plan.sql);
    for (index, relation) in plan.scoped_relations.iter().enumerate() {
        sql.push(' ');
        sql.push_str(
            &graph_scope_identity_index_sql(relation, index)
                .map_err(|error| PgliteSqlError::Contract(error.to_string()))?,
        );
    }
    Ok(sql)
}

/// Build the append-only entity event statement.
pub fn append_entity_event_statement(
    schema: &str,
    namespace: &str,
    event: &NewEntityEvent,
    next_seq: i64,
) -> Result<Statement, PgliteSqlError> {
    let tables = Tables::new(schema)
        .map_err(|error| PgliteSqlError::InvalidIdentifier(error.to_string()))?;
    let relation = qualified(&tables.quoted_schema, "entity_events")
        .map_err(|error| PgliteSqlError::InvalidIdentifier(error.to_string()))?;
    let payload_json = serde_json::to_string(&event.payload)
        .map_err(|error| PgliteSqlError::Row(error.to_string()))?;
    Ok(Statement {
        sql: format!(
            "INSERT INTO {relation}(namespace, seq, event_id, entity_kind, entity_id, op, payload_json) VALUES ($1, $2::TEXT::BIGINT, $3, $4, $5, $6, $7)"
        ),
        params: vec![
            Value::String(namespace.to_owned()),
            Value::Number(serde_json::Number::from(next_seq)),
            Value::String(event.event_id.clone()),
            Value::String(event.entity_kind.clone()),
            Value::String(event.entity_id.clone()),
            Value::String(event.op.clone()),
            Value::String(payload_json),
        ],
    })
}

/// Build the statement that reads the next event sequence for a namespace.
///
/// The event store allocates namespace-local sequences, so a repeated append
/// must read the current maximum rather than reuse a fixed number.
pub fn latest_event_seq_statement(
    schema: &str,
    namespace: &str,
) -> Result<Statement, PgliteSqlError> {
    let tables = Tables::new(schema)
        .map_err(|error| PgliteSqlError::InvalidIdentifier(error.to_string()))?;
    let relation = qualified(&tables.quoted_schema, "entity_events")
        .map_err(|error| PgliteSqlError::InvalidIdentifier(error.to_string()))?;
    Ok(Statement {
        sql: format!("SELECT COALESCE(MAX(seq), 0) AS seq FROM {relation} WHERE namespace = $1"),
        params: vec![Value::String(namespace.to_owned())],
    })
}

/// Build the graph projection upsert statement.
pub fn upsert_graph_projection_statement(
    schema: &str,
    table: &str,
    record: &GraphRecord,
    embedding_dim: usize,
    use_pgvector: bool,
) -> Result<Statement, PgliteSqlError> {
    let relation = graph_table(schema, table)?;
    if let Some(embedding) = &record.embedding {
        if embedding.len() != embedding_dim {
            return Err(PgliteSqlError::VectorDimensionMismatch {
                expected: embedding_dim,
                actual: embedding.len(),
            });
        }
        if !embedding.iter().all(|value| value.is_finite()) {
            return Err(PgliteSqlError::NonFiniteVector);
        }
    }
    let metadata_json = serde_json::to_string(&record.metadata)
        .map_err(|error| PgliteSqlError::Row(error.to_string()))?;
    let embedding = record
        .embedding
        .as_deref()
        .map(vector_literal)
        .map(Value::String);
    let embedding_cast = if use_pgvector {
        "$4::TEXT::vector"
    } else {
        "$4"
    };
    Ok(Statement {
        sql: format!(
            "WITH missing AS ( \
                 INSERT INTO {relation}(id, document, metadata, embedding) \
                 SELECT $1::TEXT::VARCHAR, $2, $3::TEXT::JSONB, {embedding_cast} \
                 WHERE NOT EXISTS (SELECT 1 FROM {relation} WHERE id = $1::TEXT::VARCHAR) \
                 RETURNING id \
               ), updated AS ( \
                 UPDATE {relation} SET document = $2, metadata = $3::TEXT::JSONB, embedding = {embedding_cast}, updated_at = NOW() \
                 WHERE id = $1::TEXT::VARCHAR \
                 RETURNING id \
               ) \
               SELECT id FROM updated UNION ALL SELECT id FROM missing"
        ),
        params: vec![
            Value::String(record.id.clone()),
            match &record.document {
                Some(document) => Value::String(document.clone()),
                None => Value::Null,
            },
            Value::String(metadata_json),
            embedding.unwrap_or(Value::Null),
        ],
    })
}

/// Build the graph projection read statement.
pub fn graph_projection_records_statement(
    schema: &str,
    read: &GraphProjectionRead,
) -> Result<Statement, PgliteSqlError> {
    let relation = graph_table(schema, &read.table)?;
    let (filter_sql, values) = graph_filter_sql(&read.scope, &read.metadata, 1)
        .map_err(|error| PgliteSqlError::Contract(error.to_string()))?;
    let mut clauses = vec![filter_sql];
    let mut params: Vec<Value> = values.into_iter().map(Value::String).collect();
    if let Some(ids) = &read.ids {
        if ids.is_empty() {
            return Ok(Statement {
                sql: String::from("SELECT '' AS id WHERE false"),
                params: Vec::new(),
            });
        }
        let start = params.len() + 1;
        clauses.push(format!(
            "id IN ({})",
            (0..ids.len())
                .map(|index| format!("${}", start + index))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        params.extend(ids.iter().map(|id| Value::String(id.clone())));
    }
    let limit = i64::try_from(read.limit).unwrap_or(i64::MAX);
    params.push(Value::Number(serde_json::Number::from(limit)));
    Ok(Statement {
        sql: format!(
            "SELECT id, document, metadata::TEXT, embedding::TEXT FROM {relation} WHERE {} ORDER BY id ASC LIMIT ${}::TEXT::BIGINT",
            clauses.join(" AND "),
            params.len()
        ),
        params,
    })
}

/// Build the graph projection edge read statement.
pub fn graph_projection_edges_statement(
    schema: &str,
    scope: &GraphScope,
    table: &str,
    limit: usize,
) -> Result<Statement, PgliteSqlError> {
    let relation = graph_table(schema, table)?;
    let (filter_sql, values) = graph_filter_sql(scope, &MetadataFilter::default(), 1)
        .map_err(|error| PgliteSqlError::Contract(error.to_string()))?;
    let mut params: Vec<Value> = values.into_iter().map(Value::String).collect();
    let limit_value = i64::try_from(limit).unwrap_or(i64::MAX);
    params.push(Value::Number(serde_json::Number::from(limit_value)));
    Ok(Statement {
        sql: format!(
            "SELECT id, document, metadata::TEXT, embedding::TEXT FROM {relation} WHERE {filter_sql} ORDER BY id ASC LIMIT ${}::TEXT::BIGINT",
            params.len()
        ),
        params,
    })
}

/// Build the pgvector similarity query statement.
pub fn graph_projection_vector_query_statement(
    schema: &str,
    query: &GraphProjectionVectorQuery,
    use_pgvector: bool,
) -> Result<Statement, PgliteSqlError> {
    if query.query.embedding.len() != query.embedding_dim {
        return Err(PgliteSqlError::VectorDimensionMismatch {
            expected: query.embedding_dim,
            actual: query.query.embedding.len(),
        });
    }
    if !query.query.embedding.iter().all(|value| value.is_finite()) {
        return Err(PgliteSqlError::NonFiniteVector);
    }
    let relation = graph_table(schema, &query.table)?;
    let (filter_sql, values) = graph_filter_sql(&query.scope, &query.query.metadata, 1)
        .map_err(|error| PgliteSqlError::Contract(error.to_string()))?;
    let clauses = [filter_sql];
    let vector_literal_text = vector_literal(&query.query.embedding);
    let limit_index = params_start(&values);
    let limit = i64::try_from(query.query.limit).unwrap_or(i64::MAX);
    if use_pgvector {
        let operator = match query.query.metric {
            DistanceMetric::Cosine => "<=>",
            DistanceMetric::L2 => "<->",
            DistanceMetric::InnerProduct => "<#>",
        };
        let vector_sql = format!("{}::vector", sql_text_literal(&vector_literal_text));
        let mut params: Vec<Value> = values.into_iter().map(Value::String).collect();
        params.push(Value::Number(serde_json::Number::from(limit)));
        return Ok(Statement {
            sql: format!(
                "SELECT id, document, metadata::TEXT, embedding::TEXT, embedding {operator} {vector_sql} AS distance FROM {relation} WHERE embedding IS NOT NULL AND {} ORDER BY distance ASC, id ASC LIMIT ${limit_index}::TEXT::BIGINT",
                clauses.join(" AND ")
            ),
            params,
        });
    }
    // pgvector is unavailable (PGlite WASM): return candidates ordered by id
    // with distance 0.0 (degraded similarity ranking, no pgvector operators).
    let mut params: Vec<Value> = values.into_iter().map(Value::String).collect();
    params.push(Value::Number(serde_json::Number::from(limit)));
    Ok(Statement {
        sql: format!(
            "SELECT id, document, metadata::TEXT, embedding::TEXT, 0.0::DOUBLE PRECISION AS distance FROM {relation} WHERE embedding IS NOT NULL AND {} ORDER BY id ASC LIMIT ${limit_index}::TEXT::BIGINT",
            clauses.join(" AND ")
        ),
        params,
    })
}

/// Compute the 1-based placeholder index for the LIMIT parameter after the
/// scope filter values have been bound.
fn params_start(values: &[String]) -> usize {
    values.len() + 1
}

/// Build a statement that reports which of the given ids are visible in one scope.
///
/// The visible set spans every graph projection table, so edge and hyperedge
/// evidence is grounded exactly like node evidence.
pub fn visible_entity_ids_statement(
    schema: &str,
    scope: &GraphScope,
    tables: &[&str],
    ids: &[String],
) -> Result<Statement, PgliteSqlError> {
    let mut params: Vec<Value> = Vec::new();
    let mut parts: Vec<String> = Vec::new();
    for table in tables {
        let relation = graph_table(schema, table)?;
        let (filter_sql, scope_values) =
            graph_filter_sql(scope, &MetadataFilter::default(), params.len() + 1)
                .map_err(|error| PgliteSqlError::Contract(error.to_string()))?;
        params.extend(scope_values.into_iter().map(Value::String));
        let id_start = params.len() + 1;
        let id_placeholders = (0..ids.len())
            .map(|offset| format!("${}", id_start + offset))
            .collect::<Vec<_>>()
            .join(", ");
        params.extend(ids.iter().map(|id| Value::String(id.clone())));
        parts.push(format!(
            "SELECT id FROM {relation} WHERE {filter_sql} AND id IN ({id_placeholders})"
        ));
    }
    if parts.is_empty() {
        return Ok(Statement {
            sql: String::from("SELECT '' AS id WHERE false"),
            params: Vec::new(),
        });
    }
    Ok(Statement {
        sql: parts.join(" UNION "),
        params,
    })
}

/// Read a graph record from a returned row.
pub fn graph_record_from_row(row: &Map<String, Value>) -> Result<GraphRecord, PgliteSqlError> {
    let id = row
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| PgliteSqlError::Row("id column is missing".to_owned()))?;
    let metadata_json = row
        .get("metadata")
        .and_then(Value::as_str)
        .ok_or_else(|| PgliteSqlError::Row("metadata column is missing".to_owned()))?;
    kogwistar_store_sql::graph::graph_record_from_values(
        id,
        row.get("document").and_then(Value::as_str),
        metadata_json,
        row.get("embedding").and_then(Value::as_str),
    )
    .map_err(|error| PgliteSqlError::Row(error.to_string()))
}

/// Read a ranked vector match from a returned row.
pub fn vector_match_from_row(
    row: &Map<String, Value>,
) -> Result<(GraphRecord, f64), PgliteSqlError> {
    let record = graph_record_from_row(row)?;
    let distance = row
        .get("distance")
        .and_then(Value::as_f64)
        .ok_or_else(|| PgliteSqlError::Row("distance column is missing".to_owned()))?;
    Ok((record, distance))
}

/// Validate a grounded proposal against the visible entity ids.
///
/// This mirrors the kogwistar edit-proposal contract: every cited target must
/// be visible, grounding evidence is required unless the proposal is a
/// no-change, and every cited evidence id must be visible.
pub fn grounded_proposal_validation(
    proposal: &Map<String, Value>,
    visible_ids: &BTreeSet<String>,
) -> Map<String, Value> {
    let target_ids = string_ids(proposal.get("target_ids"));
    let evidence_ids = string_ids(proposal.get("evidence_ids"));
    let operation = proposal
        .get("operation")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let missing_targets = target_ids
        .iter()
        .filter(|id| !visible_ids.contains(*id))
        .cloned()
        .collect::<Vec<_>>();
    if !missing_targets.is_empty() {
        return rejected_grounding("target_not_in_scoped_lens", &target_ids);
    }
    if evidence_ids.is_empty() && operation != "no_change" {
        return rejected_grounding("grounding_evidence_required", &target_ids);
    }
    let missing_evidence = evidence_ids
        .iter()
        .filter(|id| !visible_ids.contains(*id))
        .cloned()
        .collect::<Vec<_>>();
    if !missing_evidence.is_empty() {
        return rejected_grounding("evidence_not_in_scoped_lens", &target_ids);
    }
    let mut body = Map::new();
    body.insert("accepted".to_owned(), Value::Bool(true));
    body.insert("requires_confirmation".to_owned(), Value::Bool(true));
    body.insert(
        "reason".to_owned(),
        Value::String("ready_for_explicit_confirmation".to_owned()),
    );
    body.insert(
        "target_ids".to_owned(),
        Value::Array(target_ids.into_iter().map(Value::String).collect()),
    );
    body
}

/// Read an integer column that may arrive as a JSON number or a JSON string.
///
/// PGlite reports `bigint` columns as strings to avoid precision loss, so a
/// strict numeric decode would silently read every sequence as zero.
pub fn json_i64(value: Option<&Value>) -> i64 {
    match value {
        Some(Value::Number(number)) => number.as_i64().unwrap_or_default(),
        Some(Value::String(text)) => text.parse().unwrap_or_default(),
        _ => 0,
    }
}

/// Read a list of strings from an optional JSON array.
fn string_ids(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Build the rejected grounded-proposal response.
fn rejected_grounding(reason: &str, target_ids: &[String]) -> Map<String, Value> {
    let mut body = Map::new();
    body.insert("accepted".to_owned(), Value::Bool(false));
    body.insert("requires_confirmation".to_owned(), Value::Bool(true));
    body.insert("reason".to_owned(), Value::String(reason.to_owned()));
    body.insert(
        "target_ids".to_owned(),
        Value::Array(target_ids.iter().cloned().map(Value::String).collect()),
    );
    body
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workflow_graph::{is_hyperedge, parse_default_workflow_graph};
    use kogwistar_store::VectorQuery;
    use kogwistar_store_sql::quote_identifier;

    fn scope() -> GraphScope {
        GraphScope {
            namespace: "pglite-poc".to_owned(),
            workspace_id: None,
            graph_space: None,
        }
    }

    #[test]
    fn graph_schema_ddl_enables_pgvector_and_scope_identity() {
        let sql = ensure_graph_schema_sql("pglite_poc", 3, false).expect("ddl");
        assert!(!sql.contains("CREATE EXTENSION IF NOT EXISTS vector"));
        assert!(sql.contains("CREATE SCHEMA IF NOT EXISTS \"pglite_poc\""));
        assert!(sql.contains("embedding TEXT NULL"));
        assert!(sql.contains("\"pglite_poc\".\"gke_nodes\""));
        assert!(sql.contains("CREATE UNIQUE INDEX IF NOT EXISTS \"uq_graph_scope_identity_0\""));
        assert!(sql.contains("(COALESCE(metadata->>'namespace', 'default'))"));
    }

    #[test]
    fn graph_schema_ddl_creates_the_edge_endpoints_relation() {
        let sql = ensure_graph_schema_sql("pglite_poc", 3, false).expect("ddl");
        assert!(sql.contains("CREATE TABLE IF NOT EXISTS \"pglite_poc\".\"gke_edge_endpoints\""));
        assert!(sql.contains(
            "CREATE INDEX IF NOT EXISTS \"ix_gke_edge_endpoints_endpoint_id\" ON \"pglite_poc\".\"gke_edge_endpoints\""
        ));
        assert!(sql.contains("CREATE TABLE IF NOT EXISTS \"pglite_poc\".\"gke_node_refs\""));
        assert!(sql.contains("CREATE TABLE IF NOT EXISTS \"pglite_poc\".\"gke_edge_refs\""));
    }

    #[test]
    fn graph_schema_ddl_converts_an_existing_vector_column() {
        let sql = ensure_graph_schema_sql("pglite_poc", 3, false).expect("ddl");
        assert!(sql.contains("ALTER COLUMN embedding TYPE TEXT USING embedding::TEXT"));
    }

    #[test]
    fn graph_schema_ddl_keeps_pgvector_for_postgres() {
        let sql = ensure_graph_schema_sql("pglite_poc", 3, true).expect("ddl");
        assert!(sql.contains("CREATE EXTENSION IF NOT EXISTS vector"));
        assert!(sql.contains("embedding vector(3) NULL"));
        assert!(sql.contains("CREATE TABLE IF NOT EXISTS \"pglite_poc\".\"gke_edge_endpoints\""));
        assert!(!sql.contains("ALTER COLUMN embedding TYPE TEXT"));
    }

    #[test]
    fn graph_schema_ddl_rejects_zero_dimension() {
        assert_eq!(
            ensure_graph_schema_sql("pglite_poc", 0, false),
            Err(PgliteSqlError::ZeroEmbeddingDimension)
        );
    }

    #[test]
    fn identifiers_are_restricted_to_plain_names() {
        assert_eq!(
            quote_identifier("bad-name"),
            Err(kogwistar_store_sql::SqlContractError::InvalidSchema {
                schema: "bad-name".to_owned()
            })
        );
        assert_eq!(
            quote_identifier("drop table"),
            Err(kogwistar_store_sql::SqlContractError::InvalidSchema {
                schema: "drop table".to_owned()
            })
        );
        assert_eq!(quote_identifier("gke_nodes").unwrap(), "\"gke_nodes\"");
    }

    #[test]
    fn unknown_graph_table_is_rejected() {
        assert_eq!(
            graph_table("pglite_poc", "not_a_graph_table"),
            Err(PgliteSqlError::UnsupportedTable(
                "not_a_graph_table".to_owned()
            ))
        );
    }

    #[test]
    fn vector_literal_matches_the_postgres_store_format() {
        assert_eq!(vector_literal(&[1.0, 0.0, 0.5]), "[1,0,0.5]");
    }

    #[test]
    fn scope_metadata_carries_the_namespace() {
        let metadata = graph_metadata(&scope());
        assert_eq!(
            metadata.get("namespace").and_then(Value::as_str),
            Some("pglite-poc")
        );
        assert!(!metadata.contains_key("workspace_id"));
    }

    #[test]
    fn upsert_statement_binds_scope_metadata_and_vector() {
        let mut metadata = graph_metadata(&scope());
        metadata.insert("kind".to_owned(), Value::String("demo".to_owned()));
        let record = GraphRecord {
            id: "node-a".to_owned(),
            document: Some("{}".to_owned()),
            metadata,
            embedding: Some(vec![1.0, 0.0, 0.0]),
        };
        let statement =
            upsert_graph_projection_statement("pglite_poc", "gke_nodes", &record, 3, false)
                .expect("statement");
        assert!(statement.sql.contains("$4"));
        assert!(statement.sql.contains("WITH missing AS"));
        assert!(statement.sql.contains("$1::TEXT::VARCHAR"));
        assert_eq!(statement.params.len(), 4);
        assert_eq!(statement.params[0], Value::String("node-a".to_owned()));
        assert!(
            statement.params[2]
                .as_str()
                .expect("metadata json")
                .contains("pglite-poc")
        );
        assert_eq!(statement.params[3], Value::String("[1,0,0]".to_owned()));
    }

    #[test]
    fn upsert_rejects_a_dimension_mismatch() {
        let record = GraphRecord {
            id: "node-a".to_owned(),
            document: None,
            metadata: graph_metadata(&scope()),
            embedding: Some(vec![1.0, 0.0]),
        };
        assert_eq!(
            upsert_graph_projection_statement("pglite_poc", "gke_nodes", &record, 3, false),
            Err(PgliteSqlError::VectorDimensionMismatch {
                expected: 3,
                actual: 2
            })
        );
    }

    #[test]
    fn the_pglite_free_statement_has_no_pgvector_cast() {
        let record = GraphRecord {
            id: "node-a".to_owned(),
            document: Some("{}".to_owned()),
            metadata: graph_metadata(&scope()),
            embedding: Some(vec![1.0, 0.0, 0.0]),
        };
        let statement =
            upsert_graph_projection_statement("pglite_poc", "gke_nodes", &record, 3, false)
                .expect("statement");
        assert!(
            !statement.sql.contains("::vector"),
            "the pgvector-free statement must not cast to vector: {}",
            statement.sql
        );
        assert_eq!(statement.params[3], Value::String("[1,0,0]".to_owned()));
    }

    #[test]
    fn the_pgvector_statement_keeps_its_cast() {
        let record = GraphRecord {
            id: "node-a".to_owned(),
            document: Some("{}".to_owned()),
            metadata: graph_metadata(&scope()),
            embedding: Some(vec![1.0, 0.0, 0.0]),
        };
        let statement =
            upsert_graph_projection_statement("pglite_poc", "gke_nodes", &record, 3, true)
                .expect("statement");
        assert!(
            statement.sql.contains("$4::TEXT::vector"),
            "the pgvector statement keeps its cast: {}",
            statement.sql
        );
    }

    #[test]
    fn vector_query_pgvector_off_degrades_to_id_order() {
        let query = GraphProjectionVectorQuery {
            scope: scope(),
            table: "gke_nodes".to_owned(),
            query: VectorQuery {
                embedding: vec![1.0, 0.0, 0.0],
                limit: 2,
                metadata: MetadataFilter::default(),
                metric: DistanceMetric::Cosine,
            },
            embedding_dim: 3,
        };
        let statement = graph_projection_vector_query_statement("pglite_poc", &query, false)
            .expect("statement");
        assert!(!statement.sql.contains("<=>"));
        assert!(!statement.sql.contains("::vector"));
        assert!(statement.sql.contains("0.0::DOUBLE PRECISION AS distance"));
        assert!(statement.sql.contains("ORDER BY id ASC"));
    }

    #[test]
    fn records_statement_filters_by_scope_metadata() {
        let read = GraphProjectionRead {
            scope: scope(),
            table: "gke_nodes".to_owned(),
            ids: Some(vec!["node-a".to_owned()]),
            metadata: MetadataFilter::default(),
            limit: 5,
        };
        let statement = graph_projection_records_statement("pglite_poc", &read).expect("statement");
        assert!(
            statement
                .sql
                .contains("metadata -> $1::TEXT = '\"pglite-poc\"'::JSONB")
        );
        assert!(statement.sql.contains("id IN ($2)"));
    }

    #[test]
    fn rows_decode_into_graph_records_and_matches() {
        let mut row = Map::new();
        row.insert("id".to_owned(), Value::String("node-a".to_owned()));
        row.insert("document".to_owned(), Value::String("{}".to_owned()));
        row.insert(
            "metadata".to_owned(),
            Value::String("{\"namespace\":\"pglite-poc\"}".to_owned()),
        );
        row.insert("embedding".to_owned(), Value::String("[1,0,0]".to_owned()));
        row.insert(
            "distance".to_owned(),
            Value::Number(serde_json::Number::from(0)),
        );
        let (record, distance) = vector_match_from_row(&row).expect("match");
        assert_eq!(record.id, "node-a");
        assert_eq!(record.embedding, Some(vec![1.0, 0.0, 0.0]));
        assert_eq!(
            record.metadata.get("namespace").and_then(Value::as_str),
            Some("pglite-poc")
        );
        assert_eq!(distance, 0.0);
    }

    #[test]
    fn default_workflow_graph_fixture_parses_nodes_and_edges() {
        let graph = parse_default_workflow_graph().expect("workflow graph");
        assert_eq!(graph.workflow_id, "wf-graph-contract");
        assert_eq!(graph.nodes.len(), 2);
        assert_eq!(graph.edges.len(), 1);
        let edge = &graph.edges[0];
        assert_eq!(edge.id, "start-finish");
        assert_eq!(edge.source_ids, vec!["start".to_owned()]);
        assert_eq!(edge.target_ids, vec!["finish".to_owned()]);
        assert_eq!(edge.relation, "wf_next");
        assert!(!is_hyperedge(&edge.source_ids, &edge.target_ids));
        let hyperedge = is_hyperedge(&["a".to_owned(), "b".to_owned()], &["c".to_owned()]);
        assert!(hyperedge);
    }

    #[test]
    fn visible_entity_ids_statement_spans_nodes_and_edges() {
        let statement = visible_entity_ids_statement(
            "pglite_poc",
            &scope(),
            &["gke_nodes", "gke_edges"],
            &["start".to_owned(), "start-finish".to_owned()],
        )
        .expect("statement");
        assert!(statement.sql.contains("UNION"));
        assert!(statement.sql.contains("\"pglite_poc\".\"gke_nodes\""));
        assert!(statement.sql.contains("\"pglite_poc\".\"gke_edges\""));
        // One scope key plus two ids, for each of the two tables.
        assert_eq!(statement.params.len(), 6);
    }

    #[test]
    fn grounded_proposal_accepts_visible_edge_evidence() {
        let mut proposal = Map::new();
        proposal.insert(
            "target_ids".to_owned(),
            Value::Array(vec![Value::String("start".to_owned())]),
        );
        proposal.insert(
            "evidence_ids".to_owned(),
            Value::Array(vec![Value::String("start-finish".to_owned())]),
        );
        proposal.insert("operation".to_owned(), Value::String("update".to_owned()));
        let visible = BTreeSet::from(["start".to_owned(), "start-finish".to_owned()]);
        let body = grounded_proposal_validation(&proposal, &visible);
        assert_eq!(body.get("accepted").and_then(Value::as_bool), Some(true));
        assert_eq!(
            body.get("reason").and_then(Value::as_str),
            Some("ready_for_explicit_confirmation")
        );
    }

    #[test]
    fn grounded_proposal_rejects_invisible_edge_evidence() {
        let mut proposal = Map::new();
        proposal.insert(
            "target_ids".to_owned(),
            Value::Array(vec![Value::String("start".to_owned())]),
        );
        proposal.insert(
            "evidence_ids".to_owned(),
            Value::Array(vec![Value::String("missing-edge".to_owned())]),
        );
        proposal.insert("operation".to_owned(), Value::String("update".to_owned()));
        let visible = BTreeSet::from(["start".to_owned()]);
        let body = grounded_proposal_validation(&proposal, &visible);
        assert_eq!(body.get("accepted").and_then(Value::as_bool), Some(false));
        assert_eq!(
            body.get("reason").and_then(Value::as_str),
            Some("evidence_not_in_scoped_lens")
        );
    }

    #[test]
    fn grounded_proposal_requires_evidence_unless_no_change() {
        let mut proposal = Map::new();
        proposal.insert(
            "target_ids".to_owned(),
            Value::Array(vec![Value::String("start".to_owned())]),
        );
        proposal.insert("operation".to_owned(), Value::String("update".to_owned()));
        let visible = BTreeSet::from(["start".to_owned()]);
        let body = grounded_proposal_validation(&proposal, &visible);
        assert_eq!(body.get("accepted").and_then(Value::as_bool), Some(false));
        assert_eq!(
            body.get("reason").and_then(Value::as_str),
            Some("grounding_evidence_required")
        );
    }

    #[test]
    fn grounded_proposal_accepts_no_change_without_evidence() {
        let mut proposal = Map::new();
        proposal.insert(
            "target_ids".to_owned(),
            Value::Array(vec![Value::String("start".to_owned())]),
        );
        proposal.insert(
            "operation".to_owned(),
            Value::String("no_change".to_owned()),
        );
        let visible = BTreeSet::from(["start".to_owned()]);
        let body = grounded_proposal_validation(&proposal, &visible);
        assert_eq!(body.get("accepted").and_then(Value::as_bool), Some(true));
    }
}

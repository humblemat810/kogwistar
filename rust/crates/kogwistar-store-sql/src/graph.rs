//! The canonical kogwistar graph scope and filter rules.
//!
//! These helpers are copied verbatim from `kogwistar-store-postgres` so the
//! Postgres backend and the PGlite backend scope, filter and decode graph
//! projections the same way.

use crate::require_namespace;
use kogwistar_store::{GraphRecord, GraphScope, MetadataFilter, StoreError};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

pub fn graph_scope_identity_predicate(start: usize) -> String {
    format!(
        "COALESCE(metadata->>'namespace', 'default') = ${start} \
         AND COALESCE(metadata->>'workspace_id', '') = ${} \
         AND COALESCE(metadata->>'graph_space', '') = ${}",
        start + 1,
        start + 2,
    )
}

pub const GRAPH_SCOPE_IDENTITY_CONFLICT_TARGET: &str = "(id, (COALESCE(metadata->>'namespace', 'default')), \
     (COALESCE(metadata->>'workspace_id', '')), \
     (COALESCE(metadata->>'graph_space', '')))";

pub fn sql_text_literal(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

/// Decode a graph record from neutral column values.
///
/// This is the shared decoding rule for every backend: the same id, document,
/// metadata JSON and embedding JSON always produce the same `GraphRecord`.
pub fn graph_record_from_values(
    id: &str,
    document: Option<&str>,
    metadata_json: &str,
    embedding_json: Option<&str>,
) -> Result<GraphRecord, StoreError> {
    let metadata: Map<String, Value> =
        serde_json::from_str(metadata_json).map_err(|error| StoreError::Backend {
            backend: "graph-metadata".to_owned(),
            message: error.to_string(),
        })?;
    let embedding =
        match embedding_json {
            Some(text) => Some(serde_json::from_str::<Vec<f32>>(text).map_err(|error| {
                StoreError::Backend {
                    backend: "graph-embedding".to_owned(),
                    message: error.to_string(),
                }
            })?),
            None => None,
        };
    Ok(GraphRecord {
        id: id.to_owned(),
        document: document.map(str::to_owned),
        metadata,
        embedding,
    })
}

pub fn graph_filter_sql(
    scope: &GraphScope,
    filter: &MetadataFilter,
    start: usize,
) -> Result<(String, Vec<String>), StoreError> {
    graph_filter_sql_with_exclusions(scope, filter, &BTreeMap::new(), start)
}

pub fn graph_filter_sql_with_exclusions(
    scope: &GraphScope,
    filter: &MetadataFilter,
    metadata_not_equals: &BTreeMap<String, Value>,
    start: usize,
) -> Result<(String, Vec<String>), StoreError> {
    let scope_pairs = graph_scope_pairs(scope)?;
    let legacy_default =
        scope.namespace == "default" && scope.workspace_id.is_none() && scope.graph_space.is_none();
    let filter_pairs = filter
        .equals
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()));
    let mut clauses =
        Vec::with_capacity(scope_pairs.len() + filter.equals.len() + metadata_not_equals.len());
    let mut values =
        Vec::with_capacity(scope_pairs.len() + filter.equals.len() + metadata_not_equals.len());
    for (index, (key, value)) in scope_pairs.into_iter().chain(filter_pairs).enumerate() {
        let key_index = start + index;
        let value_json = serde_json::to_string(&value).expect("JSON value serializes");
        let exact = format!(
            "metadata -> ${key_index}::TEXT = {}::JSONB",
            sql_text_literal(&value_json)
        );
        if legacy_default && index == 0 && key == "namespace" {
            clauses.push(format!(
                "({exact} OR (NOT (metadata ? 'namespace') AND NOT (metadata ? 'workspace_id') AND NOT (metadata ? 'graph_space')))"
            ));
        } else {
            clauses.push(exact);
        }
        values.push(key);
    }
    for (key, value) in metadata_not_equals {
        let key_index = start + values.len();
        let value_json = serde_json::to_string(value).expect("JSON value serializes");
        clauses.push(format!(
            "metadata -> ${key_index}::TEXT IS DISTINCT FROM {}::JSONB",
            sql_text_literal(&value_json)
        ));
        values.push(key.clone());
    }
    Ok((clauses.join(" AND "), values))
}

/// The scope key/value pairs kogwistar stores in graph metadata.
pub fn graph_scope_pairs(
    scope: &kogwistar_store::GraphScope,
) -> Result<Vec<(String, Value)>, StoreError> {
    require_namespace(&scope.namespace)?;
    let mut pairs = vec![(
        "namespace".to_owned(),
        Value::String(scope.namespace.clone()),
    )];
    if let Some(workspace_id) = &scope.workspace_id {
        pairs.push((
            "workspace_id".to_owned(),
            Value::String(workspace_id.clone()),
        ));
    }
    if let Some(graph_space) = &scope.graph_space {
        pairs.push(("graph_space".to_owned(), Value::String(graph_space.clone())));
    }
    Ok(pairs)
}

pub fn vector_literal(vector: &[f32]) -> String {
    format!(
        "[{}]",
        vector
            .iter()
            .map(f32::to_string)
            .collect::<Vec<_>>()
            .join(",")
    )
}

pub fn finite_vector(vector: &[f32]) -> Result<(), StoreError> {
    if vector.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(StoreError::NonFiniteVector)
    }
}

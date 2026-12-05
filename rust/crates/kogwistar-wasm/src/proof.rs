//! The browser proof surface.
//!
//! Every export calls the existing kogwistar core functions: the shared SQL
//! statements, the shared record decoding, the shared ACL filter and the
//! shared vector query. Nothing here reimplements graph behaviour.

use kogwistar_store::{
    GraphAclPrincipal, GraphProjectionRead, GraphRecord, GraphScope, MetadataFilter,
};
use kogwistar_store_pglite::{
    append_entity_event_statement, graph_projection_records_statement,
    graph_projection_vector_query_statement, graph_record_from_row, latest_event_seq_statement,
    upsert_graph_projection_statement, vector_match_from_row,
};
use serde::Serialize;
use serde_json::{Map, Value, json};
use wasm_bindgen::prelude::*;

use kogwistar_store_pglite::transport::PgliteTransport;

use crate::transport::PgliteWasmTransport;

/// Read the raw graph records of a scope, with their provenance and lifecycle
/// metadata.
#[wasm_bindgen]
pub async fn inspect_graph(scope_json: &str) -> Result<JsValue, JsValue> {
    let (schema, scope) = parse_scope(scope_json)?;
    let transport = transport()?;
    let read = GraphProjectionRead {
        scope: scope.clone(),
        table: "gke_nodes".to_owned(),
        ids: None,
        metadata: MetadataFilter::default(),
        limit: 100,
    };
    let statement = graph_projection_records_statement(&schema, &read).map_err(describe)?;
    let rows = transport.query(&statement).await.map_err(describe)?;
    let records: Vec<GraphRecord> = rows
        .iter()
        .map(graph_record_from_row)
        .collect::<Result<Vec<_>, _>>()
        .map_err(describe)?;
    let payload: Vec<Value> = records.iter().map(record_value).collect();
    to_js_value(&payload)
}

/// Read the graph through the shared ACL filter.
///
/// The core filter also drops tombstoned records, so this export proves the
/// authorization and the lifecycle rules at the same time.
#[wasm_bindgen]
pub async fn read_graph_with_acl(
    scope_json: &str,
    principal_json: &str,
) -> Result<JsValue, JsValue> {
    let (schema, scope) = parse_scope(scope_json)?;
    let principal = parse_principal(principal_json)?;
    let transport = transport()?;
    let read = GraphProjectionRead {
        scope: scope.clone(),
        table: "gke_nodes".to_owned(),
        ids: None,
        metadata: MetadataFilter::default(),
        limit: 100,
    };
    let statement = graph_projection_records_statement(&schema, &read).map_err(describe)?;
    let rows = transport.query(&statement).await.map_err(describe)?;
    let records: Vec<GraphRecord> = rows
        .iter()
        .map(graph_record_from_row)
        .collect::<Result<Vec<_>, _>>()
        .map_err(describe)?;
    let (nodes, edges) = kogwistar_store::graph_records_visible_by_acl(
        &records,
        &[],
        &scope.graph_space.clone().unwrap_or_default(),
        &principal,
    );
    to_js_value(&json!({
        "visible_node_ids": nodes.iter().map(|record| record.id.clone()).collect::<Vec<_>>(),
        "visible_edge_count": edges.len(),
    }))
}

/// Run the shared vector query for a scope.
#[wasm_bindgen]
pub async fn search_vectors(scope_json: &str, limit: usize) -> Result<JsValue, JsValue> {
    let (schema, scope) = parse_scope(scope_json)?;
    let transport = transport()?;
    let query = kogwistar_store::GraphProjectionVectorQuery {
        scope: scope.clone(),
        table: "gke_nodes".to_owned(),
        query: kogwistar_store::VectorQuery {
            embedding: vec![1.0, 0.0, 0.0],
            limit,
            metadata: MetadataFilter::default(),
            metric: kogwistar_store::DistanceMetric::Cosine,
        },
        embedding_dim: 3,
    };
    let statement =
        graph_projection_vector_query_statement(&schema, &query, false).map_err(describe)?;
    let rows = transport.query(&statement).await.map_err(describe)?;
    let matches: Vec<_> = rows
        .iter()
        .map(vector_match_from_row)
        .collect::<Result<Vec<_>, _>>()
        .map_err(describe)?;
    let payload: Vec<Value> = matches
        .iter()
        .map(|(record, distance)| {
            json!({
                "id": record.id,
                "distance": distance,
                "document": record.document,
                "metadata": Value::Object(record.metadata.clone()),
            })
        })
        .collect();
    to_js_value(&payload)
}

/// Commit a graph revision and its event inside one transaction.
///
/// The statements are the existing shared ones; the transaction only groups
/// them, so the browser and the native backend commit the same way.
#[wasm_bindgen]
pub async fn commit_revision_and_event(
    scope_json: &str,
    record_json: &str,
    event_json: &str,
) -> Result<JsValue, JsValue> {
    let (schema, scope) = parse_scope(scope_json)?;
    let record = parse_record(record_json)?;
    let event = parse_event(event_json)?;
    let transport = transport()?;
    transport.exec("BEGIN").await.map_err(describe)?;
    let outcome = async {
        let upsert = upsert_graph_projection_statement(&schema, "gke_nodes", &record, 3, false)
            .map_err(|error| error.to_string())?;
        transport
            .query(&upsert)
            .await
            .map_err(|error| error.to_string())?;
        let seq_statement = latest_event_seq_statement(&schema, &scope.namespace)
            .map_err(|error| error.to_string())?;
        let seq_rows = transport
            .query(&seq_statement)
            .await
            .map_err(|error| error.to_string())?;
        let next_seq =
            kogwistar_store_pglite::json_i64(seq_rows.first().and_then(|row| row.get("seq"))) + 1;
        let append = append_entity_event_statement(&schema, &scope.namespace, &event, next_seq)
            .map_err(|error| error.to_string())?;
        transport
            .query(&append)
            .await
            .map_err(|error| error.to_string())?;
        Ok::<i64, String>(next_seq)
    }
    .await;
    match outcome {
        Ok(next_seq) => {
            transport.exec("COMMIT").await.map_err(describe)?;
            to_js_value(&json!({"event_seq": next_seq}))
        }
        Err(error) => {
            let _ = transport.exec("ROLLBACK").await;
            Err(JsValue::from_str(&error))
        }
    }
}

/// The bound transport.
fn transport() -> Result<PgliteWasmTransport, String> {
    if !crate::transport::database_is_bound() {
        return Err("PGlite database is not bound; call bind_database first".to_owned());
    }
    Ok(PgliteWasmTransport::new())
}

/// Parse a scope from its JSON form.
fn parse_scope(scope_json: &str) -> Result<(String, GraphScope), String> {
    let value: Value = serde_json::from_str(scope_json).map_err(|error| error.to_string())?;
    let schema = value
        .get("schema")
        .and_then(Value::as_str)
        .ok_or_else(|| "the scope needs a schema".to_owned())?
        .to_owned();
    let namespace = value
        .get("namespace")
        .and_then(Value::as_str)
        .ok_or_else(|| "the scope needs a namespace".to_owned())?
        .to_owned();
    let scope = GraphScope {
        namespace,
        workspace_id: value
            .get("workspace_id")
            .and_then(Value::as_str)
            .map(str::to_owned),
        graph_space: value
            .get("graph_space")
            .and_then(Value::as_str)
            .map(str::to_owned),
    };
    Ok((schema, scope))
}

/// Parse an ACL principal from its JSON form.
fn parse_principal(principal_json: &str) -> Result<GraphAclPrincipal, String> {
    let value: Value = serde_json::from_str(principal_json).map_err(|error| error.to_string())?;
    Ok(GraphAclPrincipal {
        principal_id: value
            .get("principal_id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        groups: value
            .get("groups")
            .and_then(Value::as_array)
            .map(|groups| {
                groups
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default(),
        security_scope: value
            .get("security_scope")
            .and_then(Value::as_str)
            .map(str::to_owned),
    })
}

/// Parse a graph record from its JSON form.
fn parse_record(record_json: &str) -> Result<GraphRecord, String> {
    let value: Value = serde_json::from_str(record_json).map_err(|error| error.to_string())?;
    Ok(GraphRecord {
        id: value
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| "the record needs an id".to_owned())?
            .to_owned(),
        document: value
            .get("document")
            .and_then(Value::as_str)
            .map(str::to_owned),
        metadata: value
            .get("metadata")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default(),
        embedding: value
            .get("embedding")
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(Value::as_f64)
                    .map(|number| number as f32)
                    .collect()
            }),
    })
}

/// Parse an entity event from its JSON form.
fn parse_event(event_json: &str) -> Result<kogwistar_store::NewEntityEvent, String> {
    let value: Value = serde_json::from_str(event_json).map_err(|error| error.to_string())?;
    Ok(kogwistar_store::NewEntityEvent {
        event_id: value
            .get("event_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "the event needs an event_id".to_owned())?
            .to_owned(),
        entity_kind: value
            .get("entity_kind")
            .and_then(Value::as_str)
            .unwrap_or("node")
            .to_owned(),
        entity_id: value
            .get("entity_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "the event needs an entity_id".to_owned())?
            .to_owned(),
        op: value
            .get("op")
            .and_then(Value::as_str)
            .unwrap_or("ADD")
            .to_owned(),
        payload: value.get("payload").cloned().unwrap_or(Value::Null),
    })
}

/// Serialize a value as JSON text.
///
/// The default wasm-bindgen serializer maps a Rust map to a JavaScript `Map`
/// and a number to an object, so the proof reads the payload as JSON text and
/// parses it in the page.
fn to_js_value<T: Serialize>(value: &T) -> Result<JsValue, JsValue> {
    let json = serde_json::to_string(value).map_err(describe)?;
    Ok(JsValue::from_str(&json))
}

/// Render one graph record for the proof payload.
fn record_value(record: &GraphRecord) -> Value {
    json!({
        "id": record.id,
        "document": record.document,
        "metadata": Value::Object(record.metadata.clone()),
        "embedding": record.embedding,
    })
}

/// Describe an error for the JavaScript caller.
fn describe(error: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}

/// Keep the unused import warning away for the metadata helper.
#[allow(dead_code)]
fn empty_metadata() -> Map<String, Value> {
    Map::new()
}

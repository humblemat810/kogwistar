//! WebAssembly entry point for the kogwistar core store over PGlite.
//!
//! The browser loads this module next to an in-page PGlite instance. Rust
//! drives the whole store path: it builds the kogwistar SQL from the shared
//! contract, calls the in-page database across the wasm-bindgen boundary, and
//! decodes the returned rows into kogwistar contract types. The JavaScript on
//! the page only creates the PGlite instance and hands it to this module.

use kogwistar_store::{
    GraphProjectionRead, GraphRecord, GraphScope, MetadataFilter, NewEntityEvent,
};
use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::workload::run_workflow_graph_workload as run_shared_workload;
use kogwistar_store_pglite::{
    PgliteSqlError, append_entity_event_statement, ensure_graph_schema_sql, graph_metadata,
    graph_projection_records_statement, graph_projection_vector_query_statement,
    latest_event_seq_statement, upsert_graph_projection_statement,
};
use serde::Serialize;
use serde_json::Value;
use wasm_bindgen::prelude::*;

pub mod transport;

pub mod proof;

use transport::PgliteWasmTransport;

pub use proof::{commit_revision_and_event, inspect_graph, read_graph_with_acl, search_vectors};

/// Bind the in-page PGlite instance used by every subsequent call.
#[wasm_bindgen]
pub fn bind_database(database: JsValue) -> Result<(), JsValue> {
    if !database.is_object() {
        return Err(JsValue::from_str(
            "bind_database expects the PGlite instance object",
        ));
    }
    transport::bind_database(database);
    Ok(())
}

/// Report whether a PGlite database is bound.
#[wasm_bindgen]
pub fn database_bound() -> bool {
    transport::database_is_bound()
}

/// Expose the wasm module to JavaScript as a plain object.
#[wasm_bindgen]
pub fn module_marker() -> String {
    String::from("kogwistar-core-wasm")
}

/// The bound transport, if any.
fn transport() -> Result<PgliteWasmTransport, String> {
    if !transport::database_is_bound() {
        return Err("PGlite database is not bound; call bind_database first".to_owned());
    }
    Ok(PgliteWasmTransport::new())
}

/// Ask the bound PGlite for its server version.
#[wasm_bindgen]
pub async fn server_version() -> Result<String, JsValue> {
    server_version_inner()
        .await
        .map_err(|error| JsValue::from_str(&error))
}

async fn server_version_inner() -> Result<String, String> {
    let transport = transport()?;
    let statement = kogwistar_store_pglite::Statement {
        sql: String::from("SELECT version() AS version"),
        params: Vec::new(),
    };
    let rows = transport
        .query(&statement)
        .await
        .map_err(|error| error.to_string())?;
    rows.first()
        .and_then(|row| row.get("version"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| "PGlite did not report a server version".to_owned())
}

/// Run the default workflow graph workload against the bound PGlite.
///
/// This loads the real kogwistar workflow design graph fixture into the
/// database, reads it back through the ordinary read contract, and checks the
/// graph is internally consistent: every edge endpoint resolves to a loaded
/// node, the edge relation survives the round trip, a proposal citing the edge
/// as grounding evidence is accepted, and one citing an unknown id is rejected.
#[wasm_bindgen]
pub async fn run_workflow_graph_workload(schema: String) -> Result<JsValue, JsValue> {
    let transport = transport().map_err(|error| JsValue::from_str(&error))?;
    let report = run_shared_workload(&transport, &schema)
        .await
        .map_err(|error| JsValue::from_str(&error.to_string()))?;
    let summary = WorkflowGraphSummary {
        executed_by: "rust-wasm",
        workflow_id: report.workflow_id,
        nodes_loaded: report.nodes_loaded,
        edges_loaded: report.edges_loaded,
        node_ids: report.node_ids,
        edge_id: report.edge_id,
        edge_source_ids: report.edge_source_ids,
        edge_target_ids: report.edge_target_ids,
        edge_relation: report.edge_relation,
        endpoints_resolve: report.endpoints_resolve,
        edge_is_hyperedge: report.edge_is_hyperedge,
        edge_evidence_accepted: report.edge_evidence_accepted,
        missing_evidence_rejected: report.missing_evidence_rejected,
        consistent: report.consistent,
    };
    serde_wasm_bindgen::to_value(&summary).map_err(|error| JsValue::from_str(&error.to_string()))
}

/// Run the graph projection round trip against the bound PGlite.
///
/// Writes a node projection with an embedding, reads it back, and runs the
/// pgvector cosine similarity query.
#[wasm_bindgen]
pub async fn run_graph_demo(schema: String) -> Result<JsValue, JsValue> {
    run_graph_demo_inner(schema)
        .await
        .map_err(|error| JsValue::from_str(&error))
}

async fn run_graph_demo_inner(schema: String) -> Result<JsValue, String> {
    let transport = transport()?;
    let dimension = 3usize;
    let scope = GraphScope {
        namespace: "pglite-poc".to_owned(),
        workspace_id: None,
        graph_space: None,
    };
    transport
        .exec(&ensure_graph_schema_sql(&schema, dimension, false).map_err(describe)?)
        .await
        .map_err(describe)?;

    let node_id = "wasm-node-alpha".to_owned();
    let document = serde_json::json!({"id": node_id, "label": "Alpha"});
    let document_json = serde_json::to_string(&document).map_err(|error| error.to_string())?;

    let sequence = next_event_seq(&transport, &schema, &scope.namespace).await?;
    // The event id carries the allocated sequence so the demo can be run more
    // than once against the same namespace: event ids are unique per append,
    // which is the kogwistar event store contract.
    let event = NewEntityEvent {
        event_id: format!("pglite-poc:node:{node_id}:{sequence}"),
        entity_kind: "node".to_owned(),
        entity_id: node_id.clone(),
        op: "ADD".to_owned(),
        payload: document.clone(),
    };
    let statement = append_entity_event_statement(&schema, &scope.namespace, &event, sequence)
        .map_err(describe)?;
    transport.query(&statement).await.map_err(describe)?;

    let mut metadata = graph_metadata(&scope);
    metadata.insert("kind".to_owned(), Value::String("demo".to_owned()));
    let record = GraphRecord {
        id: node_id.clone(),
        document: Some(document_json),
        metadata,
        embedding: Some(vec![1.0, 0.0, 0.0]),
    };
    let statement =
        upsert_graph_projection_statement(&schema, "gke_nodes", &record, dimension, false)
            .map_err(describe)?;
    transport.query(&statement).await.map_err(describe)?;

    let read = GraphProjectionRead {
        scope: scope.clone(),
        table: "gke_nodes".to_owned(),
        ids: Some(vec![node_id.clone()]),
        metadata: MetadataFilter::default(),
        limit: 10,
    };
    let statement = graph_projection_records_statement(&schema, &read).map_err(describe)?;
    let rows = transport.query(&statement).await.map_err(describe)?;
    let records = rows
        .iter()
        .map(kogwistar_store_pglite::graph_record_from_row)
        .collect::<Result<Vec<_>, _>>()
        .map_err(describe)?;

    let vector_query = kogwistar_store::GraphProjectionVectorQuery {
        scope: scope.clone(),
        table: "gke_nodes".to_owned(),
        query: kogwistar_store::VectorQuery {
            embedding: vec![1.0, 0.0, 0.0],
            limit: 2,
            metadata: MetadataFilter::default(),
            metric: kogwistar_store::DistanceMetric::Cosine,
        },
        embedding_dim: dimension,
    };
    let statement =
        graph_projection_vector_query_statement(&schema, &vector_query, false).map_err(describe)?;
    let rows = transport.query(&statement).await.map_err(describe)?;
    let matches = rows
        .iter()
        .map(kogwistar_store_pglite::vector_match_from_row)
        .collect::<Result<Vec<_>, _>>()
        .map_err(describe)?;

    let summary = GraphDemoSummary {
        executed_by: "rust-wasm",
        schema,
        projections_read_back: records.len(),
        projection_ids: records.iter().map(|record| record.id.clone()).collect(),
        vector_matches: matches
            .iter()
            .map(|(record, distance)| GraphDemoMatch {
                id: record.id.clone(),
                distance: *distance,
            })
            .collect(),
    };
    serde_wasm_bindgen::to_value(&summary).map_err(|error| error.to_string())
}

/// The workflow graph result handed to JavaScript.
///
/// The struct is typed rather than a `serde_json::Value` because
/// `serde_wasm_bindgen` does not serialize a JSON value into a JavaScript
/// object with the expected shape.
#[derive(Serialize)]
struct WorkflowGraphSummary {
    executed_by: &'static str,
    workflow_id: String,
    nodes_loaded: usize,
    edges_loaded: usize,
    node_ids: Vec<String>,
    edge_id: String,
    edge_source_ids: Vec<String>,
    edge_target_ids: Vec<String>,
    edge_relation: String,
    endpoints_resolve: bool,
    edge_is_hyperedge: bool,
    edge_evidence_accepted: bool,
    missing_evidence_rejected: bool,
    consistent: bool,
}

/// The graph projection result handed to JavaScript.
#[derive(Serialize)]
struct GraphDemoSummary {
    executed_by: &'static str,
    schema: String,
    projections_read_back: usize,
    projection_ids: Vec<String>,
    vector_matches: Vec<GraphDemoMatch>,
}

/// One ranked vector match handed to JavaScript.
#[derive(Serialize)]
struct GraphDemoMatch {
    id: String,
    distance: f64,
}

/// Read the next namespace-local event sequence.
async fn next_event_seq(
    transport: &PgliteWasmTransport,
    schema: &str,
    namespace: &str,
) -> Result<i64, String> {
    let statement = latest_event_seq_statement(schema, namespace).map_err(describe)?;
    let rows = transport.query(&statement).await.map_err(describe)?;
    Ok(kogwistar_store_pglite::json_i64(rows.first().and_then(|row| row.get("seq"))) + 1)
}

/// Describe a Pglite error.
fn describe(error: PgliteSqlError) -> String {
    error.to_string()
}

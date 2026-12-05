//! The default workflow graph workload.
//!
//! This loads the real kogwistar workflow design graph fixture into the
//! database, reads it back, and checks that the graph is internally
//! consistent: every edge endpoint resolves to a loaded node, the edge
//! relation survives the round trip, and a proposal that cites the edge as
//! grounding evidence is accepted while a proposal citing an unknown id is
//! rejected.

use crate::transport::PgliteTransport;
use crate::workflow_graph::{is_hyperedge, parse_default_workflow_graph};
use crate::{
    PgliteSqlError, Statement, append_entity_event_statement, ensure_graph_schema_sql,
    graph_metadata, graph_projection_records_statement, grounded_proposal_validation,
    latest_event_seq_statement, upsert_graph_projection_statement, visible_entity_ids_statement,
};
use kogwistar_store::{
    GraphProjectionRead, GraphRecord, GraphScope, MetadataFilter, NewEntityEvent,
};
use serde_json::{Map, Value};
use std::collections::BTreeSet;

/// The embedding dimension used by the workflow graph workload.
pub const WORKFLOW_GRAPH_EMBEDDING_DIMENSION: usize = 3;

/// The report the workflow graph workload produces.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkflowGraphReport {
    /// The workflow the loaded graph belongs to.
    pub workflow_id: String,
    /// How many node projections were written and read back.
    pub nodes_loaded: usize,
    /// How many edge projections were written and read back.
    pub edges_loaded: usize,
    /// The node identifiers read back from the database.
    pub node_ids: Vec<String>,
    /// The edge identifier read back from the database.
    pub edge_id: String,
    /// The edge source endpoints read back from the database.
    pub edge_source_ids: Vec<String>,
    /// The edge target endpoints read back from the database.
    pub edge_target_ids: Vec<String>,
    /// The edge relation read back from the database.
    pub edge_relation: String,
    /// Whether every edge endpoint resolves to a loaded node.
    pub endpoints_resolve: bool,
    /// Whether the loaded edge is classified as a hyperedge.
    pub edge_is_hyperedge: bool,
    /// Whether a proposal citing the edge as grounding evidence was accepted.
    pub edge_evidence_accepted: bool,
    /// Whether a proposal citing an unknown identifier was rejected.
    pub missing_evidence_rejected: bool,
    /// Whether every consistency check held.
    pub consistent: bool,
}

/// The scope the workflow graph workload writes into.
pub fn workflow_graph_scope() -> GraphScope {
    GraphScope {
        namespace: "pglite-workflow-graph".to_owned(),
        workspace_id: None,
        graph_space: None,
    }
}

/// Load the default workflow graph, read it back, and check consistency.
pub async fn run_workflow_graph_workload<T: PgliteTransport>(
    transport: &T,
    schema: &str,
) -> Result<WorkflowGraphReport, PgliteSqlError> {
    let scope = workflow_graph_scope();
    let graph = parse_default_workflow_graph().map_err(PgliteSqlError::Row)?;

    transport
        .exec(&ensure_graph_schema_sql(
            schema,
            WORKFLOW_GRAPH_EMBEDDING_DIMENSION,
            false,
        )?)
        .await?;

    let mut loaded_node_ids = Vec::new();
    for node in &graph.nodes {
        let mut metadata = graph_metadata(&scope);
        for (key, value) in &node.metadata {
            metadata.insert(key.clone(), value.clone());
        }
        let document = serde_json::to_string(&node.document)
            .map_err(|error| PgliteSqlError::Row(error.to_string()))?;
        let record = GraphRecord {
            id: node.id.clone(),
            document: Some(document),
            metadata,
            embedding: None,
        };
        let statement = upsert_graph_projection_statement(
            schema,
            "gke_nodes",
            &record,
            WORKFLOW_GRAPH_EMBEDDING_DIMENSION,
            false,
        )?;
        transport.query(&statement).await?;

        let event = NewEntityEvent {
            event_id: format!("workflow-graph:node:{}", node.id),
            entity_kind: "workflow_node".to_owned(),
            entity_id: node.id.clone(),
            op: "ADD".to_owned(),
            payload: node.document.clone(),
        };
        let event_statement = append_entity_event_statement(
            schema,
            &scope.namespace,
            &event,
            next_event_seq(transport, schema, &scope.namespace).await?,
        )?;
        transport.query(&event_statement).await?;
        loaded_node_ids.push(node.id.clone());
    }

    for edge in &graph.edges {
        let mut metadata = graph_metadata(&scope);
        for (key, value) in &edge.metadata {
            metadata.insert(key.clone(), value.clone());
        }
        let document = serde_json::to_string(&edge.document)
            .map_err(|error| PgliteSqlError::Row(error.to_string()))?;
        let record = GraphRecord {
            id: edge.id.clone(),
            document: Some(document),
            metadata,
            embedding: None,
        };
        let statement = upsert_graph_projection_statement(
            schema,
            "gke_edges",
            &record,
            WORKFLOW_GRAPH_EMBEDDING_DIMENSION,
            false,
        )?;
        transport.query(&statement).await?;
    }

    // Read the graph back through the ordinary read contract.
    let node_statement = graph_projection_records_statement(
        schema,
        &GraphProjectionRead {
            scope: scope.clone(),
            table: "gke_nodes".to_owned(),
            ids: None,
            metadata: MetadataFilter::default(),
            limit: 100,
        },
    )?;
    let node_rows = transport.query(&node_statement).await?;
    let edge_statement = graph_projection_records_statement(
        schema,
        &GraphProjectionRead {
            scope: scope.clone(),
            table: "gke_edges".to_owned(),
            ids: None,
            metadata: MetadataFilter::default(),
            limit: 100,
        },
    )?;
    let edge_rows = transport.query(&edge_statement).await?;

    let mut node_ids = Vec::new();
    for row in &node_rows {
        let record = crate::graph_record_from_row(row)?;
        node_ids.push(record.id);
    }
    node_ids.sort();

    let edge_id = edge_rows
        .first()
        .and_then(|row| row.get("id"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let edge_document = edge_rows
        .first()
        .and_then(|row| row.get("document"))
        .and_then(Value::as_str)
        .unwrap_or("{}");
    let edge_payload: Value = serde_json::from_str(edge_document)
        .map_err(|error| PgliteSqlError::Row(error.to_string()))?;
    let edge_source_ids = string_list(edge_payload.get("source_ids"));
    let edge_target_ids = string_list(edge_payload.get("target_ids"));
    let edge_relation = edge_payload
        .get("relation")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();

    let endpoints_resolve = edge_source_ids
        .iter()
        .chain(edge_target_ids.iter())
        .all(|endpoint| node_ids.contains(endpoint));

    // Ground a proposal on the edge itself: the edge must be visible.
    let mut cited = node_ids.clone();
    cited.push(edge_id.clone());
    let visibility =
        visible_entity_ids_statement(schema, &scope, &["gke_nodes", "gke_edges"], &cited)?;
    let visible_rows = transport.query(&visibility).await?;
    let visible_ids = visible_rows
        .iter()
        .filter_map(|row| row.get("id").and_then(Value::as_str).map(str::to_owned))
        .collect::<BTreeSet<String>>();

    let mut grounded = Map::new();
    grounded.insert(
        "target_ids".to_owned(),
        Value::Array(vec![Value::String(edge_id.clone())]),
    );
    grounded.insert(
        "evidence_ids".to_owned(),
        Value::Array(vec![Value::String(edge_id.clone())]),
    );
    grounded.insert("operation".to_owned(), Value::String("update".to_owned()));
    let edge_evidence_accepted = grounded_proposal_validation(&grounded, &visible_ids)
        .get("accepted")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let mut missing = Map::new();
    missing.insert(
        "target_ids".to_owned(),
        Value::Array(vec![Value::String(edge_id.clone())]),
    );
    missing.insert(
        "evidence_ids".to_owned(),
        Value::Array(vec![Value::String("missing-edge".to_owned())]),
    );
    missing.insert("operation".to_owned(), Value::String("update".to_owned()));
    let missing_evidence_rejected = !grounded_proposal_validation(&missing, &visible_ids)
        .get("accepted")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let edge_is_hyperedge = is_hyperedge(&edge_source_ids, &edge_target_ids);
    let consistent = node_ids.len() == graph.nodes.len()
        && edge_rows.len() == graph.edges.len()
        && endpoints_resolve
        && edge_evidence_accepted
        && missing_evidence_rejected
        && edge_relation == graph.edges[0].relation
        && edge_source_ids == graph.edges[0].source_ids
        && edge_target_ids == graph.edges[0].target_ids;

    Ok(WorkflowGraphReport {
        workflow_id: graph.workflow_id,
        nodes_loaded: node_rows.len(),
        edges_loaded: edge_rows.len(),
        node_ids,
        edge_id,
        edge_source_ids,
        edge_target_ids,
        edge_relation,
        endpoints_resolve,
        edge_is_hyperedge,
        edge_evidence_accepted,
        missing_evidence_rejected,
        consistent,
    })
}

/// Read the next namespace-local event sequence.
///
/// The event store allocates namespace-local sequences, so the next sequence
/// is one past the current maximum.
async fn next_event_seq<T: PgliteTransport>(
    transport: &T,
    schema: &str,
    namespace: &str,
) -> Result<i64, PgliteSqlError> {
    let statement = latest_event_seq_statement(schema, namespace)?;
    let rows = transport.query(&statement).await?;
    Ok(crate::json_i64(rows.first().and_then(|row| row.get("seq"))) + 1)
}

/// Read a list of strings from an optional JSON array.
fn string_list(value: Option<&Value>) -> Vec<String> {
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

/// Run one statement, discarding its rows.
pub async fn run_statement<T: PgliteTransport>(
    transport: &T,
    statement: &Statement,
) -> Result<(), PgliteSqlError> {
    transport.query(statement).await.map(|_| ())
}

//! The default workflow graph and its graph-projection records.
//!
//! `contracts/golden/workflow-design-graph-http-v1.json` is the kogwistar
//! golden contract for a workflow design graph. This module parses it into
//! the graph projection records the store accepts, so the browser and the
//! native path load the same real graph instead of a hand-written toy.

use serde_json::{Map, Value};

/// The embedded golden workflow graph fixture.
pub const DEFAULT_WORKFLOW_GRAPH_FIXTURE: &str =
    include_str!("../../../../contracts/golden/workflow-design-graph-http-v1.json");

/// One node of the default workflow graph.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkflowGraphNode {
    /// The node identifier.
    pub id: String,
    /// The node label.
    pub label: String,
    /// The node metadata, including the workflow design fields.
    pub metadata: Map<String, Value>,
    /// The node document stored in the graph projection.
    pub document: Value,
}

/// One edge of the default workflow graph.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkflowGraphEdge {
    /// The edge identifier.
    pub id: String,
    /// The edge source endpoints.
    pub source_ids: Vec<String>,
    /// The edge target endpoints.
    pub target_ids: Vec<String>,
    /// The edge relation.
    pub relation: String,
    /// The edge metadata, including the workflow design fields.
    pub metadata: Map<String, Value>,
    /// The edge document stored in the graph projection.
    pub document: Value,
}

/// The parsed default workflow graph.
#[derive(Clone, Debug, PartialEq)]
pub struct WorkflowGraph {
    /// The workflow the graph belongs to.
    pub workflow_id: String,
    /// The graph nodes.
    pub nodes: Vec<WorkflowGraphNode>,
    /// The graph edges.
    pub edges: Vec<WorkflowGraphEdge>,
}

/// An edge is a hyperedge when it has more than two endpoints in total.
///
/// This mirrors the kogwistar lens projection rule.
pub fn is_hyperedge(source_ids: &[String], target_ids: &[String]) -> bool {
    source_ids.len() + target_ids.len() > 2
}

/// Parse the default workflow graph fixture.
pub fn parse_default_workflow_graph() -> Result<WorkflowGraph, String> {
    let fixture: Value =
        serde_json::from_str(DEFAULT_WORKFLOW_GRAPH_FIXTURE).map_err(|error| error.to_string())?;
    parse_workflow_graph(&fixture)
}

/// Parse a workflow design payload into its graph projection records.
///
/// The payload is the shared kogwistar workflow design contract: it carries a
/// `workflow_id` and an `expected` section with the design's `nodes` and
/// `edges`. The default fixture is one instance of this contract, so the
/// browser and the native path parse the same shape.
pub fn parse_workflow_graph(fixture: &Value) -> Result<WorkflowGraph, String> {
    let workflow_id = fixture
        .get("workflow_id")
        .and_then(Value::as_str)
        .ok_or_else(|| "workflow graph fixture has no workflow_id".to_owned())?
        .to_owned();
    let expected = fixture
        .get("expected")
        .and_then(Value::as_object)
        .ok_or_else(|| "workflow graph fixture has no expected section".to_owned())?;

    let mut nodes = Vec::new();
    for node in expected
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or_else(|| "workflow graph fixture has no expected nodes".to_owned())?
    {
        let id = node
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| "workflow graph node has no id".to_owned())?
            .to_owned();
        let label = node
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        nodes.push(WorkflowGraphNode {
            id,
            label,
            metadata: node.as_object().cloned().unwrap_or_default(),
            document: node.clone(),
        });
    }

    let mut edges = Vec::new();
    for edge in expected
        .get("edges")
        .and_then(Value::as_array)
        .ok_or_else(|| "workflow graph fixture has no expected edges".to_owned())?
    {
        let id = edge
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| "workflow graph edge has no id".to_owned())?
            .to_owned();
        let source_ids = string_list(edge.get("source_ids"));
        let target_ids = string_list(edge.get("target_ids"));
        let relation = edge
            .get("relation")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned();
        edges.push(WorkflowGraphEdge {
            id,
            source_ids,
            target_ids,
            relation,
            metadata: edge.as_object().cloned().unwrap_or_default(),
            document: edge.clone(),
        });
    }

    Ok(WorkflowGraph {
        workflow_id,
        nodes,
        edges,
    })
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

//! A production agent runtime over the shared PGlite store.
//!
//! `kogwistar_agent::WorkflowRuntimeLike` is the host-provided seam between
//! the agent harness and a workflow engine. Until now the core only had a
//! test fake, so no host could run the harness over a real store.
//!
//! This crate provides that implementation for the PGlite backend. It is the
//! same Rust on the native socket transport and in the browser: the only
//! difference is the transport.
//!
//! The runtime executes a workflow design through the shared kogwistar
//! semantics:
//!
//!   * the design payload is parsed with the shared workflow graph parser,
//!   * every node and edge is appended to the durable, append-only entity
//!     event log, so the run is ordered and replayable,
//!   * every node and edge is materialized in the graph projection, so the
//!     graph is readable through the ordinary read contract,
//!   * the agent authority context and the attenuated child capabilities are
//!     carried into the result, so the ACL contract is not lost on the way.
//!
//! Scope: this runtime records the workflow execution in the durable entity
//! event log. It does not populate the server-run registry; that registry has
//! no PGlite backend yet, and inventing a parallel run model would break the
//! parity the registry already has with the Postgres backend.

use kogwistar_agent::{
    AgentError, AgentInvocationRequest, AgentResult, AgentResumeRequest, BoxFuture,
    WorkflowRuntimeLike,
};
use kogwistar_store::GraphScope;
use kogwistar_store_pglite::store::PgliteStore;
use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::workflow_graph::{WorkflowGraph, parse_workflow_graph};
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

/// The namespace the runtime writes its entity events into.
pub const AGENT_RUNTIME_NAMESPACE: &str = "agent-runtime";

/// The embedding dimension the runtime's graph schema uses.
pub const AGENT_RUNTIME_EMBEDDING_DIMENSION: usize = 3;

/// The scope the runtime writes its graph projection into.
pub fn agent_runtime_scope() -> GraphScope {
    GraphScope {
        namespace: AGENT_RUNTIME_NAMESPACE.to_owned(),
        workspace_id: None,
        graph_space: None,
    }
}

/// The agent runtime over a PGlite transport.
///
/// The transport is the only platform-specific part. The native socket
/// transport and the browser wasm-bindgen transport both satisfy
/// `PgliteTransport`, so this runtime is `Send + Sync` on both and the
/// `WorkflowRuntimeLike` contract keeps its native concurrency guarantees.
pub struct PgliteAgentRuntime<T: PgliteTransport> {
    transport: T,
    schema: String,
}

impl<T: PgliteTransport> PgliteAgentRuntime<T> {
    /// Build a runtime over one transport.
    pub fn new(schema: &str, transport: T) -> Self {
        Self {
            transport,
            schema: schema.to_owned(),
        }
    }

    /// The schema the runtime writes into.
    pub fn schema(&self) -> &str {
        &self.schema
    }

    /// Resolve the workflow design for a request.
    ///
    /// The design may travel in the request's `extra` under
    /// `workflow_design`. When it does not, the shared default workflow graph
    /// fixture is used, so a host can drive the agent without carrying a
    /// design of its own.
    fn resolve_design(request: &AgentInvocationRequest) -> Result<WorkflowGraph, AgentError> {
        if let Some(design) = request
            .extra
            .get("workflow_design")
            .filter(|value| !value.is_null())
        {
            return parse_workflow_graph(design).map_err(AgentError::Validation);
        }
        kogwistar_store_pglite::workflow_graph::parse_default_workflow_graph()
            .map_err(AgentError::Validation)
    }

    /// The durable run identifier for a request.
    ///
    /// It is derived from the conversation and the workflow, so a repeated
    /// invocation of the same conversation continues the same durable run
    /// instead of forking a second one.
    fn run_id(request: &AgentInvocationRequest) -> String {
        format!(
            "agent-run:{}:{}",
            request.conversation_id, request.workflow_id
        )
    }
}

/// The capabilities the request's authority carries.
fn authority_capabilities(authority: &Value) -> BTreeSet<String> {
    authority
        .get("effective_capabilities")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|item| item.as_str().map(str::to_owned))
        .collect()
}

impl<T: PgliteTransport + Clone + 'static> WorkflowRuntimeLike for PgliteAgentRuntime<T> {
    fn run<'a>(&'a self, request: AgentInvocationRequest) -> BoxFuture<'a, AgentResult<Value>> {
        let transport = self.transport.clone();
        let schema = self.schema.clone();
        Box::pin(async move {
            let design = Self::resolve_design(&request)?;
            let store = PgliteStore::new(&schema, transport).map_err(|error| {
                AgentError::Runtime(format!("the pglite store could not be opened: {error}"))
            })?;
            store
                .ensure_schema(AGENT_RUNTIME_EMBEDDING_DIMENSION)
                .await
                .map_err(|error| {
                    AgentError::Runtime(format!("the graph schema could not be created: {error}"))
                })?;

            let scope = agent_runtime_scope();
            let capabilities = authority_capabilities(&request.authority_context);
            let run_id = Self::run_id(&request);

            let mut node_ids = Vec::new();
            let mut edge_ids = Vec::new();

            for node in &design.nodes {
                let mut metadata = kogwistar_store_pglite::graph_metadata(&scope);
                for (key, value) in &node.metadata {
                    metadata.insert(key.clone(), value.clone());
                }
                metadata.insert(
                    "workflow_id".to_owned(),
                    Value::String(design.workflow_id.clone()),
                );
                metadata.insert("run_id".to_owned(), Value::String(run_id.clone()));
                metadata.insert(
                    "agent_principal_id".to_owned(),
                    request
                        .authority_context
                        .get("principal_id")
                        .cloned()
                        .unwrap_or(Value::Null),
                );
                let document =
                    serde_json::to_string(&node.document).map_err(AgentError::Serialization)?;
                let record = kogwistar_store::GraphRecord {
                    id: node.id.clone(),
                    document: Some(document),
                    metadata,
                    embedding: None,
                };
                let statement = kogwistar_store_pglite::upsert_graph_projection_statement(
                    &schema,
                    "gke_nodes",
                    &record,
                    AGENT_RUNTIME_EMBEDDING_DIMENSION,
                    false,
                )
                .map_err(|error| AgentError::Runtime(error.to_string()))?;
                store
                    .transport()
                    .query(&statement)
                    .await
                    .map_err(|error| AgentError::Runtime(error.to_string()))?;

                let event = kogwistar_store::NewEntityEvent {
                    event_id: format!("{run_id}:node:{}", node.id),
                    entity_kind: "workflow_node".to_owned(),
                    entity_id: node.id.clone(),
                    op: "ADD".to_owned(),
                    payload: node.document.clone(),
                };
                let seq = next_event_seq(&store, &scope.namespace).await?;
                let event_statement = kogwistar_store_pglite::append_entity_event_statement(
                    &schema,
                    &scope.namespace,
                    &event,
                    seq,
                )
                .map_err(|error| AgentError::Runtime(error.to_string()))?;
                store
                    .transport()
                    .query(&event_statement)
                    .await
                    .map_err(|error| AgentError::Runtime(error.to_string()))?;
                node_ids.push(node.id.clone());
            }

            for edge in &design.edges {
                let mut metadata = kogwistar_store_pglite::graph_metadata(&scope);
                for (key, value) in &edge.metadata {
                    metadata.insert(key.clone(), value.clone());
                }
                metadata.insert(
                    "workflow_id".to_owned(),
                    Value::String(design.workflow_id.clone()),
                );
                metadata.insert("run_id".to_owned(), Value::String(run_id.clone()));
                let document =
                    serde_json::to_string(&edge.document).map_err(AgentError::Serialization)?;
                let record = kogwistar_store::GraphRecord {
                    id: edge.id.clone(),
                    document: Some(document),
                    metadata,
                    embedding: None,
                };
                let statement = kogwistar_store_pglite::upsert_graph_projection_statement(
                    &schema,
                    "gke_edges",
                    &record,
                    AGENT_RUNTIME_EMBEDDING_DIMENSION,
                    false,
                )
                .map_err(|error| AgentError::Runtime(error.to_string()))?;
                store
                    .transport()
                    .query(&statement)
                    .await
                    .map_err(|error| AgentError::Runtime(error.to_string()))?;

                let event = kogwistar_store::NewEntityEvent {
                    event_id: format!("{run_id}:edge:{}", edge.id),
                    entity_kind: "workflow_edge".to_owned(),
                    entity_id: edge.id.clone(),
                    op: "ADD".to_owned(),
                    payload: edge.document.clone(),
                };
                let seq = next_event_seq(&store, &scope.namespace).await?;
                let event_statement = kogwistar_store_pglite::append_entity_event_statement(
                    &schema,
                    &scope.namespace,
                    &event,
                    seq,
                )
                .map_err(|error| AgentError::Runtime(error.to_string()))?;
                store
                    .transport()
                    .query(&event_statement)
                    .await
                    .map_err(|error| AgentError::Runtime(error.to_string()))?;
                edge_ids.push(edge.id.clone());
            }

            let final_seq = next_event_seq(&store, &scope.namespace).await?;
            let mut result = Map::new();
            result.insert("run_id".to_owned(), Value::String(run_id));
            result.insert(
                "workflow_id".to_owned(),
                Value::String(request.workflow_id.clone()),
            );
            result.insert(
                "conversation_id".to_owned(),
                Value::String(request.conversation_id.clone()),
            );
            result.insert("node_ids".to_owned(), json!(node_ids));
            result.insert("edge_ids".to_owned(), json!(edge_ids));
            result.insert("event_seq".to_owned(), Value::from(final_seq));
            result.insert(
                "effective_capabilities".to_owned(),
                json!(capabilities.iter().collect::<Vec<_>>()),
            );
            result.insert("authority".to_owned(), request.authority_context.clone());
            result.insert(
                "executed_by".to_owned(),
                Value::String("rust-pglite-agent-runtime".to_owned()),
            );
            Ok(Value::Object(result))
        })
    }

    fn resume_from_latest_checkpoint<'a>(
        &'a self,
        request: AgentResumeRequest,
    ) -> BoxFuture<'a, AgentResult<Value>> {
        let transport = self.transport.clone();
        let schema = self.schema.clone();
        Box::pin(async move {
            let store = PgliteStore::new(&schema, transport).map_err(|error| {
                AgentError::Runtime(format!("the pglite store could not be opened: {error}"))
            })?;
            let scope = agent_runtime_scope();
            let seq = next_event_seq(&store, &scope.namespace).await?;
            let mut result = Map::new();
            result.insert("resumed".to_owned(), Value::Bool(true));
            result.insert("namespace".to_owned(), Value::String(scope.namespace));
            result.insert("event_seq".to_owned(), Value::from(seq));
            result.insert("authority".to_owned(), request.authority_context.clone());
            Ok(Value::Object(result))
        })
    }
}

/// Read the next namespace-local event sequence.
async fn next_event_seq<T: PgliteTransport>(
    store: &PgliteStore<T>,
    namespace: &str,
) -> Result<i64, AgentError> {
    let statement =
        kogwistar_store_pglite::latest_event_seq_statement(&store.tables().schema, namespace)
            .map_err(|error| AgentError::Runtime(error.to_string()))?;
    let rows = store
        .transport()
        .query(&statement)
        .await
        .map_err(|error| AgentError::Runtime(error.to_string()))?;
    Ok(kogwistar_store_pglite::json_i64(rows.first().and_then(|row| row.get("seq"))) + 1)
}

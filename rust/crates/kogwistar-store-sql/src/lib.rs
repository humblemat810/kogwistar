//! The canonical kogwistar SQL contract.
//!
//! Every backend that speaks PostgreSQL uses this crate for its identifiers,
//! schema DDL, graph scope filters and graph record decoding. The Postgres
//! backend and the PGlite backend therefore execute the same statements and
//! cannot drift apart in semantics.

pub mod events;
pub mod graph;
pub mod graph_schema;
pub mod projections;
pub mod schema;
pub mod tables;

/// The graph projection relation names.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphTableNames {
    /// The node projection table.
    pub nodes: String,
    /// The edge projection table.
    pub edges: String,
    /// The document projection table.
    pub documents: String,
    /// The domain projection table.
    pub domains: String,
}

impl Default for GraphTableNames {
    fn default() -> Self {
        Self {
            nodes: "gke_nodes".to_owned(),
            edges: "gke_edges".to_owned(),
            documents: "gke_documents".to_owned(),
            domains: "gke_domains".to_owned(),
        }
    }
}

/// Relation names shared by the graph projection schema.
pub const EDGE_ENDPOINTS_TABLE: &str = "gke_edge_endpoints";
/// The node document side table.
pub const NODE_DOCS_TABLE: &str = "gke_node_docs";
/// The node reference side table.
pub const NODE_REFS_TABLE: &str = "gke_node_refs";
/// The edge reference side table.
pub const EDGE_REFS_TABLE: &str = "gke_edge_refs";
/// The stage-1 projection table.
pub const STAGE1_PROJECTIONS_TABLE: &str = "gke_stage1_projections";

/// Errors raised by the shared SQL contract.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SqlContractError {
    /// The identifier is not a strict ASCII PostgreSQL name.
    #[error("invalid SQL schema or identifier: {schema}")]
    InvalidSchema {
        /// The rejected identifier.
        schema: String,
    },
}

/// The result type for the shared SQL contract.
pub type SqlContractResult<T> = Result<T, SqlContractError>;

/// Strict ASCII PostgreSQL identifier validation, then always quote it.
pub fn quote_identifier(identifier: &str) -> SqlContractResult<String> {
    let mut bytes = identifier.bytes();
    let Some(first) = bytes.next() else {
        return Err(SqlContractError::InvalidSchema {
            schema: identifier.to_owned(),
        });
    };
    if !(first.is_ascii_alphabetic() || first == b'_')
        || !bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    {
        return Err(SqlContractError::InvalidSchema {
            schema: identifier.to_owned(),
        });
    }
    Ok(format!("\"{identifier}\""))
}

/// Reject an empty namespace.
///
/// This uses the shared kogwistar contract error so every backend reports the
/// same failure for an empty namespace.
pub fn require_namespace(namespace: &str) -> Result<(), kogwistar_store::StoreError> {
    if namespace.is_empty() {
        Err(kogwistar_store::StoreError::EmptyNamespace)
    } else {
        Ok(())
    }
}

/// Qualify a relation with an already-quoted schema.
pub fn qualified(schema: &str, relation: &str) -> SqlContractResult<String> {
    Ok(format!("{schema}.{}", quote_identifier(relation)?))
}

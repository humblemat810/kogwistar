//! The canonical kogwistar graph projection schema DDL.
//!
//! The statement text is copied verbatim from `kogwistar-store-postgres` so
//! the Postgres backend and the PGlite backend create exactly the same graph
//! projection relations.

use crate::schema::schema_sql;
use crate::tables::Tables;
use crate::{
    EDGE_ENDPOINTS_TABLE, EDGE_REFS_TABLE, GraphTableNames, NODE_DOCS_TABLE, NODE_REFS_TABLE,
    SqlContractError, qualified,
};
use kogwistar_store::StoreError;

/// Qualify a relation inside the graph schema.
fn qualify(tables: &Tables, name: &str) -> Result<String, StoreError> {
    qualified(&tables.quoted_schema, name).map_err(|error| match error {
        SqlContractError::InvalidSchema { schema } => StoreError::Backend {
            backend: "graph-schema".to_owned(),
            message: format!("invalid graph relation identifier {schema:?}"),
        },
    })
}

/// The canonical graph projection schema plan.
pub struct GraphSchemaPlan {
    /// The base DDL that creates the graph projection relations.
    pub sql: String,
    /// The relations that need the scoped identity index.
    pub scoped_relations: Vec<String>,
}

/// Build the scoped graph identity index statement.
///
/// This is copied verbatim from `kogwistar-store-postgres` so every backend
/// creates the same scoped identity arbiter.
pub fn graph_scope_identity_index_sql(relation: &str, index: usize) -> Result<String, StoreError> {
    let index =
        crate::quote_identifier(&format!("uq_graph_scope_identity_{index}")).map_err(|error| {
            StoreError::Backend {
                backend: "graph-schema".to_owned(),
                message: error.to_string(),
            }
        })?;
    Ok(format!(
        "CREATE UNIQUE INDEX IF NOT EXISTS {index} ON {relation} \
         (id, (COALESCE(metadata->>'namespace', 'default')), \
         (COALESCE(metadata->>'workspace_id', '')), \
         (COALESCE(metadata->>'graph_space', '')));"
    ))
}

/// Build the canonical graph projection schema DDL.
pub fn graph_schema_sql(
    tables: &Tables,
    embedding_dim: usize,
    names: GraphTableNames,
    node_index_table: &str,
) -> Result<GraphSchemaPlan, StoreError> {
    if embedding_dim == 0 {
        return Err(StoreError::Backend {
            backend: "graph-schema".to_owned(),
            message: "graph embedding dimension must be positive".to_owned(),
        });
    }
    let dim = i32::try_from(embedding_dim).map_err(|_| StoreError::Backend {
        backend: "graph-schema".to_owned(),
        message: "graph embedding dimension exceeds INTEGER".to_owned(),
    })?;
    let relations = [names.nodes, names.edges, names.documents, names.domains]
        .into_iter()
        .map(|name| qualify(tables, &name))
        .collect::<Result<Vec<_>, StoreError>>()?;
    let node_index = qualify(tables, node_index_table)?;
    let edge_endpoints = qualify(tables, EDGE_ENDPOINTS_TABLE)?;
    let node_docs = qualify(tables, NODE_DOCS_TABLE)?;
    let node_refs = qualify(tables, NODE_REFS_TABLE)?;
    let edge_refs = qualify(tables, EDGE_REFS_TABLE)?;
    // Relation/type/dimension are validated constants. Data remains bind-bound
    // everywhere possible; pgvector requires explicit `TEXT::vector` casts.
    let sql = format!(
        "{} \
         CREATE EXTENSION IF NOT EXISTS vector; \
         CREATE SCHEMA IF NOT EXISTS {}; \
         CREATE TABLE IF NOT EXISTS {} (id VARCHAR PRIMARY KEY, document TEXT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, embedding vector({}) NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()); \
         CREATE TABLE IF NOT EXISTS {} (id VARCHAR PRIMARY KEY, document TEXT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, embedding vector({}) NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()); \
         CREATE TABLE IF NOT EXISTS {} (id VARCHAR PRIMARY KEY, document TEXT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, embedding vector({}) NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()); \
         CREATE TABLE IF NOT EXISTS {} (id VARCHAR PRIMARY KEY, document TEXT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, embedding vector({}) NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()); \
         CREATE TABLE IF NOT EXISTS {} (id VARCHAR PRIMARY KEY, document TEXT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, embedding vector({}) NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()); \
         CREATE TABLE IF NOT EXISTS {} (id VARCHAR PRIMARY KEY, document TEXT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()); \
         CREATE INDEX IF NOT EXISTS \"ix_gke_edge_endpoints_endpoint_id\" ON {} ((metadata->>'endpoint_id')); \
         CREATE INDEX IF NOT EXISTS \"ix_gke_edge_endpoints_edge\" ON {} ((metadata->>'edge_id')); \
         CREATE TABLE IF NOT EXISTS {} (id VARCHAR PRIMARY KEY, document TEXT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()); \
         CREATE INDEX IF NOT EXISTS \"ix_gke_node_docs_node\" ON {} ((metadata->>'node_id')); \
         CREATE INDEX IF NOT EXISTS \"ix_gke_node_docs_doc\" ON {} ((metadata->>'doc_id')); \
         CREATE TABLE IF NOT EXISTS {} (id VARCHAR PRIMARY KEY, document TEXT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()); \
         CREATE INDEX IF NOT EXISTS \"ix_gke_node_refs_node\" ON {} ((metadata->>'node_id')); \
         CREATE INDEX IF NOT EXISTS \"ix_gke_node_refs_doc\" ON {} ((metadata->>'doc_id')); \
         CREATE TABLE IF NOT EXISTS {} (id VARCHAR PRIMARY KEY, document TEXT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()); \
         CREATE INDEX IF NOT EXISTS \"ix_gke_edge_refs_edge\" ON {} ((metadata->>'edge_id')); \
         CREATE INDEX IF NOT EXISTS \"ix_gke_edge_refs_doc\" ON {} ((metadata->>'doc_id')); \
         CREATE TABLE IF NOT EXISTS {} (namespace TEXT NOT NULL,collection TEXT NOT NULL,id TEXT NOT NULL,document TEXT NULL,metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,embedding vector NOT NULL,created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),PRIMARY KEY(namespace,collection,id)); \
         CREATE INDEX IF NOT EXISTS \"idx_gke_vector_collection_lookup\" ON {} (namespace,collection); \
         CREATE TABLE IF NOT EXISTS {} (namespace VARCHAR NOT NULL DEFAULT 'default', entity_kind VARCHAR NOT NULL, entity_id VARCHAR NOT NULL, document TEXT NOT NULL, metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb, source_fingerprint VARCHAR NOT NULL, revision BIGINT NOT NULL DEFAULT 0, materialization_status VARCHAR NOT NULL DEFAULT 'pending', updated_at_ms BIGINT NOT NULL, PRIMARY KEY(namespace, entity_kind, entity_id)); \
         CREATE INDEX IF NOT EXISTS \"idx_gke_stage1_projections_namespace_status\" ON {} (namespace, materialization_status, updated_at_ms);",
        schema_sql(tables),
        tables.quoted_schema,
        relations[0],
        dim,
        relations[1],
        dim,
        relations[2],
        dim,
        relations[3],
        dim,
        node_index,
        dim,
        edge_endpoints,
        edge_endpoints,
        edge_endpoints,
        node_docs,
        node_docs,
        node_docs,
        node_refs,
        node_refs,
        node_refs,
        edge_refs,
        edge_refs,
        edge_refs,
        tables.vector_collection_records,
        tables.vector_collection_records,
        tables.stage1_projections,
        tables.stage1_projections,
    );
    let scoped_relations = vec![
        relations[0].clone(),
        relations[1].clone(),
        relations[2].clone(),
        relations[3].clone(),
        edge_endpoints,
        node_docs,
        node_refs,
        edge_refs,
    ];
    Ok(GraphSchemaPlan {
        sql,
        scoped_relations,
    })
}

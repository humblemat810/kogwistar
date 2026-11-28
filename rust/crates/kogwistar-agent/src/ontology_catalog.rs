//! Rust projection of `kogwistar/agent/ontology.py`.
//! Catalog records remain a serving projection; package data stays authoritative.

use crate::providers::Provider;
use kogwistar_contracts::{OntologyDescriptorV1, OntologyPackageV1};
use kogwistar_store::{
    NamedProjectionCas, NamedProjectionWrite, ProjectionReadStore, ProjectionWriteStore, StoreError,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use thiserror::Error;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct OntologyCatalogEntryV1 {
    pub logical_id: String,
    pub provider_id: String,
    pub provider_local_id: String,
    pub kind: String,
    pub name: String,
    pub provider_version: String,
    pub summary: String,
    pub version: String,
    pub source_fingerprint: String,
    #[serde(default = "default_revision")]
    pub revision: i64,
    #[serde(default)]
    pub group_ids: Vec<String>,
    #[serde(default)]
    pub group_parent_ids: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub aliases: Vec<String>,
    #[serde(default)]
    pub required_capabilities: Vec<String>,
    #[serde(default)]
    pub scope: Option<String>,
    pub tenant_id: Option<String>,
    pub project_id: Option<String>,
    pub semantic_ready: bool,
    pub metadata: Value,
}

fn default_revision() -> i64 {
    1
}

#[derive(Debug, Error)]
pub enum OntologyCatalogError {
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Serialization(#[from] serde_json::Error),
    #[error("stale ontology catalog revision: {0}")]
    StaleRevision(String),
    #[error("ontology catalog revision content collision: {0}")]
    RevisionCollision(String),
    #[error("ontology catalog projection changed concurrently: {0}")]
    ConcurrentUpdate(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct OntologyCatalogSearchResultV1 {
    pub entry: OntologyCatalogEntryV1,
    pub score: f64,
}

#[derive(Clone, Debug)]
pub struct OntologyCatalogProvider {
    package: OntologyPackageV1,
    pub provider_id: String,
    pub provider_version: String,
    tenant_id: Option<String>,
    project_id: Option<String>,
}

impl OntologyCatalogProvider {
    pub fn new(
        package: OntologyPackageV1,
        tenant_id: Option<String>,
        project_id: Option<String>,
    ) -> Self {
        let provider_id = format!("ontology:{}", package.manifest.ontology_id);
        let provider_version = package.manifest.version.clone();
        Self {
            package,
            provider_id,
            provider_version,
            tenant_id,
            project_id,
        }
    }

    /// Mirrors Python `OntologyCatalogProvider.catalog_entries` projection.
    // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#catalog_entries; python=kogwistar/agent/ontology.py#OntologyCatalogProvider.catalog_entries; fixture=contracts/ontology/fixtures/ontology-package-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_provider_projects_python_compatible_catalog_fields; python_test=tests/ontology/test_ontology_contracts.py#test_ontology_provider_ingest_persists_and_reloads_shared_fixture
    pub fn catalog_entries(&self) -> Vec<OntologyCatalogEntryV1> {
        self.package
            .descriptors
            .iter()
            .map(|descriptor| {
                let (descriptor_id, kind, name, summary, aliases) = match descriptor {
                    OntologyDescriptorV1::Property {
                        descriptor_id,
                        name,
                        summary,
                        aliases,
                        ..
                    } => (descriptor_id, "ontology_property", name, summary, aliases),
                    OntologyDescriptorV1::Class {
                        descriptor_id,
                        name,
                        summary,
                        aliases,
                        ..
                    } => (descriptor_id, "ontology_class", name, summary, aliases),
                    OntologyDescriptorV1::Relation {
                        descriptor_id,
                        name,
                        summary,
                        aliases,
                        ..
                    } => (descriptor_id, "ontology_relation", name, summary, aliases),
                    OntologyDescriptorV1::EdgeShape {
                        descriptor_id,
                        name,
                        summary,
                        aliases,
                        ..
                    } => (descriptor_id, "ontology_edge_shape", name, summary, aliases),
                };
                OntologyCatalogEntryV1 {
                    logical_id: format!("{}:{descriptor_id}", self.package.manifest.ontology_id),
                    provider_id: self.provider_id.clone(),
                    provider_local_id: descriptor_id.clone(),
                    kind: kind.to_owned(),
                    name: name.clone(),
                    provider_version: self.provider_version.clone(),
                    summary: summary.clone(),
                    version: self.package.manifest.version.clone(),
                    source_fingerprint: self.package.manifest.content_sha256.clone(),
                    revision: 1,
                    group_ids: Vec::new(),
                    group_parent_ids: Vec::new(),
                    tags: Vec::new(),
                    aliases: aliases.clone(),
                    required_capabilities: Vec::new(),
                    scope: None,
                    tenant_id: self.tenant_id.clone(),
                    project_id: self.project_id.clone(),
                    semantic_ready: false,
                    metadata: json!({
                        "ontology_id": self.package.manifest.ontology_id,
                        "ontology_version": self.package.manifest.version,
                        "ontology_digest": self.package.manifest.content_sha256,
                        "descriptor_kind": kind,
                        "descriptor_id": descriptor_id,
                    }),
                }
            })
            .collect()
    }

    /// Materialize entries using the existing backend-neutral projection CAS.
    /// Python: `OntologyCatalogProvider.ingest` and `DurableCatalogStore`.
    // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#ingest; python=kogwistar/agent/ontology.py#OntologyCatalogProvider.ingest; fixture=contracts/ontology/fixtures/ontology-package-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_provider_ingest_writes_python_catalog_rows; python_test=tests/ontology/test_ontology_contracts.py#test_ontology_provider_ingest_persists_and_reloads_shared_fixture
    pub async fn ingest<S>(
        &self,
        store: &S,
    ) -> Result<Vec<OntologyCatalogEntryV1>, OntologyCatalogError>
    where
        S: ProjectionReadStore + ProjectionWriteStore,
    {
        let namespace =
            scoped_projection_namespace(self.tenant_id.as_deref(), self.project_id.as_deref());
        let entries = self.catalog_entries();
        for entry in &entries {
            let rows = store.named_projections(&namespace).await?;
            let (mut history, revision_rows) = stored_catalog_history(&rows, &entry.logical_id)?;
            history.sort_by_key(|item| item.revision);
            if let Some(latest) = history.last() {
                if entry.revision < latest.revision {
                    return Err(OntologyCatalogError::StaleRevision(
                        entry.logical_id.clone(),
                    ));
                }
                if entry.revision == latest.revision && entry != latest {
                    return Err(OntologyCatalogError::RevisionCollision(
                        entry.logical_id.clone(),
                    ));
                }
            }

            let revision_key = catalog_revision_key(&entry.logical_id, entry.revision);
            let revision_row = revision_rows.iter().find(|row| row.key == revision_key);
            if let Some(row) = revision_row {
                let stored: OntologyCatalogEntryV1 = serde_json::from_value(
                    row.payload.get("entry").cloned().unwrap_or(Value::Null),
                )?;
                if stored != *entry {
                    return Err(OntologyCatalogError::RevisionCollision(
                        entry.logical_id.clone(),
                    ));
                }
            }

            let pointer_key = catalog_current_key(&entry.logical_id);
            let pointer_row = store.named_projection(&namespace, &pointer_key).await?;
            let already_current = pointer_row.as_ref().is_some_and(|row| {
                row.materialization_status != "retired"
                    && row.payload.get("current_revision").and_then(Value::as_i64)
                        == Some(entry.revision)
            });
            if already_current {
                continue;
            }

            let revision_payload = json!({
                "record_kind": "catalog_revision",
                "logical_id": entry.logical_id,
                "entry": entry,
                "entry_fingerprint": catalog_entry_fingerprint(entry),
            });
            let pointer_payload = json!({
                "record_kind": "catalog_current",
                "logical_id": entry.logical_id,
                "current_revision": entry.revision,
                "revision_key": revision_key,
            });
            let mut updates = Vec::with_capacity(2);
            if revision_row.is_none() {
                updates.push(NamedProjectionCas {
                    namespace: namespace.clone(),
                    key: revision_key,
                    expected_last_authoritative_seq: None,
                    expected_last_materialized_seq: None,
                    projection: named_projection_write(revision_payload, entry.revision),
                });
            }
            updates.push(NamedProjectionCas {
                namespace: namespace.clone(),
                key: pointer_key,
                expected_last_authoritative_seq: pointer_row
                    .as_ref()
                    .map(|row| row.last_authoritative_seq),
                expected_last_materialized_seq: pointer_row
                    .as_ref()
                    .map(|row| row.last_materialized_seq),
                projection: named_projection_write(pointer_payload, entry.revision),
            });
            if !store.compare_and_swap_named_projections(updates).await? {
                return Err(OntologyCatalogError::ConcurrentUpdate(
                    entry.logical_id.clone(),
                ));
            }
        }
        Ok(entries)
    }
}

fn scoped_projection_namespace(tenant_id: Option<&str>, project_id: Option<&str>) -> String {
    fn component(value: Option<&str>) -> String {
        let Some(value) = value else {
            return "global".to_owned();
        };
        let mut encoded = String::new();
        for byte in value.bytes() {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-' | b'~') {
                encoded.push(char::from(byte));
            } else {
                use std::fmt::Write as _;
                let _ = write!(encoded, "%{byte:02X}");
            }
        }
        format!("value:{encoded}")
    }

    format!(
        "agent_catalog:tenant={}:project={}",
        component(tenant_id),
        component(project_id)
    )
}

fn catalog_storage_id(logical_id: &str) -> String {
    format!("{:x}", Sha256::digest(logical_id.as_bytes()))
}

fn catalog_current_key(logical_id: &str) -> String {
    format!("catalog-current:{}", catalog_storage_id(logical_id))
}

fn catalog_revision_key(logical_id: &str, revision: i64) -> String {
    format!(
        "catalog-revision:{}:{revision}",
        catalog_storage_id(logical_id)
    )
}

fn catalog_entry_fingerprint(entry: &OntologyCatalogEntryV1) -> String {
    let value = serde_json::to_value(entry).expect("catalog entry is serializable");
    format!(
        "{:x}",
        Sha256::digest(crate::canonical_json(&value).as_bytes())
    )
}

fn named_projection_write(payload: Value, revision: i64) -> NamedProjectionWrite {
    NamedProjectionWrite {
        payload: payload.as_object().cloned().unwrap_or_default(),
        last_authoritative_seq: revision,
        last_materialized_seq: revision,
        projection_schema_version: 1,
        materialization_status: "ready".to_owned(),
    }
}

fn stored_catalog_history(
    rows: &[kogwistar_store::NamedProjection],
    logical_id: &str,
) -> Result<
    (
        Vec<OntologyCatalogEntryV1>,
        Vec<kogwistar_store::NamedProjection>,
    ),
    serde_json::Error,
> {
    let mut history = Vec::new();
    let mut revisions = Vec::new();
    for row in rows {
        let payload = serde_json::Value::Object(row.payload.clone());
        if payload.get("logical_id").and_then(Value::as_str) != Some(logical_id) {
            continue;
        }
        match payload.get("record_kind").and_then(Value::as_str) {
            Some("catalog_revision") => {
                let entry: OntologyCatalogEntryV1 =
                    serde_json::from_value(payload.get("entry").cloned().unwrap_or(Value::Null))?;
                history.push(entry);
                revisions.push(row.clone());
            }
            Some("catalog_current") => {}
            _ => {
                if let Some(entries) = payload.get("history").and_then(Value::as_array) {
                    for value in entries {
                        history.push(serde_json::from_value(value.clone())?);
                    }
                } else if let Some(value) = payload.get("entry") {
                    history.push(serde_json::from_value(value.clone())?);
                }
            }
        }
    }
    Ok((history, revisions))
}

impl Provider for OntologyCatalogProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }
}

/// Mirrors `CatalogStore.search`'s semantic candidate boundary: authorization
/// runs before the optional ranker, and only semantically indexed entries rank.
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#rank_semantic_candidates; python=kogwistar/agent/catalog.py#CatalogStore.search; fixture=contracts/ontology/fixtures/ontology-package-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_catalog_acl_filters_candidates_before_semantic_ranking; python_test=tests/ontology/test_ontology_contracts.py#test_catalog_acl_filters_before_semantic_ranking
pub fn rank_semantic_candidates<Acl, Ranker>(
    entries: &[OntologyCatalogEntryV1],
    query: &str,
    principal: &str,
    acl: Acl,
    ranker: Ranker,
) -> Vec<OntologyCatalogSearchResultV1>
where
    Acl: Fn(&OntologyCatalogEntryV1, &str) -> bool,
    Ranker: FnOnce(&str, &[OntologyCatalogEntryV1]) -> BTreeMap<String, f64>,
{
    let candidates: Vec<_> = entries
        .iter()
        .filter(|entry| entry.semantic_ready && acl(entry, principal))
        .cloned()
        .collect();
    let scores = ranker(query.trim(), &candidates);
    let mut results: Vec<_> = candidates
        .into_iter()
        .filter_map(|entry| {
            let score = scores.get(&entry.logical_id).copied()?;
            (score.is_finite() && score > 0.0)
                .then_some(OntologyCatalogSearchResultV1 { entry, score })
        })
        .collect();
    results.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.entry.logical_id.cmp(&right.entry.logical_id))
    });
    results
}

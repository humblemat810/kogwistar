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
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

pub type CatalogSemanticRanker =
    dyn Fn(&str, &[OntologyCatalogEntryV1]) -> Result<BTreeMap<String, f64>, String>;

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
    #[serde(default, flatten)]
    pub extra: BTreeMap<String, Value>,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CatalogSearchMode {
    Lexical,
    Bm25,
    Semantic,
}

#[derive(Clone, Copy, Debug)]
pub struct CatalogSearchOptions<'a> {
    pub principal: &'a str,
    pub scope: Option<&'a str>,
    pub tenant_id: Option<&'a str>,
    pub project_id: Option<&'a str>,
    pub acl_enabled: bool,
    pub mode: CatalogSearchMode,
    pub limit: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct CatalogBrowseOptions<'a> {
    pub principal: &'a str,
    pub scope: Option<&'a str>,
    pub tenant_id: Option<&'a str>,
    pub project_id: Option<&'a str>,
    pub acl_enabled: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct CatalogGroupTreeOptions<'a> {
    pub principal: &'a str,
    pub scope: Option<&'a str>,
    pub tenant_id: Option<&'a str>,
    pub project_id: Option<&'a str>,
    pub acl_enabled: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct CatalogGroupV1 {
    pub group_id: String,
    pub name: String,
    #[serde(default)]
    pub parent_ids: Vec<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub project_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CatalogSearchResultV1 {
    pub entry: OntologyCatalogEntryV1,
    pub score: f64,
    pub match_kind: String,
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
                    extra: BTreeMap::new(),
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

/// Retire current durable entries for a provider while preserving revision history.
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#remove_durable_catalog_provider; python=kogwistar/agent/catalog.py#DurableCatalogStore.remove_provider; fixture=contracts/ontology/fixtures/ontology-package-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_catalog_durable_history_matches_python_scope_and_acl_contract; python_test=tests/ontology/test_ontology_contracts.py#test_durable_catalog_history_keeps_acl_visible_revisions_after_provider_removal
pub async fn remove_durable_catalog_provider<S>(
    store: &S,
    store_tenant_id: Option<&str>,
    store_project_id: Option<&str>,
    provider_id: &str,
    provider_version: Option<&str>,
    lifecycle_token: Option<&str>,
) -> Result<Vec<String>, OntologyCatalogError>
where
    S: ProjectionReadStore + ProjectionWriteStore,
{
    let namespace = scoped_projection_namespace(store_tenant_id, store_project_id);
    let rows = store.named_projections(&namespace).await?;
    let entries = current_catalog_entries(&rows)?;
    let removed: Vec<_> = entries
        .into_iter()
        .filter(|entry| {
            entry.provider_id == provider_id
                && provider_version.is_none_or(|version| entry.provider_version == version)
                && lifecycle_token.is_none_or(|token| {
                    entry
                        .metadata
                        .get("provider_lifecycle_token")
                        .and_then(Value::as_str)
                        == Some(token)
                })
        })
        .collect();

    for entry in &removed {
        let pointer_key = catalog_current_key(&entry.logical_id);
        if let Some(row) = store.named_projection(&namespace, &pointer_key).await? {
            let mut payload = row.payload.clone();
            payload.insert("record_kind".to_owned(), json!("catalog_current"));
            payload.insert("logical_id".to_owned(), json!(entry.logical_id));
            payload.insert("current_revision".to_owned(), Value::Null);
            let projection = NamedProjectionWrite {
                payload,
                last_authoritative_seq: row.last_authoritative_seq.max(1),
                last_materialized_seq: row.last_materialized_seq.max(1),
                projection_schema_version: 1,
                materialization_status: "retired".to_owned(),
            };
            if !store
                .compare_and_swap_named_projection(
                    &namespace,
                    &pointer_key,
                    Some(row.last_authoritative_seq),
                    Some(row.last_materialized_seq),
                    projection,
                )
                .await?
            {
                return Err(OntologyCatalogError::ConcurrentUpdate(
                    entry.logical_id.clone(),
                ));
            }
            continue;
        }

        if let Some(row) = store
            .named_projection(&namespace, &entry.logical_id)
            .await?
        {
            let mut payload = row.payload.clone();
            payload.insert("entry".to_owned(), Value::Null);
            let revision = row.last_authoritative_seq.max(1);
            let projection = NamedProjectionWrite {
                payload,
                last_authoritative_seq: revision,
                last_materialized_seq: revision,
                projection_schema_version: 1,
                materialization_status: "ready".to_owned(),
            };
            if !store
                .compare_and_swap_named_projection(
                    &namespace,
                    &entry.logical_id,
                    Some(row.last_authoritative_seq),
                    Some(row.last_materialized_seq),
                    projection,
                )
                .await?
            {
                return Err(OntologyCatalogError::ConcurrentUpdate(
                    entry.logical_id.clone(),
                ));
            }
        }
    }

    Ok(removed.into_iter().map(|entry| entry.logical_id).collect())
}

/// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#scoped_projection_namespace; python=kogwistar/agent/catalog.py#scoped_projection_namespace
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

/// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#catalog_entry_fingerprint; python=kogwistar/agent/catalog.py#catalog_entry_fingerprint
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

/// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#OntologyCatalogProvider; python=kogwistar/agent/ontology.py#OntologyCatalogProvider
impl Provider for OntologyCatalogProvider {
    fn provider_id(&self) -> &str {
        &self.provider_id
    }
}

/// Mirrors Python's semantic candidate boundary for callers with pre-filtered entries.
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

/// Search an already loaded catalog snapshot with Python `CatalogStore.search`
/// matching rules. Scope and ACL checks run before any optional semantic ranker.
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#search_catalog_entries; python=kogwistar/agent/catalog.py#CatalogStore.search; fixture=contracts/ontology/fixtures/ontology-package-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_catalog_acl_filters_candidates_before_semantic_ranking; python_test=tests/ontology/test_ontology_contracts.py#test_catalog_acl_filters_before_semantic_ranking
pub fn search_catalog_entries<Acl>(
    entries: &[OntologyCatalogEntryV1],
    query: &str,
    options: &CatalogSearchOptions<'_>,
    acl: &Acl,
    semantic_ranker: Option<&CatalogSemanticRanker>,
) -> Vec<CatalogSearchResultV1>
where
    Acl: Fn(&OntologyCatalogEntryV1, &str) -> bool,
{
    if options.limit == 0 {
        return Vec::new();
    }
    let query = query.trim().to_lowercase();
    if query.is_empty() {
        return Vec::new();
    }

    let visible: Vec<_> = entries
        .iter()
        .filter(|entry| catalog_entry_visible(entry, options, acl))
        .cloned()
        .collect();

    if options.mode == CatalogSearchMode::Semantic
        && let Some(ranker) = semantic_ranker
    {
        let candidates: Vec<_> = visible
            .iter()
            .filter(|entry| entry.semantic_ready)
            .cloned()
            .collect();
        if let Ok(scores) = ranker(&query, &candidates) {
            let mut ranked: Vec<_> = candidates
                .into_iter()
                .filter_map(|entry| {
                    let score = scores.get(&entry.logical_id).copied()?;
                    (score.is_finite() && score > 0.0).then_some(CatalogSearchResultV1 {
                        entry,
                        score,
                        match_kind: "semantic".to_owned(),
                    })
                })
                .collect();
            if !ranked.is_empty() {
                sort_catalog_results(&mut ranked);
                ranked.truncate(options.limit);
                return ranked;
            }
        }
    }

    let lexical_mode = match options.mode {
        CatalogSearchMode::Bm25 | CatalogSearchMode::Semantic => CatalogSearchMode::Bm25,
        CatalogSearchMode::Lexical => CatalogSearchMode::Lexical,
    };
    let token_sets: Vec<_> = visible.iter().map(catalog_entry_tokens).collect();
    let mut document_frequency = BTreeMap::<String, usize>::new();
    for tokens in &token_sets {
        for token in tokens {
            *document_frequency.entry(token.clone()).or_default() += 1;
        }
    }
    let average_length = if token_sets.is_empty() {
        1.0
    } else {
        token_sets.iter().map(BTreeSet::len).sum::<usize>() as f64 / token_sets.len() as f64
    };
    let query_tokens = catalog_tokens(&query);
    let mut results = Vec::new();

    for (entry, tokens) in visible.iter().zip(&token_sets) {
        let names = [entry.logical_id.to_lowercase(), entry.name.to_lowercase()];
        let aliases = catalog_entry_aliases(entry);
        let searchable: Vec<&str> = names
            .iter()
            .map(String::as_str)
            .chain(aliases.iter().map(String::as_str))
            .collect();

        let exact = searchable.iter().any(|value| *value == query);
        if exact {
            results.push(catalog_result(entry, 1.0, "exact"));
            continue;
        }
        if searchable.iter().any(|value| value.starts_with(&query)) {
            results.push(catalog_result(entry, 0.8, "prefix"));
            continue;
        }

        let overlap = tokens.intersection(&query_tokens).count();
        if overlap > 0 {
            if lexical_mode == CatalogSearchMode::Bm25 {
                let document_length = tokens.len().max(1) as f64;
                let mut score = 0.0;
                for term in &query_tokens {
                    if !tokens.contains(term) {
                        continue;
                    }
                    let document_count = document_frequency.get(term).copied().unwrap_or(0);
                    let inverse_document_frequency = (1.0
                        + (visible.len() as f64 - document_count as f64 + 0.5)
                            / (document_count as f64 + 0.5))
                        .ln();
                    let term_frequency = 1.0;
                    let normalization =
                        1.2 * (1.0 - 0.75 + 0.75 * document_length / average_length.max(1.0));
                    score += inverse_document_frequency
                        * (term_frequency * 2.2 / (term_frequency + normalization));
                }
                results.push(catalog_result(entry, score, "bm25"));
            } else {
                results.push(catalog_result(
                    entry,
                    0.5 + overlap as f64 / query_tokens.len().max(1) as f64 / 10.0,
                    "lexical",
                ));
            }
            continue;
        }

        let summary = entry.summary.to_lowercase();
        if searchable.iter().any(|value| value.contains(&query)) || summary.contains(&query) {
            results.push(catalog_result(entry, 0.3, "partial"));
        }
    }

    sort_catalog_results(&mut results);
    results.truncate(options.limit);
    results
}

/// Search the durable catalog projection, reloading its current rows per call.
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#search_durable_catalog_entries; python=kogwistar/agent/catalog.py#DurableCatalogStore.search; fixture=contracts/ontology/fixtures/ontology-package-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_catalog_durable_search_reads_persisted_current_rows_and_checks_scope; python_test=tests/ontology/test_ontology_contracts.py#test_durable_catalog_search_refreshes_and_enforces_store_scope
pub async fn search_durable_catalog_entries<S, Acl>(
    store: &S,
    query: &str,
    store_tenant_id: Option<&str>,
    store_project_id: Option<&str>,
    options: &CatalogSearchOptions<'_>,
    acl: &Acl,
    semantic_ranker: Option<&CatalogSemanticRanker>,
) -> Result<Vec<CatalogSearchResultV1>, OntologyCatalogError>
where
    S: ProjectionReadStore,
    Acl: Fn(&OntologyCatalogEntryV1, &str) -> bool,
{
    if options.tenant_id != store_tenant_id || options.project_id != store_project_id {
        return Ok(Vec::new());
    }
    let namespace = scoped_projection_namespace(store_tenant_id, store_project_id);
    let rows = store.named_projections(&namespace).await?;
    let entries = current_catalog_entries(&rows)?;
    Ok(search_catalog_entries(
        &entries,
        query,
        options,
        acl,
        semantic_ranker,
    ))
}

/// Browse current durable entries with Python `DurableCatalogStore.browse` filtering.
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#browse_durable_catalog_entries; python=kogwistar/agent/catalog.py#DurableCatalogStore.browse; fixture=contracts/golden/catalog-read-surface-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_catalog_durable_browse_matches_shared_v1_fixture; python_test=tests/agent/test_agent_durable_projections.py#test_durable_catalog_browse_matches_shared_v1_fixture
pub async fn browse_durable_catalog_entries<S, Acl>(
    store: &S,
    store_tenant_id: Option<&str>,
    store_project_id: Option<&str>,
    group_id: Option<&str>,
    options: &CatalogBrowseOptions<'_>,
    acl: &Acl,
) -> Result<Vec<OntologyCatalogEntryV1>, OntologyCatalogError>
where
    S: ProjectionReadStore,
    Acl: Fn(&OntologyCatalogEntryV1, &str) -> bool,
{
    if store_tenant_id.is_some_and(|tenant| options.tenant_id != Some(tenant))
        || store_project_id.is_some_and(|project| options.project_id != Some(project))
    {
        return Ok(Vec::new());
    }
    let namespace = scoped_projection_namespace(store_tenant_id, store_project_id);
    let rows = store.named_projections(&namespace).await?;
    let exact_store_scope = store_tenant_id.is_some() || store_project_id.is_some();
    let expected_tenant = if exact_store_scope {
        store_tenant_id
    } else {
        options.tenant_id
    };
    let expected_project = if exact_store_scope {
        store_project_id
    } else {
        options.project_id
    };
    let mut entries: Vec<_> = current_catalog_entries(&rows)?
        .into_iter()
        .filter(|entry| {
            catalog_entry_visible_fields(
                entry,
                options.principal,
                options.scope,
                expected_tenant,
                expected_project,
                options.acl_enabled,
                acl,
            ) && group_id.is_none_or(|group| entry.group_ids.iter().any(|id| id == group))
        })
        .collect();
    entries.sort_by(|left, right| left.logical_id.cmp(&right.logical_id));
    Ok(entries)
}

/// Return revision history with Python `DurableCatalogStore.history` visibility rules.
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#history_durable_catalog_entries; python=kogwistar/agent/catalog.py#DurableCatalogStore.history; fixture=contracts/ontology/fixtures/ontology-package-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_catalog_durable_history_matches_python_scope_and_acl_contract; python_test=tests/ontology/test_ontology_contracts.py#test_durable_catalog_history_keeps_acl_visible_revisions_after_provider_removal
pub async fn history_durable_catalog_entries<S, Acl>(
    store: &S,
    store_tenant_id: Option<&str>,
    store_project_id: Option<&str>,
    logical_id: &str,
    options: &CatalogBrowseOptions<'_>,
    acl: &Acl,
) -> Result<Vec<OntologyCatalogEntryV1>, OntologyCatalogError>
where
    S: ProjectionReadStore,
    Acl: Fn(&OntologyCatalogEntryV1, &str) -> bool,
{
    if store_tenant_id.is_some_and(|tenant| options.tenant_id != Some(tenant))
        || store_project_id.is_some_and(|project| options.project_id != Some(project))
    {
        return Ok(Vec::new());
    }
    let namespace = scoped_projection_namespace(store_tenant_id, store_project_id);
    let rows = store.named_projections(&namespace).await?;
    let exact_store_scope = store_tenant_id.is_some() || store_project_id.is_some();
    let expected_tenant = if exact_store_scope {
        store_tenant_id
    } else {
        options.tenant_id
    };
    let expected_project = if exact_store_scope {
        store_project_id
    } else {
        options.project_id
    };
    let mut revisions = Vec::new();
    let mut legacy_history = Vec::new();
    for row in rows {
        let payload = Value::Object(row.payload.clone());
        if payload.get("record_kind").and_then(Value::as_str) == Some("catalog_revision") {
            let entry: OntologyCatalogEntryV1 =
                serde_json::from_value(payload.get("entry").cloned().unwrap_or(Value::Null))?;
            let row_logical_id = payload
                .get("logical_id")
                .and_then(Value::as_str)
                .unwrap_or(&entry.logical_id);
            if row_logical_id == logical_id {
                revisions.push(entry);
            }
        } else if row.key == logical_id
            && let Some(history) = payload.get("history").and_then(Value::as_array)
        {
            legacy_history = history
                .iter()
                .cloned()
                .map(serde_json::from_value)
                .collect::<Result<Vec<_>, _>>()?;
        }
    }
    let mut history = if revisions.is_empty() {
        legacy_history
    } else {
        revisions.sort_by_key(|entry| entry.revision);
        revisions
    };
    history.retain(|entry| {
        catalog_entry_visible_fields(
            entry,
            options.principal,
            options.scope,
            expected_tenant,
            expected_project,
            options.acl_enabled,
            acl,
        )
    });
    Ok(history)
}

/// Browse durable catalog groups; root selection returns root and direct children only.
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#group_tree_durable_catalog; python=kogwistar/agent/catalog.py#DurableCatalogStore.group_tree; fixture=contracts/golden/catalog-read-surface-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_catalog_durable_group_tree_matches_shared_v1_fixture; python_test=tests/agent/test_agent_durable_projections.py#test_durable_catalog_group_tree_matches_shared_v1_fixture
pub async fn group_tree_durable_catalog<S, GroupAcl>(
    store: &S,
    store_tenant_id: Option<&str>,
    store_project_id: Option<&str>,
    root_id: Option<&str>,
    options: &CatalogGroupTreeOptions<'_>,
    acl: &GroupAcl,
) -> Result<Vec<CatalogGroupV1>, OntologyCatalogError>
where
    S: ProjectionReadStore,
    GroupAcl: Fn(&CatalogGroupV1, &str) -> bool,
{
    if store_tenant_id.is_some_and(|tenant| options.tenant_id != Some(tenant))
        || store_project_id.is_some_and(|project| options.project_id != Some(project))
    {
        return Ok(Vec::new());
    }
    let namespace = scoped_projection_namespace(store_tenant_id, store_project_id);
    let rows = store.named_projections(&namespace).await?;
    let exact_store_scope = store_tenant_id.is_some() || store_project_id.is_some();
    let expected_tenant = if exact_store_scope {
        store_tenant_id
    } else {
        options.tenant_id
    };
    let expected_project = if exact_store_scope {
        store_project_id
    } else {
        options.project_id
    };
    let mut groups = Vec::new();
    for row in rows {
        let Some(value) = row.payload.get("group") else {
            continue;
        };
        let group: CatalogGroupV1 = serde_json::from_value(value.clone())?;
        if catalog_group_visible(&group, options, expected_tenant, expected_project, acl)
            && root_id.is_none_or(|root| {
                group.group_id == root || group.parent_ids.iter().any(|parent| parent == root)
            })
        {
            groups.push(group);
        }
    }
    groups.sort_by(|left: &CatalogGroupV1, right| left.group_id.cmp(&right.group_id));
    Ok(groups)
}

fn catalog_group_visible<Acl>(
    group: &CatalogGroupV1,
    options: &CatalogGroupTreeOptions<'_>,
    expected_tenant: Option<&str>,
    expected_project: Option<&str>,
    acl: &Acl,
) -> bool
where
    Acl: Fn(&CatalogGroupV1, &str) -> bool,
{
    if options.acl_enabled && options.scope.is_none() && group.scope.is_some() {
        return false;
    }
    if options
        .scope
        .is_some_and(|scope| group.scope.as_deref().is_some_and(|value| value != scope))
    {
        return false;
    }
    if options.acl_enabled && expected_tenant.is_none() && group.tenant_id.is_some() {
        return false;
    }
    if expected_tenant.is_some_and(|tenant| group.tenant_id.as_deref() != Some(tenant)) {
        return false;
    }
    if options.acl_enabled && expected_project.is_none() && group.project_id.is_some() {
        return false;
    }
    if expected_project.is_some_and(|project| group.project_id.as_deref() != Some(project)) {
        return false;
    }
    !options.acl_enabled || acl(group, options.principal)
}

fn current_catalog_entries(
    rows: &[kogwistar_store::NamedProjection],
) -> Result<Vec<OntologyCatalogEntryV1>, serde_json::Error> {
    let mut revisions = BTreeMap::<String, Vec<OntologyCatalogEntryV1>>::new();
    let mut current_pointers = BTreeMap::<String, i64>::new();
    let mut legacy_current = BTreeMap::<String, OntologyCatalogEntryV1>::new();

    for row in rows {
        let payload = Value::Object(row.payload.clone());
        let record_kind = payload.get("record_kind").and_then(Value::as_str);
        if let Some(value) = payload.get("entry").filter(|value| value.is_object()) {
            let entry: OntologyCatalogEntryV1 = serde_json::from_value(value.clone())?;
            let logical_id = payload
                .get("logical_id")
                .and_then(Value::as_str)
                .unwrap_or(&entry.logical_id)
                .to_owned();
            if record_kind == Some("catalog_revision") {
                revisions.entry(logical_id).or_default().push(entry);
            } else {
                legacy_current.insert(logical_id, entry);
            }
        }
        if record_kind == Some("catalog_current")
            && row.materialization_status != "retired"
            && let (Some(logical_id), Some(revision)) = (
                payload.get("logical_id").and_then(Value::as_str),
                payload.get("current_revision").and_then(Value::as_i64),
            )
        {
            current_pointers.insert(logical_id.to_owned(), revision);
        }
    }

    let mut current = legacy_current;
    for (logical_id, revision) in current_pointers {
        if let Some(entry) = revisions
            .get(&logical_id)
            .and_then(|entries| entries.iter().find(|entry| entry.revision == revision))
        {
            current.insert(logical_id, entry.clone());
        }
    }
    Ok(current.into_values().collect())
}

fn catalog_entry_visible<Acl>(
    entry: &OntologyCatalogEntryV1,
    options: &CatalogSearchOptions<'_>,
    acl: &Acl,
) -> bool
where
    Acl: Fn(&OntologyCatalogEntryV1, &str) -> bool,
{
    catalog_entry_visible_fields(
        entry,
        options.principal,
        options.scope,
        options.tenant_id,
        options.project_id,
        options.acl_enabled,
        acl,
    )
}

fn catalog_entry_visible_fields<Acl>(
    entry: &OntologyCatalogEntryV1,
    principal: &str,
    scope: Option<&str>,
    tenant_id: Option<&str>,
    project_id: Option<&str>,
    acl_enabled: bool,
    acl: &Acl,
) -> bool
where
    Acl: Fn(&OntologyCatalogEntryV1, &str) -> bool,
{
    let explicitly_global = entry
        .extra
        .get("is_global")
        .and_then(Value::as_bool)
        .unwrap_or(false)
        || entry.metadata.get("visibility").and_then(Value::as_str) == Some("global");
    if acl_enabled && scope.is_none() && entry.scope.is_some() && !explicitly_global {
        return false;
    }
    if scope.is_some_and(|scope| entry.scope.as_deref().is_some_and(|value| value != scope)) {
        return false;
    }
    if acl_enabled && tenant_id.is_none() && entry.tenant_id.is_some() && !explicitly_global {
        return false;
    }
    if tenant_id.is_some_and(|expected| {
        entry.tenant_id.as_deref() != Some(expected)
            && !(entry.tenant_id.is_none() && explicitly_global)
    }) {
        return false;
    }
    if acl_enabled && project_id.is_none() && entry.project_id.is_some() && !explicitly_global {
        return false;
    }
    if project_id.is_some_and(|expected| {
        entry.project_id.as_deref() != Some(expected)
            && !(entry.project_id.is_none() && explicitly_global)
    }) {
        return false;
    }
    !acl_enabled || acl(entry, principal)
}

fn catalog_entry_aliases(entry: &OntologyCatalogEntryV1) -> Vec<String> {
    let mut aliases: Vec<_> = entry
        .aliases
        .iter()
        .map(|alias| alias.to_lowercase())
        .collect();
    match entry.metadata.get("aliases") {
        Some(Value::String(alias)) => aliases.push(alias.to_lowercase()),
        Some(Value::Array(values)) => aliases.extend(values.iter().map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| value.to_string())
                .to_lowercase()
        })),
        _ => {}
    }
    aliases
}

fn catalog_entry_tokens(entry: &OntologyCatalogEntryV1) -> BTreeSet<String> {
    let mut text = vec![entry.name.as_str(), entry.summary.as_str()];
    text.extend(entry.group_ids.iter().map(String::as_str));
    catalog_tokens(&text.join(" "))
}

fn catalog_tokens(text: &str) -> BTreeSet<String> {
    let mut tokens = BTreeSet::new();
    let mut current = String::new();
    for character in text.chars() {
        if character.is_alphanumeric() || matches!(character, '_' | '.' | '-') {
            current.extend(character.to_lowercase());
        } else if !current.is_empty() {
            tokens.insert(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.insert(current);
    }
    tokens
}

fn catalog_result(
    entry: &OntologyCatalogEntryV1,
    score: f64,
    match_kind: &str,
) -> CatalogSearchResultV1 {
    CatalogSearchResultV1 {
        entry: entry.clone(),
        score,
        match_kind: match_kind.to_owned(),
    }
}

fn sort_catalog_results(results: &mut [CatalogSearchResultV1]) {
    results.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.entry.logical_id.cmp(&right.entry.logical_id))
    });
}

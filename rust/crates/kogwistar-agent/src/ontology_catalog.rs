//! Rust projection of `kogwistar/agent/ontology.py`.
//! Catalog records remain a serving projection; package data stays authoritative.

use crate::providers::Provider;
use kogwistar_contracts::{OntologyDescriptorV1, OntologyPackageV1};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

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
    pub aliases: Vec<String>,
    pub tenant_id: Option<String>,
    pub project_id: Option<String>,
    pub semantic_ready: bool,
    pub metadata: Value,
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
    // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-agent/src/ontology_catalog.rs#catalog_entries; python=kogwistar/agent/ontology.py#OntologyCatalogProvider.catalog_entries; fixture=contracts/ontology/fixtures/ontology-package-v1.json; rust_test=rust/crates/kogwistar-agent/tests/ontology_catalog.rs#ontology_provider_projects_python_compatible_catalog_fields; python_test=tests/ontology/test_ontology_contracts.py#test_catalog_acl_filters_before_semantic_ranking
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
                    aliases: aliases.clone(),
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

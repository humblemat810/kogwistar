use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fmt;

pub const ALLOWED_LINEAGE_RELATIONS: [&str; 5] = [
    "references",
    "summarizes",
    "derived_from",
    "has_source_evidence",
    "generated_from",
];
pub const DEFAULT_EXTERNAL_POLICY: &str = "redact";

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    GraphNode,
    GraphEdge,
    Document,
    Collection,
    ExternalResource,
    Opaque,
}

impl ReferenceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GraphNode => "graph_node",
            Self::GraphEdge => "graph_edge",
            Self::Document => "document",
            Self::Collection => "collection",
            Self::ExternalResource => "external_resource",
            Self::Opaque => "opaque",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LifecycleKind {
    Active,
    Redirected,
    Tombstoned,
    Missing,
    #[default]
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionStatus {
    #[default]
    Resolved,
    Unresolved,
    NotLocatable,
    Cycle,
    CrossWorkspace,
    Truncated,
    Redacted,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ViewKind {
    Internal,
    External,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ProvenanceLocatorV1 {
    CharacterSpan {
        start_char: usize,
        end_char: usize,
        #[serde(default = "exclusive_end")]
        end_mode: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        page_number: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source_cluster_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        excerpt: Option<String>,
    },
    PageRegion {
        page_number: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        printed_page_label: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        bbox: Option<Map<String, Value>>,
    },
    TemporalInterval {
        start_ms: u64,
        end_ms: u64,
    },
    StructuralPath {
        path: String,
    },
    Opaque {
        payload: Map<String, Value>,
    },
}

fn exclusive_end() -> String {
    "exclusive".to_owned()
}

impl ProvenanceLocatorV1 {
    fn external_copy(&self) -> Self {
        match self {
            Self::CharacterSpan {
                start_char,
                end_char,
                end_mode,
                page_number,
                source_cluster_id,
                excerpt: _,
            } => Self::CharacterSpan {
                start_char: *start_char,
                end_char: *end_char,
                end_mode: end_mode.clone(),
                page_number: *page_number,
                source_cluster_id: source_cluster_id.clone(),
                excerpt: None,
            },
            other => other.clone(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProvenanceReferenceV1 {
    pub kind: ReferenceKind,
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_space: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_revision_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision_document_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_cluster_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fragment: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub locator: Option<ProvenanceLocatorV1>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_ref: Option<String>,
}

impl ProvenanceReferenceV1 {
    pub fn graph_node(id: impl Into<String>) -> Self {
        Self {
            kind: ReferenceKind::GraphNode,
            id: id.into(),
            workspace_id: None,
            graph_space: None,
            source_revision_id: None,
            revision_document_id: None,
            source_digest: None,
            source_cluster_id: None,
            fragment: None,
            locator: None,
            raw_ref: None,
        }
    }

    pub fn optional_string(&self, key: &str) -> Option<String> {
        match key {
            "workspace_id" => self.workspace_id.clone(),
            "graph_space" => self.graph_space.clone(),
            "source_revision_id" => self.source_revision_id.clone(),
            "revision_document_id" => self.revision_document_id.clone(),
            "source_digest" => self.source_digest.clone(),
            "source_cluster_id" => self.source_cluster_id.clone(),
            "fragment" => self.fragment.clone(),
            _ => None,
        }
    }

    pub fn public_uri(&self) -> Option<String> {
        if self.kind != ReferenceKind::ExternalResource {
            return None;
        }
        let authority = self
            .id
            .strip_prefix("https://")
            .or_else(|| self.id.strip_prefix("http://"))?;
        let host = authority.split(['/', '?', '#']).next().unwrap_or_default();
        if host.is_empty() || host.contains('@') || self.id.chars().any(char::is_whitespace) {
            return None;
        }
        Some(self.id.clone())
    }

    pub fn identity_key(&self, include_locator: bool) -> String {
        let mut payload = json!({
            "kind": self.kind.as_str(),
            "id": self.id,
            "workspace_id": self.workspace_id,
            "graph_space": self.graph_space,
            "source_revision_id": self.source_revision_id,
            "revision_document_id": self.revision_document_id,
            "source_cluster_id": self.source_cluster_id,
        });
        if include_locator && let Some(locator) = &self.locator {
            payload["locator"] = json!(locator);
        }
        serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_owned())
    }

    pub fn external_copy(&self) -> Self {
        let mut projected = self.clone();
        projected.raw_ref = None;
        projected.locator = self
            .locator
            .as_ref()
            .map(ProvenanceLocatorV1::external_copy);
        projected
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProvenanceRecordV1 {
    pub reference: ProvenanceReferenceV1,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    pub metadata: Value,
    pub lifecycle: LifecycleKind,
}

impl ProvenanceRecordV1 {
    pub fn new(
        reference: ProvenanceReferenceV1,
        label: impl Into<String>,
        metadata: Value,
    ) -> Self {
        Self {
            reference,
            label: Some(label.into()),
            metadata,
            lifecycle: LifecycleKind::Active,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProvenanceDocumentV1 {
    pub reference: ProvenanceReferenceV1,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_uri: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProvenanceStepV1 {
    pub from_ref: ProvenanceReferenceV1,
    pub to_ref: ProvenanceReferenceV1,
    pub relation: String,
    pub direct: bool,
}

impl ProvenanceStepV1 {
    pub fn new(
        from_ref: ProvenanceReferenceV1,
        to_ref: ProvenanceReferenceV1,
        relation: impl Into<String>,
    ) -> Self {
        Self {
            from_ref,
            to_ref,
            relation: relation.into(),
            direct: true,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RedactionEventV1 {
    pub event_id: String,
    pub target: ProvenanceReferenceV1,
}

impl RedactionEventV1 {
    pub fn new(event_id: impl Into<String>, target: ProvenanceReferenceV1) -> Self {
        Self {
            event_id: event_id.into(),
            target,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProvenancePrincipal {
    pub principal_id: String,
    pub groups: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub security_scope: Option<String>,
}

impl ProvenancePrincipal {
    pub fn new(principal_id: impl Into<String>) -> Self {
        Self {
            principal_id: principal_id.into(),
            groups: vec![],
            security_scope: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProvenanceItemV1 {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<ProvenanceReferenceV1>,
    pub path: Vec<ProvenanceStepV1>,
    pub status: ResolutionStatus,
    pub lifecycle: LifecycleKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolution_detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safe_label: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_uri: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub redaction_token: Option<String>,
    pub direct: bool,
    pub is_root: bool,
}

impl Default for ProvenanceItemV1 {
    fn default() -> Self {
        Self {
            reference: None,
            path: vec![],
            status: ResolutionStatus::Resolved,
            lifecycle: LifecycleKind::Unknown,
            resolution_detail: None,
            safe_label: None,
            public_uri: None,
            redaction_token: None,
            direct: false,
            is_root: false,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProvenanceViewV1 {
    pub view: ViewKind,
    pub root: ProvenanceReferenceV1,
    pub items: Vec<ProvenanceItemV1>,
    pub visible_source_count: usize,
    pub redacted_source_count: usize,
    pub unresolved_source_count: usize,
    pub truncated: bool,
    pub complete: bool,
    pub policy_version: String,
    pub view_digest: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ProvenanceSnapshot {
    pub records: Vec<ProvenanceRecordV1>,
    pub steps: Vec<ProvenanceStepV1>,
    pub documents: Vec<ProvenanceDocumentV1>,
    pub redaction_events: Vec<RedactionEventV1>,
}

impl ProvenanceSnapshot {
    pub fn new(
        records: Vec<ProvenanceRecordV1>,
        steps: Vec<ProvenanceStepV1>,
        documents: Vec<ProvenanceDocumentV1>,
        redaction_events: Vec<RedactionEventV1>,
    ) -> Self {
        Self {
            records,
            steps,
            documents,
            redaction_events,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ProvenanceError {
    Incomplete(Box<ProvenanceViewV1>),
}

impl fmt::Display for ProvenanceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incomplete(_) => write!(
                formatter,
                "provenance is incomplete for a strict external export"
            ),
        }
    }
}

impl std::error::Error for ProvenanceError {}

pub fn parse_provenance_reference(value: &str) -> ProvenanceReferenceV1 {
    let mut reference = ProvenanceReferenceV1::graph_node(value);
    reference.raw_ref = Some(value.to_owned());
    if value.is_empty()
        || matches!(value, "N/A" | "UNKNOWN")
        || value.chars().any(char::is_whitespace)
    {
        reference.kind = ReferenceKind::Opaque;
        if value.is_empty() {
            reference.id = "N/A".to_owned();
        }
        return reference;
    }
    if value.starts_with("node_id://") {
        reference.kind = ReferenceKind::Opaque;
        return reference;
    }
    if let Some(remainder) = value.strip_prefix("node-id://") {
        let parts: Vec<_> = remainder.split('/').collect();
        if parts.len() >= 4 && parts[parts.len() - 2] == "node" {
            reference.workspace_id = Some(parts[0].to_owned());
            reference.graph_space = Some(parts[1].to_owned());
            reference.id = parts[parts.len() - 1].to_owned();
        } else {
            reference.kind = ReferenceKind::Opaque;
        }
        return reference;
    }
    if let Some(id) = value.strip_prefix("document_collection/") {
        reference.kind = ReferenceKind::Collection;
        reference.id = id.to_owned();
        return reference;
    }
    if let Some(id) = value.strip_prefix("document/") {
        reference.kind = ReferenceKind::Document;
        reference.id = id.to_owned();
        return reference;
    }
    if let Some(remainder) = value.strip_prefix("conversation/") {
        let (id, fragment) = remainder
            .split_once('#')
            .map_or((remainder, None), |(id, fragment)| {
                (id, Some(fragment.to_owned()))
            });
        reference.kind = ReferenceKind::Document;
        reference.id = id.to_owned();
        reference.graph_space = Some("conversation".to_owned());
        reference.fragment = fragment;
        return reference;
    }
    if let Some(id) = value.strip_prefix("workflow/") {
        reference.kind = ReferenceKind::Document;
        reference.id = id.to_owned();
        reference.graph_space = Some("workflow".to_owned());
        return reference;
    }
    if let Some(remainder) = value.strip_prefix("doc://") {
        let (id, fragment) = remainder
            .split_once('#')
            .map_or((remainder, None), |(id, fragment)| {
                (id, Some(fragment.to_owned()))
            });
        if matches!(fragment.as_deref(), Some("UNKNOWN" | "synthetic")) {
            reference.kind = ReferenceKind::Opaque;
            reference.id = value.to_owned();
            return reference;
        }
        reference.kind = ReferenceKind::Document;
        reference.id = id.to_owned();
        reference.source_cluster_id = fragment.clone();
        reference.fragment = fragment;
        return reference;
    }
    let looks_like_scheme = value.split_once(':').is_some_and(|(scheme, _)| {
        !scheme.is_empty()
            && scheme.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '+' | '-' | '.')
            })
    });
    if value.contains("://") || looks_like_scheme {
        reference.kind = ReferenceKind::ExternalResource;
        reference.fragment = value
            .split_once('#')
            .map(|(_, fragment)| fragment.to_owned());
    }
    reference
}

#[derive(Default)]
struct ProjectionState {
    truncated: bool,
    step_count: usize,
    redactions: usize,
}

pub struct ProvenanceResolver {
    snapshot: ProvenanceSnapshot,
    records: HashMap<String, ProvenanceRecordV1>,
    documents: HashMap<String, ProvenanceDocumentV1>,
    redactions: HashMap<String, RedactionEventV1>,
    steps: HashMap<String, Vec<ProvenanceStepV1>>,
    max_depth: usize,
    max_steps: usize,
    policy_version: String,
}

impl ProvenanceResolver {
    pub fn new(snapshot: ProvenanceSnapshot) -> Self {
        Self::with_bounds(snapshot, 8, 64)
    }

    pub fn with_bounds(snapshot: ProvenanceSnapshot, max_depth: usize, max_steps: usize) -> Self {
        let records = snapshot
            .records
            .iter()
            .map(|record| (record.reference.identity_key(false), record.clone()))
            .collect();
        let documents = snapshot
            .documents
            .iter()
            .map(|document| (document.reference.identity_key(false), document.clone()))
            .collect();
        let redactions = snapshot
            .redaction_events
            .iter()
            .map(|event| (event.target.identity_key(false), event.clone()))
            .collect();
        let mut steps: HashMap<String, Vec<ProvenanceStepV1>> = HashMap::new();
        for step in &snapshot.steps {
            if ALLOWED_LINEAGE_RELATIONS.contains(&step.relation.as_str()) {
                steps
                    .entry(step.from_ref.identity_key(false))
                    .or_default()
                    .push(step.clone());
            }
        }
        for values in steps.values_mut() {
            values.sort_by(|left, right| {
                (
                    &left.relation,
                    &left.to_ref.id,
                    left.to_ref.identity_key(true),
                )
                    .cmp(&(
                        &right.relation,
                        &right.to_ref.id,
                        right.to_ref.identity_key(true),
                    ))
            });
        }
        Self {
            snapshot,
            records,
            documents,
            redactions,
            steps,
            max_depth,
            max_steps: max_steps.max(1),
            policy_version: "1".to_owned(),
        }
    }

    pub fn resolve(
        &self,
        root: &ProvenanceReferenceV1,
        principal: &ProvenancePrincipal,
        view: ViewKind,
        require_complete: bool,
    ) -> Result<ProvenanceViewV1, ProvenanceError> {
        let mut state = ProjectionState::default();
        let mut items =
            vec![self.item(root, principal, view, vec![], true, true, None, &mut state)];
        if items[0].status == ResolutionStatus::Resolved {
            let seen = HashSet::from([root.identity_key(false)]);
            self.walk(root, principal, view, vec![], &seen, &mut items, &mut state);
        }
        let visible = items
            .iter()
            .filter(|item| !item.is_root && item.status == ResolutionStatus::Resolved)
            .count();
        let redacted = items
            .iter()
            .filter(|item| !item.is_root && item.status == ResolutionStatus::Redacted)
            .count();
        let unresolved = items
            .iter()
            .filter(|item| {
                !item.is_root
                    && matches!(
                        item.status,
                        ResolutionStatus::Unresolved
                            | ResolutionStatus::NotLocatable
                            | ResolutionStatus::Cycle
                            | ResolutionStatus::CrossWorkspace
                            | ResolutionStatus::Truncated
                    )
            })
            .count();
        let complete = !state.truncated
            && redacted == 0
            && unresolved == 0
            && items[0].status == ResolutionStatus::Resolved;
        let root_projection = if view == ViewKind::Internal {
            root.clone()
        } else {
            items[0].reference.clone().unwrap_or_else(|| {
                let mut redacted = ProvenanceReferenceV1::graph_node("redacted");
                redacted.kind = ReferenceKind::Opaque;
                redacted
            })
        };
        let mut result = ProvenanceViewV1 {
            view,
            root: root_projection,
            items,
            visible_source_count: visible,
            redacted_source_count: redacted,
            unresolved_source_count: unresolved,
            truncated: state.truncated,
            complete,
            policy_version: self.policy_version.clone(),
            view_digest: String::new(),
        };
        let digest_payload = json!({"view": result, "principal": principal});
        result.view_digest = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&digest_payload).unwrap_or_default())
        );
        if require_complete && !complete {
            return Err(ProvenanceError::Incomplete(Box::new(result)));
        }
        Ok(result)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(
        &self,
        source: &ProvenanceReferenceV1,
        principal: &ProvenancePrincipal,
        view: ViewKind,
        path: Vec<ProvenanceStepV1>,
        seen: &HashSet<String>,
        items: &mut Vec<ProvenanceItemV1>,
        state: &mut ProjectionState,
    ) {
        let depth = path.len();
        let key = source.identity_key(false);
        let Some(steps) = self.steps.get(&key).cloned() else {
            return;
        };
        if depth >= self.max_depth {
            if !steps.is_empty() {
                state.truncated = true;
            }
            return;
        }
        for step in steps {
            if state.step_count >= self.max_steps {
                state.truncated = true;
                return;
            }
            let target = step.to_ref.clone();
            let direct = depth == 0;
            let mut projected_step = step.clone();
            projected_step.direct = direct;
            let mut next_path = path.clone();
            next_path.push(projected_step);
            let target_key = target.identity_key(false);
            if seen.contains(&target_key) {
                items.push(self.item(
                    &target,
                    principal,
                    view,
                    next_path,
                    direct,
                    false,
                    Some(ResolutionStatus::Cycle),
                    state,
                ));
                continue;
            }
            if items.iter().any(|item| {
                item.reference.as_ref().is_some_and(|reference| {
                    reference.identity_key(true) == target.identity_key(true)
                })
            }) {
                continue;
            }
            state.step_count += 1;
            let item = self.item(
                &target,
                principal,
                view,
                next_path.clone(),
                direct,
                false,
                None,
                state,
            );
            items.push(item.clone());
            if item.status == ResolutionStatus::Resolved {
                let mut next_seen = seen.clone();
                next_seen.insert(target_key);
                self.walk(
                    &target, principal, view, next_path, &next_seen, items, state,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn item(
        &self,
        reference: &ProvenanceReferenceV1,
        principal: &ProvenancePrincipal,
        view: ViewKind,
        path: Vec<ProvenanceStepV1>,
        direct: bool,
        is_root: bool,
        forced_status: Option<ResolutionStatus>,
        state: &mut ProjectionState,
    ) -> ProvenanceItemV1 {
        let record = self.records.get(&reference.identity_key(false));
        if let Some(record) = record
            && !self.visible(record, principal)
        {
            state.redactions += 1;
            let token = self
                .redactions
                .get(&reference.identity_key(false))
                .map_or_else(
                    || format!("redacted-{redactions}", redactions = state.redactions),
                    |event| event.event_id.clone(),
                );
            return ProvenanceItemV1 {
                status: ResolutionStatus::Redacted,
                redaction_token: Some(token),
                direct,
                is_root,
                ..Default::default()
            };
        }
        let projected = if view == ViewKind::Internal {
            reference.clone()
        } else {
            reference.external_copy()
        };
        if forced_status == Some(ResolutionStatus::Cycle) {
            return ProvenanceItemV1 {
                reference: Some(projected),
                path,
                status: ResolutionStatus::Cycle,
                direct,
                is_root,
                ..Default::default()
            };
        }
        if reference.kind == ReferenceKind::Opaque {
            return ProvenanceItemV1 {
                reference: (view == ViewKind::Internal).then_some(projected),
                path,
                status: ResolutionStatus::NotLocatable,
                direct,
                is_root,
                ..Default::default()
            };
        }
        if let Some(workspace_id) = &reference.workspace_id
            && !self.snapshot.records.is_empty()
        {
            let workspaces: HashSet<_> = self
                .snapshot
                .records
                .iter()
                .filter_map(|record| record.reference.workspace_id.clone())
                .collect();
            if !workspaces.contains(workspace_id) {
                return ProvenanceItemV1 {
                    reference: (view == ViewKind::Internal).then_some(projected),
                    path,
                    status: ResolutionStatus::CrossWorkspace,
                    direct,
                    is_root,
                    ..Default::default()
                };
            }
        }
        if record.is_none()
            && matches!(
                reference.kind,
                ReferenceKind::GraphNode | ReferenceKind::GraphEdge
            )
        {
            return ProvenanceItemV1 {
                reference: (view == ViewKind::Internal).then_some(projected),
                path,
                status: ResolutionStatus::Unresolved,
                lifecycle: LifecycleKind::Missing,
                resolution_detail: Some("reference_missing".to_owned()),
                direct,
                is_root,
                ..Default::default()
            };
        }
        let (status, detail, projected) = self.validate_locator(reference);
        if let Some(status) = status {
            let projected = if view == ViewKind::Internal {
                projected
            } else {
                projected.external_copy()
            };
            return ProvenanceItemV1 {
                reference: Some(projected),
                path,
                status,
                resolution_detail: Some(detail.unwrap_or_default()),
                direct,
                is_root,
                ..Default::default()
            };
        }
        let lifecycle = record.map_or(LifecycleKind::Unknown, |record| record.lifecycle);
        ProvenanceItemV1 {
            reference: Some(projected),
            path: if view == ViewKind::Internal {
                path
            } else {
                vec![]
            },
            lifecycle,
            safe_label: record.and_then(|record| record.label.clone()),
            public_uri: reference.public_uri(),
            direct,
            is_root,
            ..Default::default()
        }
    }

    fn visible(&self, record: &ProvenanceRecordV1, principal: &ProvenancePrincipal) -> bool {
        let metadata = &record.metadata;
        if metadata.get("owner_id").and_then(Value::as_str) == Some(principal.principal_id.as_str())
        {
            return true;
        }
        if metadata.get("projection_visible").and_then(Value::as_bool) == Some(true) {
            return true;
        }
        let visibility = metadata
            .get("visibility")
            .or_else(|| metadata.get("acl_mode"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_ascii_lowercase();
        match visibility.as_str() {
            "public" | "projection" => true,
            "scope" => {
                principal.security_scope.is_some()
                    && metadata.get("security_scope").and_then(Value::as_str)
                        == principal.security_scope.as_deref()
            }
            "shared" => metadata
                .get("shared_with_principals")
                .and_then(Value::as_array)
                .is_some_and(|values| {
                    values
                        .iter()
                        .any(|value| value.as_str() == Some(principal.principal_id.as_str()))
                }),
            "group" => metadata
                .get("shared_with_groups")
                .and_then(Value::as_array)
                .is_some_and(|values| {
                    values.iter().any(|value| {
                        value.as_str().is_some_and(|group| {
                            principal.groups.iter().any(|member| member == group)
                        })
                    })
                }),
            _ => false,
        }
    }

    fn validate_locator(
        &self,
        reference: &ProvenanceReferenceV1,
    ) -> (
        Option<ResolutionStatus>,
        Option<String>,
        ProvenanceReferenceV1,
    ) {
        let Some(ProvenanceLocatorV1::CharacterSpan {
            start_char,
            end_char,
            end_mode: _,
            page_number: _,
            source_cluster_id: _,
            excerpt,
        }) = &reference.locator
        else {
            return (None, None, reference.clone());
        };
        let Some(document) = self.documents.get(&reference.identity_key(false)) else {
            let detail = if reference.source_revision_id.is_some() {
                "source_revision_missing"
            } else {
                "source_document_missing"
            };
            return (
                Some(ResolutionStatus::Unresolved),
                Some(detail.to_owned()),
                reference.clone(),
            );
        };
        if reference.revision_document_id.is_some()
            && document.reference.revision_document_id != reference.revision_document_id
        {
            return (
                Some(ResolutionStatus::Unresolved),
                Some("source_revision_mismatch".to_owned()),
                reference.clone(),
            );
        }
        if reference.source_cluster_id.is_some()
            && document.reference.source_cluster_id != reference.source_cluster_id
        {
            return (
                Some(ResolutionStatus::Unresolved),
                Some("source_cluster_mismatch".to_owned()),
                reference.clone(),
            );
        }
        if let Some(expected_digest) = &reference.source_digest {
            let actual = format!("{:x}", Sha256::digest(document.text.as_bytes()));
            if &actual != expected_digest {
                return (
                    Some(ResolutionStatus::Unresolved),
                    Some("source_digest_mismatch".to_owned()),
                    reference.clone(),
                );
            }
        }
        if *end_char > document.text.chars().count() {
            return (
                Some(ResolutionStatus::Unresolved),
                Some("invalid_span".to_owned()),
                reference.clone(),
            );
        }
        let expected: String = document
            .text
            .chars()
            .skip(*start_char)
            .take(end_char.saturating_sub(*start_char))
            .collect();
        if excerpt.as_ref().is_some_and(|excerpt| excerpt != &expected) {
            return (
                Some(ResolutionStatus::Unresolved),
                Some("excerpt_mismatch".to_owned()),
                reference.clone(),
            );
        }
        let mut projected = reference.clone();
        projected.locator = Some(ProvenanceLocatorV1::CharacterSpan {
            start_char: *start_char,
            end_char: *end_char,
            end_mode: exclusive_end(),
            page_number: match &reference.locator {
                Some(ProvenanceLocatorV1::CharacterSpan { page_number, .. }) => *page_number,
                _ => None,
            },
            source_cluster_id: reference.source_cluster_id.clone(),
            excerpt: Some(expected),
        });
        (None, None, projected)
    }
}

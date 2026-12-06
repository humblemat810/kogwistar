//! Deterministic in-memory Phase 2 storage.
use kogwistar_contracts::EntityEventEnvelope;
use kogwistar_store::{
    AcceptedIndexJobResult, AppendedEvent, AppliedGraphMutation, DistanceMetric, EntityEvent,
    EventPruneStore, EventReadStore, EventWriteStore, GraphAuthorityCapability, GraphEntityKind,
    GraphMutation, GraphMutationBatch, GraphMutationStore, GraphProjectionPageRead,
    GraphProjectionRead, GraphProjectionVectorQuery, GraphProjectionWriteStore, GraphReadStore,
    GraphRecord, GraphScope, GraphWriteStore, IndexJob, IndexJobReadStore, IndexJobWriteStore,
    LaneMessageClaimFilter, LaneMessageFilter, LaneMessageReadStore, LaneMessageWriteStore,
    MetadataFilter, NamedProjection, NamedProjectionCas, NamedProjectionWrite, NewEntityEvent,
    NewIndexJob, NewProjectedLaneMessage, NodeIndexStore, ProjectedLaneMessage,
    ProjectionReadStore, ProjectionWriteStore, ReplayCursor, ServerRun, ServerRunCreate,
    ServerRunEvent, ServerRunReadStore, ServerRunUpdate, ServerRunWriteStore, StoreError,
    StoreResult, VectorCollectionStore, VectorMatch, VectorQuery, WorkflowDesignDelta,
    WorkflowDesignDeltaWrite, WorkflowDesignHistoryReadStore, WorkflowDesignHistoryWriteStore,
    WorkflowDesignSnapshot, WorkflowDesignSnapshotWrite, integer_timestamp, timestamp_i64,
    validate_graph_mutation, validate_graph_mutation_batch, validate_graph_mutation_replay,
};

pub type GraphNodeEdgeVectorSnapshot = (Vec<GraphRecord>, Vec<GraphRecord>, Vec<Vec<VectorMatch>>);

/// Optimistic guard for ACL records read before building a worker graph batch.
/// The guarded records are compared again under the store write lock.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphAclSnapshot {
    pub scope: GraphScope,
    pub truth_graph: String,
    pub target_entity_ids: Vec<String>,
    pub records: Vec<GraphRecord>,
}
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, RwLock};

mod documents;
mod events;
mod graph;
mod graph_projection;
mod projections;
mod queue;
mod recorded_runtime;
mod runs;
mod vector_index;
pub use recorded_runtime::{GraphProjectionExpectation, ProviderEventPublicationCommit};

/// Cloned handles share one process-local writer lock and volatile state. A new
/// store starts empty; state is not persisted across process or store lifetimes.
/// This backend provides no cross-process coordination or durable transactions.
#[derive(Clone, Debug, Default)]
pub struct InMemoryStore {
    state: Arc<RwLock<State>>,
}
#[derive(Clone, Debug, Default)]
struct State {
    namespaces: BTreeMap<String, NamespaceState>,
    vector_collections: BTreeMap<(String, String), Vec<GraphRecord>>,
    graph_projections: BTreeMap<GraphScope, GraphProjectionState>,
    workflow_design_snapshots: BTreeMap<(String, i64), WorkflowDesignSnapshot>,
    workflow_design_deltas: BTreeMap<(String, i64), WorkflowDesignDelta>,
    server_runs: BTreeMap<String, ServerRun>,
    server_run_events: BTreeMap<String, Vec<ServerRunEvent>>,
    index_jobs: BTreeMap<String, IndexJob>,
    lane_messages: BTreeMap<String, ProjectedLaneMessage>,
    next_claim_token: i64,
}

fn enqueue_index_job_into_state(state: &mut State, job: NewIndexJob) -> String {
    let now = now_seconds();
    let key = job.coalesce_key();
    if let Some(existing) = state.index_jobs.values_mut().find(|row| {
        row.namespace == job.namespace && row.coalesce_key == key && row.status == "PENDING"
    }) {
        if job.op == "DELETE" || existing.op == "DELETE" {
            existing.op = "DELETE".to_owned();
        } else {
            existing.op = job.op;
        }
        existing.payload_json = job.payload_json;
        existing.updated_at = integer_timestamp(now);
        return existing.job_id.clone();
    }
    let job_id = job.job_id.clone();
    state.index_jobs.insert(
        job_id.clone(),
        IndexJob {
            job_id: job.job_id,
            namespace: job.namespace,
            entity_kind: job.entity_kind,
            entity_id: job.entity_id,
            index_kind: job.index_kind,
            coalesce_key: key,
            op: job.op,
            status: "PENDING".to_owned(),
            lease_until: None,
            next_run_at: None,
            max_retries: job.max_retries,
            retry_count: 0,
            last_error: None,
            payload_json: job.payload_json,
            created_at: integer_timestamp(now),
            updated_at: integer_timestamp(now),
            claim_token: None,
            claim_attempts: 0,
            accepted_result_json: None,
            accepted_result_sha256: None,
            accepted_at: None,
        },
    );
    job_id
}

pub(crate) fn apply_graph_mutation_batch_to_state(
    state: &mut State,
    batch: GraphMutationBatch,
) -> StoreResult<Vec<AppliedGraphMutation>> {
    validate_graph_mutation_batch(&batch)?;
    let namespace_name = batch.mutations[0].scope.namespace.clone();
    let mut next_seq = state
        .namespaces
        .get(&namespace_name)
        .map_or(0, |scope| scope.next_event_seq);
    let mut seen = BTreeMap::<String, EntityEvent>::new();
    let mut pending = Vec::<(GraphMutation, EntityEvent)>::new();
    let mut results = Vec::with_capacity(batch.mutations.len());

    for mutation in batch.mutations {
        let existing = state
            .namespaces
            .get(&namespace_name)
            .and_then(|scope| {
                scope
                    .event_seq_by_id
                    .get(&mutation.event_id)
                    .and_then(|seq| scope.events.iter().find(|event| event.seq == *seq))
            })
            .or_else(|| seen.get(&mutation.event_id));
        if let Some(event) = existing {
            validate_graph_mutation_replay(&mutation, event)?;
            results.push(AppliedGraphMutation {
                event: event.clone(),
                inserted: false,
                mutated: false,
            });
            continue;
        }

        next_seq += 1;
        let event = EntityEvent {
            namespace: namespace_name.clone(),
            seq: next_seq,
            event_id: mutation.event_id.clone(),
            entity_kind: mutation.entity_kind.clone(),
            entity_id: mutation.record.id.clone(),
            op: mutation.op.clone(),
            payload: mutation.payload.clone(),
        };
        seen.insert(event.event_id.clone(), event.clone());
        pending.push((mutation, event.clone()));
        results.push(AppliedGraphMutation {
            event,
            inserted: true,
            mutated: true,
        });
    }

    for (mutation, event) in pending {
        let namespace_state = InMemoryStore::scope_mut(state, &namespace_name);
        namespace_state.next_event_seq = event.seq;
        namespace_state
            .event_seq_by_id
            .insert(event.event_id.clone(), event.seq);
        namespace_state.events.push(event);

        let projection = state.graph_projections.entry(mutation.scope).or_default();
        let record_key = (mutation.table, mutation.record.id.clone());
        if !projection.records.contains_key(&record_key) {
            projection.record_order.push(record_key.clone());
        }
        projection.records.insert(record_key, mutation.record);
    }

    for job in batch.index_jobs {
        enqueue_index_job_into_state(state, job);
    }
    Ok(results)
}

#[derive(Clone, Debug, Default)]
struct NamespaceState {
    records: BTreeMap<(String, String), GraphRecord>,
    record_order: Vec<(String, String)>,
    events: Vec<EntityEvent>,
    event_seq_by_id: BTreeMap<String, i64>,
    cursors: BTreeMap<String, i64>,
    next_event_seq: i64,
    projections: BTreeMap<String, NamedProjection>,
}

/// Materialized graph rows are separately keyed by all graph scope fields.
/// Events deliberately remain in `NamespaceState`, matching the authoritative
/// namespace-local event log and idempotency contract.
#[derive(Clone, Debug, Default)]
struct GraphProjectionState {
    records: BTreeMap<(String, String), GraphRecord>,
    record_order: Vec<(String, String)>,
}

fn namespace(ns: &str) -> StoreResult<()> {
    if ns.is_empty() {
        Err(StoreError::EmptyNamespace)
    } else {
        Ok(())
    }
}
fn collection_name(collection: &str) -> StoreResult<()> {
    if collection.trim().is_empty() || collection.contains('\0') {
        Err(StoreError::InvalidIdentifier {
            identifier: "vector collection name",
        })
    } else {
        Ok(())
    }
}
fn graph_kind_name(kind: GraphEntityKind) -> &'static str {
    match kind {
        GraphEntityKind::Node => "node",
        GraphEntityKind::Edge => "edge",
    }
}
fn projection_entity_kind(entity_kind: &str) -> StoreResult<GraphEntityKind> {
    match entity_kind {
        "node" => Ok(GraphEntityKind::Node),
        "edge" => Ok(GraphEntityKind::Edge),
        _ => Err(StoreError::Backend {
            backend: "memory-graph-projection".to_owned(),
            message: "graph projection entity kind must be 'node' or 'edge'".to_owned(),
        }),
    }
}
fn now_seconds() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock before unix epoch")
        .as_secs() as i64
}
fn finite(vector: &[f32]) -> StoreResult<()> {
    if vector.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(StoreError::NonFiniteVector)
    }
}
fn distance(metric: DistanceMetric, query: &[f32], candidate: &[f32]) -> StoreResult<f64> {
    if query.len() != candidate.len() {
        return Err(StoreError::VectorDimensionMismatch {
            expected: query.len(),
            actual: candidate.len(),
        });
    }
    finite(query)?;
    finite(candidate)?;
    match metric {
        DistanceMetric::L2 => Ok(query
            .iter()
            .zip(candidate)
            .map(|(a, b)| {
                let d = f64::from(*a) - f64::from(*b);
                d * d
            })
            .sum::<f64>()
            .sqrt()),
        DistanceMetric::Cosine => {
            let (dot, qn, cn) =
                query
                    .iter()
                    .zip(candidate)
                    .fold((0.0, 0.0, 0.0), |(dot, qn, cn), (a, b)| {
                        let a = f64::from(*a);
                        let b = f64::from(*b);
                        (dot + a * b, qn + a * a, cn + b * b)
                    });
            if qn == 0.0 || cn == 0.0 {
                Err(StoreError::ZeroNormVector)
            } else {
                Ok(1.0 - dot / (qn.sqrt() * cn.sqrt()))
            }
        }
        DistanceMetric::InnerProduct => Ok(-query
            .iter()
            .zip(candidate)
            .map(|(left, right)| f64::from(*left) * f64::from(*right))
            .sum::<f64>()),
    }
}

fn cosine_memory_distance(query: &[f32], candidate: Option<&[f32]>) -> f64 {
    let Some(candidate) = candidate else {
        return 2.0;
    };
    if query.len() != candidate.len() {
        return 2.0;
    }
    let (dot, query_norm, candidate_norm) = query.iter().zip(candidate).fold(
        (0.0, 0.0, 0.0),
        |(dot, query_norm, candidate_norm), (left, right)| {
            let left = f64::from(*left);
            let right = f64::from(*right);
            (
                dot + left * right,
                query_norm + left * left,
                candidate_norm + right * right,
            )
        },
    );
    if query_norm == 0.0 || candidate_norm == 0.0 {
        2.0
    } else {
        1.0 - dot / (query_norm.sqrt() * candidate_norm.sqrt())
    }
}

fn graph_projection_vector_matches(
    projection: Option<&GraphProjectionState>,
    table: &str,
    query: &VectorQuery,
) -> StoreResult<Vec<VectorMatch>> {
    let records = projection
        .into_iter()
        .flat_map(|projection| {
            projection
                .record_order
                .iter()
                .filter(|(record_table, _)| record_table == table)
                .filter_map(|key| projection.records.get(key))
        })
        .filter(|record| query.metadata.matches(&record.metadata))
        .filter(|record| record.embedding.is_some());
    let mut results = match query.metric {
        DistanceMetric::Cosine => records
            .map(|record| VectorMatch {
                record: record.clone(),
                distance: cosine_memory_distance(&query.embedding, record.embedding.as_deref()),
            })
            .collect(),
        DistanceMetric::L2 | DistanceMetric::InnerProduct => records
            .map(|record| {
                let vector = record.embedding.as_deref().expect("filtered embedding");
                distance(query.metric, &query.embedding, vector).map(|distance| VectorMatch {
                    record: record.clone(),
                    distance,
                })
            })
            .collect::<StoreResult<Vec<_>>>()?,
    };
    results.sort_by(|left, right| left.distance.total_cmp(&right.distance));
    results.truncate(query.limit);
    Ok(results)
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock precedes Unix epoch")
        .as_millis() as i64
}

#[cfg(test)]
mod tests {
    use super::*;
    use kogwistar_store::{
        GraphAuthorityCapability, GraphMutation, GraphMutationStore, GraphProjectionRead,
        GraphProjectionVectorQuery, GraphRecord, GraphScope, NewProjectedLaneMessage,
        NodeIndexStore, ProjectionWriteStore, ServerRunReadStore, ServerRunWriteStore,
        ShadowInspectable, VectorCollectionStore,
    };
    use serde_json::{Value, json};
    use std::future::Future;
    use std::pin::pin;
    use std::task::{Context, Poll, Waker};

    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let waker = Waker::noop();
        let mut context = Context::from_waker(waker);
        let mut future = pin!(future);
        loop {
            match future.as_mut().poll(&mut context) {
                Poll::Ready(value) => return value,
                Poll::Pending => std::thread::yield_now(),
            }
        }
    }

    include!("tests/graph_vectors.rs");
    include!("tests/queue_lanes.rs");
    include!("tests/graph_atomicity.rs");
    include!("tests/metadata_events.rs");
}

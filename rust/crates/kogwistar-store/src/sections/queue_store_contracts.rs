// Durable lane-message and embedding-index job contracts. Python parity: kogwistar.messaging.service and engine_core embedding/index workers.
/// Durable derived-index queue row.  Timestamp values deliberately remain JSON
/// values: Python's SQLite queue exposes epoch seconds while PostgreSQL exposes
/// textual `TIMESTAMPTZ` values.  Normalising them here would break the facade
/// contract during the rollback window.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexJob {
    pub job_id: String,
    pub namespace: String,
    pub entity_kind: String,
    pub entity_id: String,
    pub index_kind: String,
    pub coalesce_key: String,
    pub op: String,
    pub status: String,
    pub lease_until: Option<Value>,
    pub next_run_at: Option<Value>,
    pub max_retries: i64,
    pub retry_count: i64,
    pub last_error: Option<String>,
    pub payload_json: Option<String>,
    pub created_at: Value,
    pub updated_at: Value,
    pub claim_token: Option<String>,
    pub claim_attempts: i64,
    pub accepted_result_json: Option<String>,
    pub accepted_result_sha256: Option<String>,
    pub accepted_at: Option<Value>,
}

/// Minimal queue context passed to result-provider callbacks.
///
/// Unlike [`IndexJob`], this type intentionally carries no lease token,
/// acknowledgement state, retry counters, or accepted-result fields. Queue
/// authority stays with the worker while providers receive only work context.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct IndexJobProviderInput {
    pub schema_version: u32,
    pub job_id: String,
    pub namespace: String,
    pub entity_kind: String,
    pub entity_id: String,
    pub index_kind: String,
    pub coalesce_key: String,
    pub op: String,
    pub payload_json: Option<String>,
}

impl From<&IndexJob> for IndexJobProviderInput {
    fn from(job: &IndexJob) -> Self {
        Self {
            schema_version: 1,
            job_id: job.job_id.clone(),
            namespace: job.namespace.clone(),
            entity_kind: job.entity_kind.clone(),
            entity_id: job.entity_id.clone(),
            index_kind: job.index_kind.clone(),
            coalesce_key: job.coalesce_key.clone(),
            op: job.op.clone(),
            payload_json: job.payload_json.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AcceptedIndexJobResult {
    pub status: String,
    pub result_json: Option<String>,
    pub result_sha256: Option<String>,
    pub accepted_at: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewIndexJob {
    pub job_id: String,
    pub namespace: String,
    pub entity_kind: String,
    pub entity_id: String,
    pub index_kind: String,
    pub op: String,
    pub payload_json: Option<String>,
    pub max_retries: i64,
}

/// Durable lane-message projection.  Lease values deliberately remain JSON
/// values: SQLite exposes epoch seconds; PostgreSQL exposes TIMESTAMPTZ text.
#[derive(Clone, Debug, PartialEq)]
pub struct ProjectedLaneMessage {
    pub message_id: String,
    pub namespace: String,
    pub purpose: String,
    pub inbox_id: String,
    pub conversation_id: String,
    pub recipient_id: String,
    pub sender_id: String,
    pub msg_type: String,
    pub status: String,
    pub seq: i64,
    pub conversation_seq: i64,
    pub claimed_by: Option<String>,
    pub lease_until: Option<Value>,
    pub retry_count: i64,
    pub created_at: i64,
    pub available_at: i64,
    pub run_id: Option<String>,
    pub step_id: Option<String>,
    pub correlation_id: Option<String>,
    pub payload_json: Option<String>,
    pub error_json: Option<String>,
    pub prev_message_id: Option<String>,
    pub next_message_id: Option<String>,
    pub inbox_tail_message_id: Option<String>,
    pub conversation_tail_message_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewProjectedLaneMessage {
    pub message_id: String,
    pub namespace: String,
    pub purpose: String,
    pub inbox_id: String,
    pub conversation_id: String,
    pub recipient_id: String,
    pub sender_id: String,
    pub msg_type: String,
    pub status: String,
    pub created_at: i64,
    pub available_at: i64,
    pub run_id: Option<String>,
    pub step_id: Option<String>,
    pub correlation_id: Option<String>,
    pub payload_json: Option<String>,
    pub error_json: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneMessageFilter {
    pub namespace: Option<String>,
    pub purpose: Option<String>,
    pub inbox_id: Option<String>,
    pub conversation_id: Option<String>,
    pub status: Option<String>,
    pub msg_type: Option<String>,
    pub sender_id: Option<String>,
    pub recipient_id: Option<String>,
    pub correlation_id: Option<String>,
    /// Deliberately accepted but ignored: Python's baseline schema has no
    /// reply_to_message_id column.
    pub reply_to_message_id: Option<String>,
    pub created_at_gte: Option<i64>,
    pub created_at_lte: Option<i64>,
    pub available_at_gte: Option<i64>,
    pub available_at_lte: Option<i64>,
    pub limit: usize,
    pub newest_first: bool,
}

impl Default for LaneMessageFilter {
    fn default() -> Self {
        Self {
            namespace: None,
            purpose: None,
            inbox_id: None,
            conversation_id: None,
            status: None,
            msg_type: None,
            sender_id: None,
            recipient_id: None,
            correlation_id: None,
            reply_to_message_id: None,
            created_at_gte: None,
            created_at_lte: None,
            available_at_gte: None,
            available_at_lte: None,
            limit: 1000,
            newest_first: false,
        }
    }
}

impl LaneMessageFilter {
    pub fn namespace(namespace: impl Into<String>) -> Self {
        Self {
            namespace: Some(namespace.into()),
            limit: 1000,
            ..Self::default()
        }
    }
}

/// Atomic claim constraints for active-run control and other lane consumers.
///
/// Filtering belongs inside the claim transaction.  A caller must not list a
/// candidate and then claim it with a broader filter, or another consumer may
/// win the race and an unrelated message may be claimed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneMessageClaimFilter {
    pub namespace: String,
    pub inbox_id: String,
    pub claimed_by: String,
    pub message_ids: Option<Vec<String>>,
    pub run_id: Option<String>,
    pub msg_type: Option<String>,
    pub recipient_id: Option<String>,
    pub limit: usize,
    pub lease_seconds: i64,
}

pub trait LaneMessageReadStore: Send + Sync {
    fn projected_lane_message(
        &self,
        message_id: &str,
    ) -> impl Future<Output = StoreResult<Option<ProjectedLaneMessage>>> + Send;
    fn projected_lane_messages(
        &self,
        filter: LaneMessageFilter,
    ) -> impl Future<Output = StoreResult<Vec<ProjectedLaneMessage>>> + Send;
}

/// Durable projected lane queue.  `claimed_by` is ownership, not an advisory
/// token: stale workers must be harmless after an expired lease is reclaimed.
pub trait LaneMessageWriteStore: LaneMessageReadStore {
    fn project_lane_message(
        &self,
        row: NewProjectedLaneMessage,
    ) -> impl Future<Output = StoreResult<()>> + Send;
    fn update_projected_lane_message_status(
        &self,
        message_id: &str,
        status: &str,
        error_json: Option<String>,
    ) -> impl Future<Output = StoreResult<()>> + Send;
    /// Changes a lane status only when its current value matches `expected_status`.
    /// Returns false when another worker already performed the transition.
    fn compare_and_set_projected_lane_message_status(
        &self,
        message_id: &str,
        expected_status: &str,
        status: &str,
        error_json: Option<String>,
    ) -> impl Future<Output = StoreResult<bool>> + Send;
    fn update_projected_lane_message_links(
        &self,
        message_id: &str,
        prev_message_id: Option<String>,
        next_message_id: Option<String>,
        inbox_tail_message_id: Option<String>,
        conversation_tail_message_id: Option<String>,
    ) -> impl Future<Output = StoreResult<()>> + Send;
    fn clear_projected_lane_messages(
        &self,
        namespace: &str,
    ) -> impl Future<Output = StoreResult<u64>> + Send;
    fn claim_projected_lane_messages(
        &self,
        namespace: &str,
        inbox_id: &str,
        claimed_by: &str,
        limit: usize,
        lease_seconds: i64,
    ) -> impl Future<Output = StoreResult<Vec<ProjectedLaneMessage>>> + Send;
    fn claim_projected_lane_messages_filtered(
        &self,
        filter: LaneMessageClaimFilter,
    ) -> impl Future<Output = StoreResult<Vec<ProjectedLaneMessage>>> + Send;
    /// Extends only a still-live claim held by `claimed_by`; returns false if
    /// ownership was lost, the lease expired, or the message is no longer claimed.
    fn renew_projected_lane_message_claim(
        &self,
        message_id: &str,
        claimed_by: &str,
        lease_seconds: i64,
    ) -> impl Future<Output = StoreResult<bool>> + Send {
        let _ = (message_id, claimed_by, lease_seconds);
        async {
            Err(StoreError::Backend {
                backend: "lane message store".to_owned(),
                message: "claim renewal is unsupported".to_owned(),
            })
        }
    }
    fn ack_projected_lane_message(
        &self,
        message_id: &str,
        claimed_by: &str,
    ) -> impl Future<Output = StoreResult<()>> + Send;
    fn requeue_projected_lane_message(
        &self,
        message_id: &str,
        claimed_by: &str,
        error_json: Option<String>,
        delay_seconds: i64,
    ) -> impl Future<Output = StoreResult<()>> + Send;
    fn dead_letter_projected_lane_message(
        &self,
        message_id: &str,
        claimed_by: &str,
        error_json: Option<String>,
    ) -> impl Future<Output = StoreResult<()>> + Send;
}

impl NewIndexJob {
    pub fn coalesce_key(&self) -> String {
        let base = format!(
            "{}:{}:{}",
            self.entity_kind, self.entity_id, self.index_kind
        );
        // Document vector jobs can share a canonical ID across workspaces in
        // one namespace; coalescing must retain their independent scope.
        if self.entity_kind == "document"
            && self.index_kind == "document_embedding"
            && let Some(payload) = self.payload_json.as_deref()
            && let Ok(Value::Object(scope)) = serde_json::from_str::<Value>(payload)
            && scope.len() == 2
            && scope.contains_key("workspace_id")
            && scope.contains_key("graph_space")
        {
            let scoped_key = serde_json::to_string(&[
                &scope["workspace_id"],
                &scope["graph_space"],
            ])
            .expect("JSON values serialize");
            return format!("{base}:{scoped_key}");
        }
        base
    }
}

/// Queue reads stay separate from graph/event reads so callers can depend on
/// this capability without gaining queue mutation authority.
pub trait IndexJobReadStore: Send + Sync {
    fn index_jobs(
        &self,
        namespace: Option<&str>,
        status: Option<&str>,
        entity_kind: Option<&str>,
        entity_id: Option<&str>,
        index_kind: Option<&str>,
        limit: usize,
    ) -> impl Future<Output = StoreResult<Vec<IndexJob>>> + Send;
}

/// Restricts a queue claim to explicitly supported job kinds. Implementations
/// must apply this filter inside the same atomic claim operation; claiming
/// broadly and returning unrelated work is not equivalent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndexJobClaimFilter {
    pub namespace: Option<String>,
    pub index_kinds: Vec<String>,
}

/// Durable index-job state machine. `None` token intentionally retains the
/// legacy Python administrative behavior. A supplied token authorizes queue
/// mutations only while it matches the current claim and its lease is live.
pub trait IndexJobWriteStore: IndexJobReadStore {
    fn enqueue_index_job(
        &self,
        job: NewIndexJob,
    ) -> impl Future<Output = StoreResult<String>> + Send;
    fn claim_index_jobs(
        &self,
        limit: usize,
        lease_seconds: i64,
        namespace: Option<&str>,
    ) -> impl Future<Output = StoreResult<Vec<IndexJob>>> + Send;
    /// Atomically claim only jobs matching the supplied index kinds.
    ///
    /// The default fails closed so older stores do not accidentally lease work
    /// they cannot execute.
    fn claim_index_jobs_filtered(
        &self,
        _limit: usize,
        _lease_seconds: i64,
        _filter: IndexJobClaimFilter,
    ) -> impl Future<Output = StoreResult<Vec<IndexJob>>> + Send {
        async {
            Err(StoreError::Backend {
                backend: "index-job-queue".to_owned(),
                message: "filtered index-job claims are not supported by this store".to_owned(),
            })
        }
    }
    fn mark_index_job_done(
        &self,
        job_id: &str,
        claim_token: Option<&str>,
    ) -> impl Future<Output = StoreResult<bool>> + Send;
    fn accept_index_job_result(
        &self,
        job_id: &str,
        claim_token: &str,
        result_json: &str,
        result_sha256: &str,
    ) -> impl Future<Output = StoreResult<AcceptedIndexJobResult>> + Send;
    fn index_job_result(
        &self,
        job_id: &str,
    ) -> impl Future<Output = StoreResult<Option<AcceptedIndexJobResult>>> + Send;
    fn mark_index_job_failed(
        &self,
        job_id: &str,
        error: &str,
        final_: bool,
        claim_token: Option<&str>,
    ) -> impl Future<Output = StoreResult<()>> + Send;
    fn bump_retry_and_requeue(
        &self,
        job_id: &str,
        error: &str,
        next_run_at_seconds: i64,
        claim_token: Option<&str>,
    ) -> impl Future<Output = StoreResult<()>> + Send;
    fn renew_index_job_lease(
        &self,
        job_id: &str,
        claim_token: &str,
        lease_seconds: i64,
    ) -> impl Future<Output = StoreResult<bool>> + Send;
    fn requeue_index_job_at_tail(
        &self,
        job_id: &str,
        payload_json: String,
        delay_seconds: i64,
        claim_token: Option<&str>,
    ) -> impl Future<Output = StoreResult<()>> + Send;
}

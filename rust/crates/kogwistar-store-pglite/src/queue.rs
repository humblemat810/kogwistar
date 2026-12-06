//! Durable queue contracts over PGlite.

use kogwistar_store::{
    AcceptedIndexJobResult, IndexJob, IndexJobClaimFilter, IndexJobReadStore, IndexJobWriteStore,
    LaneMessageClaimFilter, LaneMessageFilter, LaneMessageReadStore, LaneMessageWriteStore,
    NewIndexJob, NewProjectedLaneMessage, ProjectedLaneMessage, StoreError, StoreResult,
};
use serde_json::{Map, Value};

use crate::store::PgliteStore;
use crate::transport::PgliteTransport;

const INDEX_JOB_COLUMNS: &str = "job_id,namespace,entity_kind,entity_id,index_kind,coalesce_key,op,\
status,lease_until::TEXT,next_run_at::TEXT,max_retries::BIGINT,retry_count::BIGINT,last_error,payload_json,\
created_at::TEXT,updated_at::TEXT,claim_token,claim_attempts::BIGINT,accepted_result_json,\
accepted_result_sha256,accepted_at::TEXT";
const INDEX_JOB_RETURN_COLUMNS: &str = "j.job_id,j.namespace,j.entity_kind,j.entity_id,j.index_kind,\
j.coalesce_key,j.op,j.status,j.lease_until::TEXT,j.next_run_at::TEXT,j.max_retries::BIGINT,j.retry_count::BIGINT,\
j.last_error,j.payload_json,j.created_at::TEXT,j.updated_at::TEXT,j.claim_token,j.claim_attempts::BIGINT,\
j.accepted_result_json,j.accepted_result_sha256,j.accepted_at::TEXT";
const LANE_COLUMNS: &str = "message_id,namespace,purpose,inbox_id,conversation_id,recipient_id,sender_id,\
msg_type,status,seq::BIGINT,conversation_seq::BIGINT,claimed_by,lease_until::TEXT,retry_count::BIGINT,\
created_at,available_at,run_id,step_id,correlation_id,payload_json,error_json,prev_message_id,\
next_message_id,inbox_tail_message_id,conversation_tail_message_id";

fn index_job_from_row(row: &Map<String, Value>) -> StoreResult<IndexJob> {
    fn read_text(row: &Map<String, Value>, column: &str) -> String {
        row.get(column)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    }

    Ok(IndexJob {
        job_id: read_text(row, "job_id"),
        namespace: read_text(row, "namespace"),
        entity_kind: read_text(row, "entity_kind"),
        entity_id: read_text(row, "entity_id"),
        index_kind: read_text(row, "index_kind"),
        coalesce_key: read_text(row, "coalesce_key"),
        op: read_text(row, "op"),
        status: read_text(row, "status"),
        lease_until: row.get("lease_until").cloned(),
        next_run_at: row.get("next_run_at").cloned(),
        max_retries: crate::json_i64(row.get("max_retries")),
        retry_count: crate::json_i64(row.get("retry_count")),
        last_error: row
            .get("last_error")
            .and_then(Value::as_str)
            .map(str::to_owned),
        payload_json: row
            .get("payload_json")
            .and_then(Value::as_str)
            .map(str::to_owned),
        created_at: row.get("created_at").cloned().unwrap_or(Value::Null),
        updated_at: row.get("updated_at").cloned().unwrap_or(Value::Null),
        claim_token: row
            .get("claim_token")
            .and_then(Value::as_str)
            .map(str::to_owned),
        claim_attempts: crate::json_i64(row.get("claim_attempts")),
        accepted_result_json: row
            .get("accepted_result_json")
            .and_then(Value::as_str)
            .map(str::to_owned),
        accepted_result_sha256: row
            .get("accepted_result_sha256")
            .and_then(Value::as_str)
            .map(str::to_owned),
        accepted_at: row.get("accepted_at").cloned(),
    })
}

fn index_kind_array(index_kinds: Option<&[String]>) -> Value {
    index_kinds
        .map(serde_json::to_string)
        .transpose()
        .map(|value| value.map(Value::String).unwrap_or(Value::Null))
        .unwrap_or(Value::Null)
}

fn lane_message_from_row(row: &Map<String, Value>) -> StoreResult<ProjectedLaneMessage> {
    fn text(row: &Map<String, Value>, column: &str) -> String {
        row.get(column)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    }

    fn optional_text(row: &Map<String, Value>, column: &str) -> Option<String> {
        row.get(column).and_then(Value::as_str).map(str::to_owned)
    }

    Ok(ProjectedLaneMessage {
        message_id: text(row, "message_id"),
        namespace: text(row, "namespace"),
        purpose: text(row, "purpose"),
        inbox_id: text(row, "inbox_id"),
        conversation_id: text(row, "conversation_id"),
        recipient_id: text(row, "recipient_id"),
        sender_id: text(row, "sender_id"),
        msg_type: text(row, "msg_type"),
        status: text(row, "status"),
        seq: crate::json_i64(row.get("seq")),
        conversation_seq: crate::json_i64(row.get("conversation_seq")),
        claimed_by: optional_text(row, "claimed_by"),
        lease_until: row.get("lease_until").cloned(),
        retry_count: crate::json_i64(row.get("retry_count")),
        created_at: crate::json_i64(row.get("created_at")),
        available_at: crate::json_i64(row.get("available_at")),
        run_id: optional_text(row, "run_id"),
        step_id: optional_text(row, "step_id"),
        correlation_id: optional_text(row, "correlation_id"),
        payload_json: optional_text(row, "payload_json"),
        error_json: optional_text(row, "error_json"),
        prev_message_id: optional_text(row, "prev_message_id"),
        next_message_id: optional_text(row, "next_message_id"),
        inbox_tail_message_id: optional_text(row, "inbox_tail_message_id"),
        conversation_tail_message_id: optional_text(row, "conversation_tail_message_id"),
    })
}

pub(crate) async fn lane_query<T: PgliteTransport>(
    store: &PgliteStore<T>,
    sql: String,
    params: Vec<Value>,
) -> StoreResult<Vec<Map<String, Value>>> {
    store
        .transport()
        .query(&crate::Statement { sql, params })
        .await
        .map_err(|error| StoreError::Backend {
            backend: "pglite-lane-messages".to_owned(),
            message: error.to_string(),
        })
}

impl<T: PgliteTransport> IndexJobReadStore for PgliteStore<T> {
    async fn index_jobs(
        &self,
        namespace: Option<&str>,
        status: Option<&str>,
        entity_kind: Option<&str>,
        entity_id: Option<&str>,
        index_kind: Option<&str>,
        limit: usize,
    ) -> StoreResult<Vec<IndexJob>> {
        let statement = crate::Statement {
            sql: format!(
                "SELECT {INDEX_JOB_COLUMNS} FROM {} \
                 WHERE ($1::TEXT IS NULL OR namespace=$1) \
                   AND ($2::TEXT IS NULL OR status=$2) \
                   AND ($3::TEXT IS NULL OR entity_kind=$3) \
                   AND ($4::TEXT IS NULL OR entity_id=$4) \
                   AND ($5::TEXT IS NULL OR index_kind=$5) \
                 ORDER BY created_at ASC,job_id ASC LIMIT $6::TEXT::BIGINT",
                self.tables().index_jobs
            ),
            params: vec![
                namespace.map_or(Value::Null, |value| Value::String(value.to_owned())),
                status.map_or(Value::Null, |value| Value::String(value.to_owned())),
                entity_kind.map_or(Value::Null, |value| Value::String(value.to_owned())),
                entity_id.map_or(Value::Null, |value| Value::String(value.to_owned())),
                index_kind.map_or(Value::Null, |value| Value::String(value.to_owned())),
                Value::Number(serde_json::Number::from(limit)),
            ],
        };
        let rows =
            self.transport()
                .query(&statement)
                .await
                .map_err(|error| StoreError::Backend {
                    backend: "pglite-index-jobs".to_owned(),
                    message: error.to_string(),
                })?;
        rows.iter().map(index_job_from_row).collect()
    }
}

impl<T: PgliteTransport> IndexJobWriteStore for PgliteStore<T> {
    async fn enqueue_index_job(&self, job: NewIndexJob) -> StoreResult<String> {
        let coalesce_key = job.coalesce_key();
        self.in_transaction(|store| {
            Box::pin(async move {
                store
                    .transport()
                    .query(&crate::Statement {
                        sql: "SELECT pg_advisory_xact_lock(hashtextextended($1::TEXT, $2::TEXT::BIGINT))::TEXT AS locked"
                            .to_owned(),
                        params: vec![
                            Value::String(format!(
                                "index-job\u{1f}{}\u{1f}{}",
                                job.namespace, coalesce_key
                            )),
                            Value::Number(serde_json::Number::from(2)),
                        ],
                    })
                    .await
                    .map_err(|error| StoreError::Backend {
                        backend: "pglite-index-jobs".to_owned(),
                        message: error.to_string(),
                    })?;
                let row = store
                    .transport()
                    .query(&crate::Statement {
                        sql: format!(
                            "SELECT job_id FROM {} \
                             WHERE namespace=$1 AND coalesce_key=$2 AND status='PENDING' FOR UPDATE",
                            store.tables().index_jobs
                        ),
                        params: vec![
                            Value::String(job.namespace.clone()),
                            Value::String(coalesce_key.clone()),
                        ],
                    })
                    .await
                    .map_err(|error| StoreError::Backend {
                        backend: "pglite-index-jobs".to_owned(),
                        message: error.to_string(),
                    })?;
                if let Some(existing) = row.first().and_then(|value| {
                    value.get("job_id").and_then(Value::as_str).map(str::to_owned)
                }) {
                    store
                        .transport()
                        .query(&crate::Statement {
                            sql: format!(
                                "UPDATE {} SET op=CASE WHEN $1='DELETE' OR op='DELETE' THEN 'DELETE' ELSE $1 END, \
                                 payload_json=$2,updated_at=NOW() WHERE job_id=$3 RETURNING job_id",
                                store.tables().index_jobs
                            ),
                            params: vec![
                                Value::String(job.op.clone()),
                                job.payload_json.clone().map_or(Value::Null, Value::String),
                                Value::String(existing.clone()),
                            ],
                        })
                        .await
                        .map_err(|error| StoreError::Backend {
                            backend: "pglite-index-jobs".to_owned(),
                            message: error.to_string(),
                        })?;
                    return Ok(existing);
                }

                let inserted = store
                    .transport()
                    .query(&crate::Statement {
                        sql: format!(
                            "INSERT INTO {}(job_id,namespace,entity_kind,entity_id,index_kind,\
                             coalesce_key,op,status,lease_until,next_run_at,max_retries,retry_count,\
                             last_error,payload_json,created_at,updated_at,claim_token,claim_attempts) \
                             VALUES ($1,$2,$3,$4,$5,$6,$7,'PENDING',NULL,NULL,$8::TEXT::INTEGER,0,NULL,$9,NOW(),NOW(),NULL,0) \
                             RETURNING job_id",
                            store.tables().index_jobs
                        ),
                        params: vec![
                            Value::String(job.job_id.clone()),
                            Value::String(job.namespace.clone()),
                            Value::String(job.entity_kind.clone()),
                            Value::String(job.entity_id.clone()),
                            Value::String(job.index_kind.clone()),
                            Value::String(coalesce_key.clone()),
                            Value::String(job.op.clone()),
                            Value::Number(serde_json::Number::from(job.max_retries)),
                            job.payload_json.clone().map_or(Value::Null, Value::String),
                        ],
                    })
                    .await
                    .map_err(|error| StoreError::Backend {
                        backend: "pglite-index-jobs".to_owned(),
                        message: error.to_string(),
                    })?;
                Ok(inserted
                    .first()
                    .and_then(|value| value.get("job_id"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned())
            })
        })
        .await
    }

    async fn claim_index_jobs(
        &self,
        limit: usize,
        lease_seconds: i64,
        namespace: Option<&str>,
    ) -> StoreResult<Vec<IndexJob>> {
        self.claim_index_jobs_filtered(
            limit,
            lease_seconds,
            IndexJobClaimFilter {
                namespace: namespace.map(str::to_owned),
                index_kinds: Vec::new(),
            },
        )
        .await
    }

    async fn claim_index_jobs_filtered(
        &self,
        limit: usize,
        lease_seconds: i64,
        filter: IndexJobClaimFilter,
    ) -> StoreResult<Vec<IndexJob>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        if !filter.index_kinds.is_empty()
            && filter.index_kinds.iter().any(|kind| kind.trim().is_empty())
        {
            return Err(StoreError::Backend {
                backend: "pglite-index-jobs".to_owned(),
                message: "filtered index-job claim requires non-empty index kinds".to_owned(),
            });
        }
        let index_kinds = index_kind_array(if filter.index_kinds.is_empty() {
            None
        } else {
            Some(&filter.index_kinds)
        });
        self.in_transaction(|store| {
            Box::pin(async move {
                store
                    .transport()
                    .query(&crate::Statement {
                        sql: format!(
                            "UPDATE {} SET status='FAILED',\
                             last_error='lease ownership exceeded',lease_until=NULL,claim_token=NULL,updated_at=NOW() \
                             WHERE status='DOING' AND lease_until<NOW() AND claim_attempts>=3 \
                               AND ($1::TEXT IS NULL OR index_kind=ANY(SELECT value::TEXT FROM jsonb_array_elements_text($1::TEXT::JSONB)))",
                            store.tables().index_jobs
                        ),
                        params: vec![index_kinds.clone()],
                    })
                    .await
                    .map_err(|error| StoreError::Backend {
                        backend: "pglite-index-jobs".to_owned(),
                        message: error.to_string(),
                    })?;
                let rows = store
                    .transport()
                    .query(&crate::Statement {
                        sql: format!(
                            "WITH candidates AS (SELECT job_id FROM {} \
                             WHERE ((status='PENDING' AND (next_run_at IS NULL OR next_run_at<=NOW())) OR \
                                    (status='DOING' AND lease_until IS NOT NULL AND lease_until<NOW())) \
                               AND ($1::TEXT IS NULL OR namespace=$1) \
                               AND ($2::TEXT IS NULL OR index_kind=ANY(SELECT value::TEXT FROM jsonb_array_elements_text($2::TEXT::JSONB))) \
                             ORDER BY created_at ASC,job_id ASC LIMIT $3::TEXT::BIGINT FOR UPDATE SKIP LOCKED) \
                             UPDATE {name} j SET status='DOING',\
                               lease_until=NOW()+($4::TEXT||' seconds')::interval,\
                               claim_token=md5(random()::TEXT||clock_timestamp()::TEXT||j.job_id),\
                               claim_attempts=j.claim_attempts+CASE WHEN j.status='DOING' THEN 1 ELSE 0 END,updated_at=NOW() \
                             FROM candidates c WHERE j.job_id=c.job_id RETURNING {INDEX_JOB_RETURN_COLUMNS}",
                            store.tables().index_jobs,
                            name = store.tables().index_jobs
                        ),
                        params: vec![
                            filter
                                .namespace
                                .clone()
                                .map_or(Value::Null, Value::String),
                            index_kinds,
                            Value::Number(serde_json::Number::from(limit)),
                            Value::String(lease_seconds.to_string()),
                        ],
                    })
                    .await
                    .map_err(|error| StoreError::Backend {
                        backend: "pglite-index-jobs".to_owned(),
                        message: error.to_string(),
                    })?;
                rows.iter().map(index_job_from_row).collect()
            })
        })
        .await
    }

    async fn mark_index_job_done(
        &self,
        job_id: &str,
        claim_token: Option<&str>,
    ) -> StoreResult<bool> {
        let rows = self.transport().query(&crate::Statement {
            sql: format!(
                "UPDATE {} SET status='DONE',lease_until=NULL,claim_token=NULL,updated_at=NOW() \
                 WHERE job_id=$1 AND status='DOING' \
                   AND ($2::TEXT IS NULL OR (claim_token=$2 AND lease_until IS NOT NULL AND lease_until>=NOW())) \
                 RETURNING job_id",
                self.tables().index_jobs
            ),
            params: vec![
                Value::String(job_id.to_owned()),
                claim_token.map_or(Value::Null, |value| Value::String(value.to_owned())),
            ],
        }).await.map_err(|error| StoreError::Backend {
            backend: "pglite-index-jobs".to_owned(),
            message: error.to_string(),
        })?;
        Ok(!rows.is_empty())
    }

    async fn accept_index_job_result(
        &self,
        job_id: &str,
        claim_token: &str,
        result_json: &str,
        result_sha256: &str,
    ) -> StoreResult<AcceptedIndexJobResult> {
        if let Some(existing) = self.index_job_result(job_id).await?
            && existing.result_json.is_some()
        {
            return Ok(existing);
        }
        let rows = self.transport().query(&crate::Statement {
            sql: format!(
                "UPDATE {} SET accepted_result_json=$1,accepted_result_sha256=$2,accepted_at=NOW() \
                 WHERE job_id=$3 AND status='DOING' AND claim_token=$4 \
                   AND (lease_until IS NULL OR lease_until>=NOW()) AND accepted_result_json IS NULL \
                 RETURNING accepted_at::TEXT",
                self.tables().index_jobs
            ),
            params: vec![
                Value::String(result_json.to_owned()),
                Value::String(result_sha256.to_owned()),
                Value::String(job_id.to_owned()),
                Value::String(claim_token.to_owned()),
            ],
        }).await.map_err(|error| StoreError::Backend {
            backend: "pglite-index-jobs".to_owned(),
            message: error.to_string(),
        })?;
        Ok(rows.first().map_or_else(
            || AcceptedIndexJobResult {
                status: "rejected".to_owned(),
                result_json: None,
                result_sha256: None,
                accepted_at: None,
            },
            |row| AcceptedIndexJobResult {
                status: "accepted".to_owned(),
                result_json: Some(result_json.to_owned()),
                result_sha256: Some(result_sha256.to_owned()),
                accepted_at: row.get("accepted_at").cloned(),
            },
        ))
    }

    async fn index_job_result(&self, job_id: &str) -> StoreResult<Option<AcceptedIndexJobResult>> {
        let rows = self
            .transport()
            .query(&crate::Statement {
                sql: format!(
                    "SELECT accepted_result_json,accepted_result_sha256,accepted_at::TEXT \
                 FROM {} WHERE job_id=$1",
                    self.tables().index_jobs
                ),
                params: vec![Value::String(job_id.to_owned())],
            })
            .await
            .map_err(|error| StoreError::Backend {
                backend: "pglite-index-jobs".to_owned(),
                message: error.to_string(),
            })?;
        Ok(rows.first().map(|row| AcceptedIndexJobResult {
            status: "existing".to_owned(),
            result_json: row
                .get("accepted_result_json")
                .and_then(Value::as_str)
                .map(str::to_owned),
            result_sha256: row
                .get("accepted_result_sha256")
                .and_then(Value::as_str)
                .map(str::to_owned),
            accepted_at: row.get("accepted_at").cloned(),
        }))
    }

    async fn mark_index_job_failed(
        &self,
        job_id: &str,
        error: &str,
        final_: bool,
        claim_token: Option<&str>,
    ) -> StoreResult<()> {
        let truncated: String = error.chars().take(2000).collect();
        self.transport().query(&crate::Statement {
            sql: format!(
                "UPDATE {} SET status=CASE WHEN $1 THEN 'FAILED' ELSE status END,lease_until=NULL,claim_token=NULL, \
                 last_error=$2,updated_at=NOW() WHERE job_id=$3 AND status='DOING' \
                   AND ($4::TEXT IS NULL OR (claim_token=$4 AND lease_until IS NOT NULL AND lease_until>=NOW()))",
                self.tables().index_jobs
            ),
            params: vec![
                Value::Bool(final_),
                Value::String(truncated),
                Value::String(job_id.to_owned()),
                claim_token.map_or(Value::Null, |value| Value::String(value.to_owned())),
            ],
        }).await.map_err(|error| StoreError::Backend {
            backend: "pglite-index-jobs".to_owned(),
            message: error.to_string(),
        })?;
        Ok(())
    }

    async fn bump_retry_and_requeue(
        &self,
        job_id: &str,
        error: &str,
        delay: i64,
        claim_token: Option<&str>,
    ) -> StoreResult<()> {
        let truncated: String = error.chars().take(2000).collect();
        self.transport().query(&crate::Statement {
            sql: format!(
                "UPDATE {} SET retry_count=retry_count+1,last_error=$1, \
                 status=CASE WHEN retry_count+1>=max_retries THEN 'FAILED' ELSE 'PENDING' END, \
                 lease_until=NULL,claim_token=NULL, \
                 next_run_at=CASE WHEN retry_count+1>=max_retries THEN NULL ELSE NOW()+($2::TEXT||' seconds')::interval END, \
                 updated_at=NOW() WHERE job_id=$3 AND status='DOING' \
                   AND ($4::TEXT IS NULL OR (claim_token=$4 AND lease_until IS NOT NULL AND lease_until>=NOW()))",
                self.tables().index_jobs
            ),
            params: vec![
                Value::String(truncated),
                Value::String(delay.max(0).to_string()),
                Value::String(job_id.to_owned()),
                claim_token.map_or(Value::Null, |value| Value::String(value.to_owned())),
            ],
        }).await.map_err(|error| StoreError::Backend {
            backend: "pglite-index-jobs".to_owned(),
            message: error.to_string(),
        })?;
        Ok(())
    }

    async fn renew_index_job_lease(
        &self,
        job_id: &str,
        claim_token: &str,
        lease_seconds: i64,
    ) -> StoreResult<bool> {
        let rows = self.transport().query(&crate::Statement {
            sql: format!(
                "UPDATE {} SET lease_until=NOW()+($1::TEXT||' seconds')::interval,updated_at=NOW() \
                 WHERE job_id=$2 AND status='DOING' AND claim_token=$3 \
                   AND (lease_until IS NULL OR lease_until>=NOW()) RETURNING job_id",
                self.tables().index_jobs
            ),
            params: vec![
                Value::String(lease_seconds.to_string()),
                Value::String(job_id.to_owned()),
                Value::String(claim_token.to_owned()),
            ],
        }).await.map_err(|error| StoreError::Backend {
            backend: "pglite-index-jobs".to_owned(),
            message: error.to_string(),
        })?;
        Ok(!rows.is_empty())
    }

    async fn requeue_index_job_at_tail(
        &self,
        job_id: &str,
        payload_json: String,
        delay: i64,
        claim_token: Option<&str>,
    ) -> StoreResult<()> {
        self.transport().query(&crate::Statement {
            sql: format!(
                "UPDATE {} SET status='PENDING',lease_until=NULL,claim_token=NULL, \
                 next_run_at=NOW()+($1::TEXT||' seconds')::interval,payload_json=$2, \
                 created_at=(SELECT COALESCE(MAX(created_at),NOW())+INTERVAL '1 microsecond' FROM {name}),updated_at=NOW() \
                 WHERE job_id=$3 AND status='DOING' \
                   AND ($4::TEXT IS NULL OR (claim_token=$4 AND lease_until IS NOT NULL AND lease_until>=NOW()))",
                self.tables().index_jobs,
                name = self.tables().index_jobs
            ),
            params: vec![
                Value::String(delay.max(0).to_string()),
                Value::String(payload_json),
                Value::String(job_id.to_owned()),
                claim_token.map_or(Value::Null, |value| Value::String(value.to_owned())),
            ],
        }).await.map_err(|error| StoreError::Backend {
            backend: "pglite-index-jobs".to_owned(),
            message: error.to_string(),
        })?;
        Ok(())
    }
}

impl<T: PgliteTransport> LaneMessageReadStore for PgliteStore<T> {
    async fn projected_lane_message(
        &self,
        message_id: &str,
    ) -> StoreResult<Option<ProjectedLaneMessage>> {
        let rows = lane_query(
            self,
            format!(
                "SELECT {LANE_COLUMNS} FROM {} WHERE message_id=$1",
                self.tables().projected_lane_messages
            ),
            vec![Value::String(message_id.to_owned())],
        )
        .await?;
        rows.first().map(lane_message_from_row).transpose()
    }

    async fn projected_lane_messages(
        &self,
        filter: LaneMessageFilter,
    ) -> StoreResult<Vec<ProjectedLaneMessage>> {
        let limit = i64::try_from(filter.limit).unwrap_or(i64::MAX);
        let order = if filter.newest_first { "DESC" } else { "ASC" };
        let optional = |value: Option<&String>| {
            value.map_or(Value::Null, |value| Value::String(value.clone()))
        };
        let rows = lane_query(
            self,
            format!(
                "SELECT {LANE_COLUMNS} FROM {} \
                 WHERE ($1::TEXT IS NULL OR namespace=$1) \
                   AND ($2::TEXT IS NULL OR purpose=$2) \
                   AND ($3::TEXT IS NULL OR inbox_id=$3) \
                   AND ($4::TEXT IS NULL OR conversation_id=$4) \
                   AND ($5::TEXT IS NULL OR status=$5) \
                   AND ($6::TEXT IS NULL OR msg_type=$6) \
                   AND ($7::TEXT IS NULL OR sender_id=$7) \
                   AND ($8::TEXT IS NULL OR recipient_id=$8) \
                   AND ($9::TEXT IS NULL OR correlation_id=$9) \
                   AND ($10::TEXT::BIGINT IS NULL OR created_at>=$10::TEXT::BIGINT) \
                   AND ($11::TEXT::BIGINT IS NULL OR created_at<=$11::TEXT::BIGINT) \
                   AND ($12::TEXT::BIGINT IS NULL OR available_at>=$12::TEXT::BIGINT) \
                   AND ($13::TEXT::BIGINT IS NULL OR available_at<=$13::TEXT::BIGINT) \
                 ORDER BY created_at {order},seq {order},message_id {order} LIMIT $14::TEXT::BIGINT",
                self.tables().projected_lane_messages
            ),
            vec![
                optional(filter.namespace.as_ref()),
                optional(filter.purpose.as_ref()),
                optional(filter.inbox_id.as_ref()),
                optional(filter.conversation_id.as_ref()),
                optional(filter.status.as_ref()),
                optional(filter.msg_type.as_ref()),
                optional(filter.sender_id.as_ref()),
                optional(filter.recipient_id.as_ref()),
                optional(filter.correlation_id.as_ref()),
                filter.created_at_gte.map_or(Value::Null, Value::from),
                filter.created_at_lte.map_or(Value::Null, Value::from),
                filter.available_at_gte.map_or(Value::Null, Value::from),
                filter.available_at_lte.map_or(Value::Null, Value::from),
                Value::Number(serde_json::Number::from(limit)),
            ],
        )
        .await?;
        rows.iter().map(lane_message_from_row).collect()
    }
}

impl<T: PgliteTransport> LaneMessageWriteStore for PgliteStore<T> {
    async fn project_lane_message(&self, row: NewProjectedLaneMessage) -> StoreResult<()> {
        kogwistar_store_sql::require_namespace(&row.namespace)?;
        self.in_transaction(|store| {
            Box::pin(async move {
                for (key, seed) in [
                    (format!("lane-inbox\u{1f}{}\u{1f}{}", row.namespace, row.inbox_id), 31),
                    (
                        format!(
                            "lane-conversation\u{1f}{}\u{1f}{}",
                            row.namespace, row.conversation_id
                        ),
                        32,
                    ),
                ] {
                    lane_query(
                        store,
                        "SELECT pg_advisory_xact_lock(hashtextextended($1::TEXT, $2::TEXT::BIGINT))::TEXT AS locked"
                            .to_owned(),
                        vec![
                            Value::String(key),
                            Value::Number(serde_json::Number::from(seed)),
                        ],
                    )
                    .await?;
                }
                lane_query(
                    store,
                    format!(
                        "INSERT INTO {}(message_id,namespace,purpose,inbox_id,conversation_id,recipient_id,sender_id,msg_type,status,seq,conversation_seq,claimed_by,lease_until,retry_count,created_at,available_at,run_id,step_id,correlation_id,payload_json,error_json,prev_message_id,next_message_id,inbox_tail_message_id,conversation_tail_message_id) \
                         SELECT $1,$2,$3,$4,$5,$6,$7,$8,$9,COALESCE((SELECT MAX(seq)+1 FROM {name} WHERE namespace=$2 AND inbox_id=$4),1),COALESCE((SELECT MAX(conversation_seq)+1 FROM {name} WHERE namespace=$2 AND conversation_id=$5),1),NULL,NULL,0,$10::TEXT::BIGINT,$11::TEXT::BIGINT,$12,$13,$14,$15,$16,(SELECT message_id FROM {name} WHERE namespace=$2 AND inbox_id=$4 ORDER BY seq DESC,created_at DESC LIMIT 1),NULL,$1,$1 \
                         ON CONFLICT(message_id) DO NOTHING",
                        store.tables().projected_lane_messages,
                        name = store.tables().projected_lane_messages
                    ),
                    vec![
                        Value::String(row.message_id.clone()),
                        Value::String(row.namespace.clone()),
                        Value::String(if row.purpose.is_empty() {
                            "user_visible".to_owned()
                        } else {
                            row.purpose.clone()
                        }),
                        Value::String(row.inbox_id.clone()),
                        Value::String(row.conversation_id.clone()),
                        Value::String(row.recipient_id.clone()),
                        Value::String(row.sender_id.clone()),
                        Value::String(row.msg_type.clone()),
                        Value::String(row.status.clone()),
                        Value::Number(serde_json::Number::from(row.created_at)),
                        Value::Number(serde_json::Number::from(row.available_at)),
                        row.run_id.clone().map_or(Value::Null, Value::String),
                        row.step_id.clone().map_or(Value::Null, Value::String),
                        row.correlation_id.clone().map_or(Value::Null, Value::String),
                        row.payload_json.clone().map_or(Value::Null, Value::String),
                        row.error_json.clone().map_or(Value::Null, Value::String),
                    ],
                )
                .await?;
                Ok(())
            })
        })
        .await
    }

    async fn update_projected_lane_message_status(
        &self,
        message_id: &str,
        status: &str,
        error_json: Option<String>,
    ) -> StoreResult<()> {
        lane_query(
            self,
            format!(
                "UPDATE {} SET status=$1,error_json=COALESCE($2,error_json),\
                 claimed_by=CASE WHEN $1 IN ('completed','failed','cancelled') THEN NULL ELSE claimed_by END, \
                 lease_until=CASE WHEN $1 IN ('completed','failed','cancelled') THEN NULL ELSE lease_until END \
                 WHERE message_id=$3 RETURNING message_id",
                self.tables().projected_lane_messages
            ),
            vec![
                Value::String(status.to_owned()),
                error_json.map_or(Value::Null, Value::String),
                Value::String(message_id.to_owned()),
            ],
        )
        .await?;
        Ok(())
    }

    async fn compare_and_set_projected_lane_message_status(
        &self,
        message_id: &str,
        expected_status: &str,
        status: &str,
        error_json: Option<String>,
    ) -> StoreResult<bool> {
        let rows = lane_query(
            self,
            format!(
                "UPDATE {} SET status=$1,error_json=COALESCE($2,error_json),\
                 claimed_by=CASE WHEN $1 IN ('completed','failed','cancelled') THEN NULL ELSE claimed_by END, \
                 lease_until=CASE WHEN $1 IN ('completed','failed','cancelled') THEN NULL ELSE lease_until END \
                 WHERE message_id=$3 AND status=$4 RETURNING message_id",
                self.tables().projected_lane_messages
            ),
            vec![
                Value::String(status.to_owned()),
                error_json.map_or(Value::Null, Value::String),
                Value::String(message_id.to_owned()),
                Value::String(expected_status.to_owned()),
            ],
        )
        .await?;
        Ok(!rows.is_empty())
    }

    async fn update_projected_lane_message_links(
        &self,
        message_id: &str,
        prev_message_id: Option<String>,
        next_message_id: Option<String>,
        inbox_tail_message_id: Option<String>,
        conversation_tail_message_id: Option<String>,
    ) -> StoreResult<()> {
        lane_query(
            self,
            format!(
                "UPDATE {} SET prev_message_id=$1,next_message_id=$2,inbox_tail_message_id=$3,conversation_tail_message_id=$4 \
                 WHERE message_id=$5 RETURNING message_id",
                self.tables().projected_lane_messages
            ),
            vec![
                prev_message_id.map_or(Value::Null, Value::String),
                next_message_id.map_or(Value::Null, Value::String),
                inbox_tail_message_id.map_or(Value::Null, Value::String),
                conversation_tail_message_id.map_or(Value::Null, Value::String),
                Value::String(message_id.to_owned()),
            ],
        )
        .await?;
        Ok(())
    }

    async fn clear_projected_lane_messages(&self, namespace: &str) -> StoreResult<u64> {
        let rows = lane_query(
            self,
            format!(
                "DELETE FROM {} WHERE namespace=$1 RETURNING message_id",
                self.tables().projected_lane_messages
            ),
            vec![Value::String(namespace.to_owned())],
        )
        .await?;
        Ok(rows.len() as u64)
    }

    async fn claim_projected_lane_messages(
        &self,
        namespace: &str,
        inbox_id: &str,
        claimed_by: &str,
        limit: usize,
        lease_seconds: i64,
    ) -> StoreResult<Vec<ProjectedLaneMessage>> {
        self.claim_projected_lane_messages_filtered(LaneMessageClaimFilter {
            namespace: namespace.to_owned(),
            inbox_id: inbox_id.to_owned(),
            claimed_by: claimed_by.to_owned(),
            message_ids: None,
            run_id: None,
            msg_type: None,
            recipient_id: None,
            limit,
            lease_seconds,
        })
        .await
    }

    async fn claim_projected_lane_messages_filtered(
        &self,
        filter: LaneMessageClaimFilter,
    ) -> StoreResult<Vec<ProjectedLaneMessage>> {
        if filter.limit == 0 {
            return Ok(Vec::new());
        }
        let candidates = self
            .projected_lane_messages(LaneMessageFilter {
                namespace: Some(filter.namespace.clone()),
                inbox_id: Some(filter.inbox_id.clone()),
                msg_type: filter.msg_type.clone(),
                recipient_id: filter.recipient_id.clone(),
                limit: usize::MAX,
                ..LaneMessageFilter::default()
            })
            .await?;
        let allowed_ids = filter.message_ids.clone();
        let mut claimed = Vec::with_capacity(filter.limit);
        for candidate in candidates {
            if !allowed_ids
                .as_ref()
                .is_none_or(|ids| ids.contains(&candidate.message_id))
                || !filter
                    .run_id
                    .as_ref()
                    .is_none_or(|value| candidate.run_id.as_deref() == Some(value))
                || !matches!(candidate.status.as_str(), "pending" | "claimed")
            {
                continue;
            }
            let rows = lane_query(
                self,
                format!(
                    "UPDATE {name} AS x SET status='claimed',claimed_by=$1,lease_until=NOW()+($2::TEXT||' seconds')::interval \
                     WHERE message_id=$3 AND namespace=$4 AND inbox_id=$5 \
                       AND ($6::TEXT IS NULL OR run_id=$6) \
                       AND ($7::TEXT IS NULL OR msg_type=$7) \
                       AND ($8::TEXT IS NULL OR recipient_id=$8) \
                       AND ((status='pending' AND available_at<=EXTRACT(EPOCH FROM NOW())::BIGINT) \
                            OR (status='claimed' AND lease_until IS NOT NULL AND lease_until<NOW())) \
                     RETURNING {LANE_COLUMNS}",
                    name = self.tables().projected_lane_messages
                ),
                vec![
                    Value::String(filter.claimed_by.clone()),
                    Value::String(filter.lease_seconds.to_string()),
                    Value::String(candidate.message_id.clone()),
                    Value::String(filter.namespace.clone()),
                    Value::String(filter.inbox_id.clone()),
                    filter.run_id.clone().map_or(Value::Null, Value::String),
                    filter.msg_type.clone().map_or(Value::Null, Value::String),
                    filter.recipient_id.clone().map_or(Value::Null, Value::String),
                ],
            )
            .await?;
            if let Some(row) = rows.first() {
                claimed.push(lane_message_from_row(row)?);
                if claimed.len() == filter.limit {
                    break;
                }
            }
        }
        Ok(claimed)
    }

    async fn renew_projected_lane_message_claim(
        &self,
        message_id: &str,
        claimed_by: &str,
        lease_seconds: i64,
    ) -> StoreResult<bool> {
        if lease_seconds <= 0 {
            return Err(StoreError::Backend {
                backend: "pglite-lane-messages".to_owned(),
                message: "lane message lease duration must be positive".to_owned(),
            });
        }
        let rows = lane_query(
            self,
            format!(
                "UPDATE {} SET lease_until=NOW()+($1::TEXT||' seconds')::interval \
                 WHERE message_id=$2 AND status='claimed' AND claimed_by=$3 AND lease_until>=NOW() \
                 RETURNING message_id",
                self.tables().projected_lane_messages
            ),
            vec![
                Value::String(lease_seconds.to_string()),
                Value::String(message_id.to_owned()),
                Value::String(claimed_by.to_owned()),
            ],
        )
        .await?;
        Ok(!rows.is_empty())
    }

    async fn ack_projected_lane_message(
        &self,
        message_id: &str,
        claimed_by: &str,
    ) -> StoreResult<()> {
        lane_query(
            self,
            format!(
                "UPDATE {} SET status='completed',claimed_by=NULL,lease_until=NULL \
                 WHERE message_id=$1 AND status NOT IN ('completed','failed','cancelled','dead-letter') \
                   AND (claimed_by IS NULL OR (status='claimed' AND claimed_by=$2 AND lease_until>=NOW())) \
                 RETURNING message_id",
                self.tables().projected_lane_messages
            ),
            vec![
                Value::String(message_id.to_owned()),
                Value::String(claimed_by.to_owned()),
            ],
        )
        .await?;
        Ok(())
    }

    async fn requeue_projected_lane_message(
        &self,
        message_id: &str,
        claimed_by: &str,
        error_json: Option<String>,
        delay_seconds: i64,
    ) -> StoreResult<()> {
        lane_query(
            self,
            format!(
                "UPDATE {} SET status='pending',claimed_by=NULL,lease_until=NULL,retry_count=retry_count+1, \
                 available_at=EXTRACT(EPOCH FROM(NOW()+($1::TEXT||' seconds')::interval))::BIGINT, \
                 error_json=COALESCE($2,error_json) WHERE message_id=$3 \
                   AND status NOT IN ('completed','failed','cancelled','dead-letter') \
                   AND (claimed_by IS NULL OR (status='claimed' AND claimed_by=$4 AND lease_until>=NOW())) \
                 RETURNING message_id",
                self.tables().projected_lane_messages
            ),
            vec![
                Value::String(delay_seconds.max(0).to_string()),
                error_json.map_or(Value::Null, Value::String),
                Value::String(message_id.to_owned()),
                Value::String(claimed_by.to_owned()),
            ],
        )
        .await?;
        Ok(())
    }

    async fn dead_letter_projected_lane_message(
        &self,
        message_id: &str,
        claimed_by: &str,
        error_json: Option<String>,
    ) -> StoreResult<()> {
        lane_query(
            self,
            format!(
                "UPDATE {} SET status='dead-letter',claimed_by=NULL,lease_until=NULL,error_json=COALESCE($1,error_json) \
                 WHERE message_id=$2 AND status NOT IN ('completed','failed','cancelled','dead-letter') \
                   AND (claimed_by IS NULL OR (status='claimed' AND claimed_by=$3 AND lease_until>=NOW())) \
                 RETURNING message_id",
                self.tables().projected_lane_messages
            ),
            vec![
                error_json.map_or(Value::Null, Value::String),
                Value::String(message_id.to_owned()),
                Value::String(claimed_by.to_owned()),
            ],
        )
        .await?;
        Ok(())
    }
}

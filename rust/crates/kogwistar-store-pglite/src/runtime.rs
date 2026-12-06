//! Server-run and workflow-design-history contracts over PGlite.

use kogwistar_store::{
    ServerRun, ServerRunCreate, ServerRunEvent, ServerRunReadStore, ServerRunUpdate,
    ServerRunWriteStore, StoreError, StoreResult, WorkflowDesignDelta, WorkflowDesignDeltaWrite,
    WorkflowDesignHistoryReadStore, WorkflowDesignHistoryWriteStore, WorkflowDesignSnapshot,
    WorkflowDesignSnapshotWrite,
};
use serde_json::{Map, Value};

use crate::queue::lane_query;
use crate::store::PgliteStore;
use crate::transport::PgliteTransport;

const SERVER_RUN_COLUMNS: &str = "run_id,conversation_id,workflow_id,user_id,user_turn_node_id,\
assistant_turn_node_id,status,cancel_requested::BOOL,result_json,error_json,created_at_ms::BIGINT,\
updated_at_ms::BIGINT,started_at_ms::BIGINT,finished_at_ms::BIGINT";

fn optional_text(row: &Map<String, Value>, column: &str) -> Option<String> {
    row.get(column).and_then(Value::as_str).map(str::to_owned)
}

fn optional_i64(row: &Map<String, Value>, column: &str) -> Option<i64> {
    row.get(column)
        .filter(|value| !value.is_null())
        .map(|value| crate::json_i64(Some(value)))
}

fn server_run_from_row(row: &Map<String, Value>) -> StoreResult<ServerRun> {
    let text = |column: &str| {
        row.get(column)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    Ok(ServerRun {
        run_id: text("run_id"),
        conversation_id: text("conversation_id"),
        workflow_id: text("workflow_id"),
        user_id: optional_text(row, "user_id"),
        user_turn_node_id: optional_text(row, "user_turn_node_id"),
        assistant_turn_node_id: optional_text(row, "assistant_turn_node_id"),
        status: text("status"),
        cancel_requested: row
            .get("cancel_requested")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        result_json: optional_text(row, "result_json"),
        error_json: optional_text(row, "error_json"),
        created_at_ms: crate::json_i64(row.get("created_at_ms")),
        updated_at_ms: crate::json_i64(row.get("updated_at_ms")),
        started_at_ms: optional_i64(row, "started_at_ms"),
        finished_at_ms: optional_i64(row, "finished_at_ms"),
    })
}

fn server_run_event_from_row(row: &Map<String, Value>) -> StoreResult<ServerRunEvent> {
    let text = |column: &str| {
        row.get(column)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    Ok(ServerRunEvent {
        seq: crate::json_i64(row.get("seq")),
        run_id: text("run_id"),
        event_type: text("event_type"),
        payload_json: text("payload_json"),
        created_at_ms: crate::json_i64(row.get("created_at_ms")),
    })
}

fn workflow_snapshot_from_row(row: &Map<String, Value>) -> StoreResult<WorkflowDesignSnapshot> {
    let text = |column: &str| {
        row.get(column)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    Ok(WorkflowDesignSnapshot {
        workflow_id: text("workflow_id"),
        version: crate::json_i64(row.get("version")),
        seq: crate::json_i64(row.get("seq")),
        payload_json: text("payload_json"),
        schema_version: crate::json_i64(row.get("schema_version")),
        created_at_ms: crate::json_i64(row.get("created_at_ms")),
    })
}

fn workflow_delta_from_row(row: &Map<String, Value>) -> StoreResult<WorkflowDesignDelta> {
    let text = |column: &str| {
        row.get(column)
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    Ok(WorkflowDesignDelta {
        workflow_id: text("workflow_id"),
        version: crate::json_i64(row.get("version")),
        prev_version: crate::json_i64(row.get("prev_version")),
        target_seq: crate::json_i64(row.get("target_seq")),
        forward_json: text("forward_json"),
        inverse_json: text("inverse_json"),
        schema_version: crate::json_i64(row.get("schema_version")),
        created_at_ms: crate::json_i64(row.get("created_at_ms")),
    })
}

fn normalize_schema_version(value: i64) -> StoreResult<i32> {
    i32::try_from(value).map_err(|_| StoreError::Backend {
        backend: "pglite-runtime".to_owned(),
        message: "workflow design schema version exceeds PostgreSQL INTEGER".to_owned(),
    })
}

fn unix_epoch_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("system clock precedes Unix epoch")
        .as_millis() as i64
}

impl<T: PgliteTransport> ServerRunReadStore for PgliteStore<T> {
    async fn server_run(&self, run_id: &str) -> StoreResult<Option<ServerRun>> {
        let rows = lane_query(
            self,
            format!(
                "SELECT {SERVER_RUN_COLUMNS} FROM {} WHERE run_id=$1",
                self.tables().server_runs
            ),
            vec![Value::String(run_id.to_owned())],
        )
        .await?;
        rows.first().map(server_run_from_row).transpose()
    }

    async fn server_runs(
        &self,
        status: Option<&str>,
        workflow_id: Option<&str>,
        conversation_id: Option<&str>,
        limit: usize,
    ) -> StoreResult<Vec<ServerRun>> {
        let optional = |value: Option<&str>| {
            value.map_or(Value::Null, |value| Value::String(value.to_owned()))
        };
        let rows = lane_query(
            self,
            format!(
                "SELECT {SERVER_RUN_COLUMNS} FROM {} \
                 WHERE ($1::TEXT IS NULL OR status=$1) \
                   AND ($2::TEXT IS NULL OR workflow_id=$2) \
                   AND ($3::TEXT IS NULL OR conversation_id=$3) \
                 ORDER BY created_at_ms DESC,run_id DESC LIMIT $4::TEXT::BIGINT",
                self.tables().server_runs
            ),
            vec![
                optional(status),
                optional(workflow_id),
                optional(conversation_id),
                Value::Number(serde_json::Number::from(limit)),
            ],
        )
        .await?;
        rows.iter().map(server_run_from_row).collect()
    }

    async fn server_run_events(
        &self,
        run_id: &str,
        after_seq: i64,
        limit: usize,
    ) -> StoreResult<Vec<ServerRunEvent>> {
        let rows = lane_query(
            self,
            format!(
                "SELECT seq::BIGINT,run_id,event_type,payload_json,created_at_ms::BIGINT \
                 FROM {} WHERE run_id=$1 AND seq>$2::TEXT::BIGINT \
                 ORDER BY seq ASC LIMIT $3::TEXT::BIGINT",
                self.tables().server_run_events
            ),
            vec![
                Value::String(run_id.to_owned()),
                Value::Number(serde_json::Number::from(after_seq)),
                Value::Number(serde_json::Number::from(limit)),
            ],
        )
        .await?;
        rows.iter().map(server_run_event_from_row).collect()
    }
}

impl<T: PgliteTransport> ServerRunWriteStore for PgliteStore<T> {
    async fn create_server_run(&self, run: ServerRunCreate) -> StoreResult<()> {
        let now = unix_epoch_millis();
        lane_query(
            self,
            format!(
                "INSERT INTO {}(run_id,conversation_id,workflow_id,user_id,user_turn_node_id,\
                 assistant_turn_node_id,status,cancel_requested,result_json,error_json,created_at_ms,updated_at_ms,started_at_ms,finished_at_ms) \
                 VALUES ($1,$2,$3,$4,$5,NULL,$6,0,NULL,NULL,$7::TEXT::BIGINT,$7::TEXT::BIGINT,NULL,NULL) \
                 RETURNING run_id",
                self.tables().server_runs
            ),
            vec![
                Value::String(run.run_id.clone()),
                Value::String(run.conversation_id.clone()),
                Value::String(run.workflow_id.clone()),
                run.user_id.clone().map_or(Value::Null, Value::String),
                Value::String(run.user_turn_node_id.clone()),
                Value::String(run.status.clone()),
                Value::Number(serde_json::Number::from(now)),
            ],
        )
        .await?;
        Ok(())
    }

    async fn append_server_run_event(
        &self,
        run_id: &str,
        event_type: &str,
        payload_json: String,
    ) -> StoreResult<ServerRunEvent> {
        let created_at_ms = unix_epoch_millis();
        let rows = lane_query(
            self,
            format!(
                "INSERT INTO {}(run_id,event_type,payload_json,created_at_ms) \
                 VALUES ($1,$2,$3,$4::TEXT::BIGINT) RETURNING seq::BIGINT",
                self.tables().server_run_events
            ),
            vec![
                Value::String(run_id.to_owned()),
                Value::String(event_type.to_owned()),
                Value::String(payload_json.clone()),
                Value::Number(serde_json::Number::from(created_at_ms)),
            ],
        )
        .await?;
        rows.first()
            .map(server_run_event_from_row)
            .transpose()?
            .ok_or_else(|| StoreError::Backend {
                backend: "pglite-runtime".to_owned(),
                message: "server-run event insert returned no sequence".to_owned(),
            })
    }

    async fn update_server_run(&self, run_id: &str, update: ServerRunUpdate) -> StoreResult<()> {
        let now = unix_epoch_millis();
        lane_query(
            self,
            format!(
                "UPDATE {} SET status=$1,assistant_turn_node_id=$2,result_json=$3,error_json=$4, \
                 started_at_ms=$5::TEXT::BIGINT,finished_at_ms=$6::TEXT::BIGINT, \
                 cancel_requested=COALESCE($7::TEXT::INTEGER,cancel_requested),updated_at_ms=$8::TEXT::BIGINT \
                 WHERE run_id=$9 RETURNING run_id",
                self.tables().server_runs
            ),
            vec![
                Value::String(update.status.clone()),
                update
                    .assistant_turn_node_id
                    .clone()
                    .map_or(Value::Null, Value::String),
                update
                    .result_json
                    .clone()
                    .map_or(Value::Null, Value::String),
                update.error_json.clone().map_or(Value::Null, Value::String),
                update.started_at_ms.map_or(Value::Null, Value::from),
                update.finished_at_ms.map_or(Value::Null, Value::from),
                update.cancel_requested.map_or(Value::Null, Value::Bool),
                Value::Number(serde_json::Number::from(now)),
                Value::String(run_id.to_owned()),
            ],
        )
        .await?;
        Ok(())
    }

    async fn request_server_run_cancel(&self, run_id: &str) -> StoreResult<()> {
        let now = unix_epoch_millis();
        lane_query(
            self,
            format!(
                "UPDATE {} SET cancel_requested=1, \
                 status=CASE WHEN status IN ('cancelled','failed','succeeded') THEN status ELSE 'cancelling' END, \
                 updated_at_ms=$1::TEXT::BIGINT WHERE run_id=$2 RETURNING run_id",
                self.tables().server_runs
            ),
            vec![
                Value::Number(serde_json::Number::from(now)),
                Value::String(run_id.to_owned()),
            ],
        )
        .await?;
        lane_query(
            self,
            format!(
                "UPDATE {} SET status='cancelled',claimed_by=NULL,lease_until=NULL \
                 WHERE run_id=$1 AND status NOT IN ('completed','failed','cancelled','dead-letter') \
                 RETURNING message_id",
                self.tables().projected_lane_messages
            ),
            vec![Value::String(run_id.to_owned())],
        )
        .await?;
        Ok(())
    }
}

impl<T: PgliteTransport> WorkflowDesignHistoryReadStore for PgliteStore<T> {
    async fn workflow_design_snapshot(
        &self,
        workflow_id: &str,
        max_version: i64,
        schema_version: i64,
    ) -> StoreResult<Option<WorkflowDesignSnapshot>> {
        let normalized_schema_version = normalize_schema_version(schema_version)?;
        let rows = lane_query(
            self,
            format!(
                "SELECT workflow_id,version::BIGINT,seq::BIGINT,payload_json,schema_version::BIGINT,created_at_ms::BIGINT \
                 FROM {} WHERE workflow_id=$1 AND version<=$2::TEXT::BIGINT AND schema_version=$3::TEXT::BIGINT \
                 ORDER BY version DESC LIMIT 1",
                self.tables().workflow_design_snapshots
            ),
            vec![
                Value::String(workflow_id.to_owned()),
                Value::Number(serde_json::Number::from(max_version)),
                Value::Number(serde_json::Number::from(normalized_schema_version)),
            ],
        )
        .await?;
        rows.first().map(workflow_snapshot_from_row).transpose()
    }

    async fn workflow_design_delta(
        &self,
        workflow_id: &str,
        version: i64,
        schema_version: i64,
    ) -> StoreResult<Option<WorkflowDesignDelta>> {
        let normalized_schema_version = normalize_schema_version(schema_version)?;
        let rows = lane_query(
            self,
            format!(
                "SELECT workflow_id,version::BIGINT,prev_version::BIGINT,target_seq::BIGINT,forward_json,inverse_json,schema_version::BIGINT,created_at_ms::BIGINT \
                 FROM {} WHERE workflow_id=$1 AND version=$2::TEXT::BIGINT AND schema_version=$3::TEXT::BIGINT",
                self.tables().workflow_design_version_deltas
            ),
            vec![
                Value::String(workflow_id.to_owned()),
                Value::Number(serde_json::Number::from(version)),
                Value::Number(serde_json::Number::from(normalized_schema_version)),
            ],
        )
        .await?;
        rows.first().map(workflow_delta_from_row).transpose()
    }
}

impl<T: PgliteTransport> WorkflowDesignHistoryWriteStore for PgliteStore<T> {
    async fn put_workflow_design_snapshot(
        &self,
        workflow_id: &str,
        snapshot: WorkflowDesignSnapshotWrite,
    ) -> StoreResult<()> {
        let schema_version = normalize_schema_version(snapshot.schema_version)?;
        let created_at_ms = unix_epoch_millis();
        lane_query(
            self,
            format!(
                "INSERT INTO {}(workflow_id,version,seq,payload_json,schema_version,created_at_ms) \
                 VALUES ($1,$2::TEXT::BIGINT,$3::TEXT::BIGINT,$4,$5::TEXT::BIGINT,$6::TEXT::BIGINT) \
                 ON CONFLICT(workflow_id,version) DO UPDATE SET \
                 seq=EXCLUDED.seq,payload_json=EXCLUDED.payload_json, \
                 schema_version=EXCLUDED.schema_version,created_at_ms=EXCLUDED.created_at_ms \
                 RETURNING workflow_id",
                self.tables().workflow_design_snapshots
            ),
            vec![
                Value::String(workflow_id.to_owned()),
                Value::Number(serde_json::Number::from(snapshot.version)),
                Value::Number(serde_json::Number::from(snapshot.seq)),
                Value::String(snapshot.payload_json.clone()),
                Value::Number(serde_json::Number::from(schema_version)),
                Value::Number(serde_json::Number::from(created_at_ms)),
            ],
        )
        .await?;
        Ok(())
    }

    async fn clear_workflow_design_snapshots(&self, workflow_id: &str) -> StoreResult<()> {
        lane_query(
            self,
            format!(
                "DELETE FROM {} WHERE workflow_id=$1 RETURNING workflow_id",
                self.tables().workflow_design_snapshots
            ),
            vec![Value::String(workflow_id.to_owned())],
        )
        .await?;
        Ok(())
    }

    async fn put_workflow_design_delta(
        &self,
        workflow_id: &str,
        delta: WorkflowDesignDeltaWrite,
    ) -> StoreResult<()> {
        let schema_version = normalize_schema_version(delta.schema_version)?;
        let created_at_ms = unix_epoch_millis();
        lane_query(
            self,
            format!(
                "INSERT INTO {}(workflow_id,version,prev_version,target_seq,forward_json,inverse_json,schema_version,created_at_ms) \
                 VALUES ($1,$2::TEXT::BIGINT,$3::TEXT::BIGINT,$4::TEXT::BIGINT,$5,$6,$7::TEXT::BIGINT,$8::TEXT::BIGINT) \
                 ON CONFLICT(workflow_id,version) DO UPDATE SET \
                 prev_version=EXCLUDED.prev_version,target_seq=EXCLUDED.target_seq, \
                 forward_json=EXCLUDED.forward_json,inverse_json=EXCLUDED.inverse_json, \
                 schema_version=EXCLUDED.schema_version,created_at_ms=EXCLUDED.created_at_ms \
                 RETURNING workflow_id",
                self.tables().workflow_design_version_deltas
            ),
            vec![
                Value::String(workflow_id.to_owned()),
                Value::Number(serde_json::Number::from(delta.version)),
                Value::Number(serde_json::Number::from(delta.prev_version)),
                Value::Number(serde_json::Number::from(delta.target_seq)),
                Value::String(delta.forward_json.clone()),
                Value::String(delta.inverse_json.clone()),
                Value::Number(serde_json::Number::from(schema_version)),
                Value::Number(serde_json::Number::from(created_at_ms)),
            ],
        )
        .await?;
        Ok(())
    }

    async fn clear_workflow_design_deltas(&self, workflow_id: &str) -> StoreResult<()> {
        lane_query(
            self,
            format!(
                "DELETE FROM {} WHERE workflow_id=$1 RETURNING workflow_id",
                self.tables().workflow_design_version_deltas
            ),
            vec![Value::String(workflow_id.to_owned())],
        )
        .await?;
        Ok(())
    }
}

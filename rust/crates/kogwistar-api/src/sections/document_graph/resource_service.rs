pub(crate) fn persisted_directory_bytes(paths: &[std::path::PathBuf]) -> u64 {
    fn directory_bytes(root: &std::path::Path) -> u64 {
        let mut pending = vec![root.to_path_buf()];
        let mut total = 0_u64;
        while let Some(directory) = pending.pop() {
            let Ok(entries) = std::fs::read_dir(directory) else {
                continue;
            };
            for entry in entries.flatten() {
                let Ok(file_type) = entry.file_type() else {
                    continue;
                };
                if file_type.is_dir() {
                    pending.push(entry.path());
                } else if (file_type.is_file()
                    || (file_type.is_symlink()
                        && entry.metadata().is_ok_and(|metadata| metadata.is_file())))
                    && let Ok(metadata) = entry.metadata()
                {
                    total = total.saturating_add(metadata.len());
                }
            }
        }
        total
    }

    paths.iter().fold(0_u64, |total, path| {
        total.saturating_add(directory_bytes(path))
    })
}

pub(crate) fn configured_storage_usage_bytes() -> u64 {
    let configured =
        |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.to_owned());
    let directories = [
        configured("KOGWISTAR_PERSIST_DIRECTORY", ".kogwistar"),
        configured(
            "KOGWISTAR_CONVERSATION_PERSIST_DIRECTORY",
            ".kogwistar/conversation",
        ),
        configured(
            "KOGWISTAR_WORKFLOW_PERSIST_DIRECTORY",
            ".kogwistar/workflow",
        ),
    ]
    .into_iter()
    .map(std::path::PathBuf::from)
    .collect::<Vec<_>>();
    persisted_directory_bytes(&directories)
}

fn resource_value(
    runs: &[ServerRun],
    lanes: &[ProjectedLaneMessage],
    usage: &[Value],
    events: &[ServerRunEvent],
    storage_usage_bytes: u64,
) -> Value {
    let run_counts = status_counts(runs.iter().map(|run| run.status.as_str()));
    let lane_counts = status_counts(lanes.iter().map(|lane| lane.status.as_str()));
    let active = lanes.iter().filter(|lane| lane.status == "claimed").count();
    let queued = lanes.iter().filter(|lane| lane.status == "pending").count();
    let total_amount = usage
        .iter()
        .filter_map(|event| event["amount"].as_i64())
        .sum::<i64>();
    let now_seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_secs() as i64)
        .unwrap_or_default();
    let oldest_pending_seconds = lanes
        .iter()
        .filter(|lane| lane.status == "pending")
        .map(|lane| lane.available_at)
        .min();
    let parity_mismatches = events
        .iter()
        .filter(|event| {
            matches!(
                event.event_type.as_str(),
                "rust.parity_mismatch" | "workflow.parity_mismatch.v1"
            )
        })
        .count();
    let usage_count = usage.len();
    let usage_by_kind = if usage_count == 0 {
        json!({})
    } else {
        json!({"usage": usage_count})
    };
    json!({
        "scheduler": {
            "max_active": active.max(1),
            "max_queue": Value::Null,
            "active": active,
            "queued": queued,
            "active_by_class": {},
            "queued_by_class": {},
            "dead_letter_count": lane_counts.get("dead-letter").and_then(Value::as_u64).unwrap_or(0),
            "paused_count": runs.iter().filter(|run| run.status == "suspended").count(),
            "pause_requested_count": 0,
        },
        "runs": {
            "total_runs": runs.len(),
            "by_status": run_counts,
            "terminal_runs": runs.iter().filter(|run| matches!(run.status.as_str(), "succeeded" | "failed" | "cancelled")).count(),
        },
        "services": {"total_services": 0, "by_health": {}},
        "storage_usage_bytes": storage_usage_bytes,
        "cost_ledger": {
            "workspace_id": "chat-service",
            "event_count": usage.len(),
            "total_amount": total_amount,
            "by_kind": usage_by_kind,
        },
        "budget_model": {"token_kind": "token", "time_kind": "ms", "storage_kind": "bytes"},
        "policy_infra": {"cpu_millicores": Value::Null, "memory_mb": Value::Null},
        "migration": {
            "implementation_mode": "rust",
            "contract_version": 1,
            "schema_version": 1,
            "parity_mismatch_count": parity_mismatches,
            "queue_lag": {
                "pending_count": queued,
                "oldest_pending_age_seconds": oldest_pending_seconds
                    .map(|created| now_seconds.saturating_sub(created)),
            },
            "replay_lag": {
                "events_behind": 0,
                "mode": "transactional_projection",
            },
        },
    })
}

#[cfg(test)]
mod storage_usage_tests {
    use super::{persisted_directory_bytes, resource_value};

    #[test]
    fn persisted_directory_bytes_sums_files_and_ignores_missing_paths() {
        let root =
            std::env::temp_dir().join(format!("kogwistar-storage-usage-{}", uuid::Uuid::new_v4()));
        let nested = root.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(root.join("one.bin"), [1_u8; 7]).unwrap();
        std::fs::write(nested.join("two.bin"), [2_u8; 11]).unwrap();

        let bytes = persisted_directory_bytes(&[root.clone(), root.join("missing")]);

        assert_eq!(bytes, 18);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn resource_snapshot_keeps_storage_usage_as_an_integer() {
        let snapshot = resource_value(&[], &[], &[], &[], 18);
        assert_eq!(snapshot["storage_usage_bytes"], 18);
    }
}

fn resource_service_value(services: &[Value]) -> Value {
    let mut by_health = BTreeMap::<String, usize>::new();
    for service in services {
        let health = service
            .get("health_status")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .unwrap_or("unknown");
        *by_health.entry(health.to_owned()).or_default() += 1;
    }
    json!({"total_services": services.len(), "by_health": by_health})
}

fn process_table_effect(
    request: &ApiEffectRequest,
    runs: Vec<ServerRun>,
    mut services: Vec<Value>,
    run_events: Vec<ServerRunEvent>,
    service_event_rows: Vec<(i64, String, String, String, String)>,
) -> ApiEffectResponse {
    let limit = query_integer(&request.path_and_query, "limit", 100).clamp(1, 10_000) as usize;
    let query_value = |name: &str| {
        let query = request
            .path_and_query
            .split_once('?')
            .map(|(_, query)| query)
            .unwrap_or_default();
        url::form_urlencoded::parse(query.as_bytes())
            .find_map(|(key, value)| (key == name && !value.is_empty()).then(|| value.into_owned()))
    };
    let status_filter = query_value("status");
    let workflow_filter = query_value("workflow_id");
    let conversation_filter = query_value("conversation_id");
    let scope = security_scope_value(&request.principal);

    let mut processes = runs
        .into_iter()
        .filter(|run| {
            status_filter
                .as_deref()
                .is_none_or(|status| run.status == status)
        })
        .filter(|run| {
            workflow_filter
                .as_deref()
                .is_none_or(|workflow| run.workflow_id == workflow)
        })
        .filter(|run| {
            conversation_filter
                .as_deref()
                .is_none_or(|conversation| run.conversation_id == conversation)
        })
        .take(limit)
        .map(|run| {
            let related_events = run_events
                .iter()
                .filter(|event| event.run_id == run.run_id)
                .take(50)
                .collect::<Vec<_>>();
            let last_event = related_events.last();
            json!({
                "process_id": run.run_id,
                "process_kind": "workflow_run",
                "status": run.status,
                "workflow_id": run.workflow_id,
                "conversation_id": run.conversation_id,
                "user_id": run.user_id,
                "user_turn_node_id": run.user_turn_node_id,
                "assistant_turn_node_id": run.assistant_turn_node_id,
                "created_at_ms": run.created_at_ms,
                "updated_at_ms": run.updated_at_ms,
                "started_at_ms": run.started_at_ms,
                "finished_at_ms": run.finished_at_ms,
                "terminal": matches!(run.status.as_str(), "succeeded" | "failed" | "cancelled"),
                "event_count": related_events.len(),
                "last_event_type": last_event.map(|event| event.event_type.as_str()),
                "last_event_seq": last_event.map(|event| event.seq),
                "owner": run.user_id,
                "namespace": scope["execution_namespace"],
                "storage_namespace": scope["storage_namespace"],
                "security_scope": scope["security_scope"],
            })
        })
        .collect::<Vec<_>>();

    services.sort_by(|left, right| {
        left["service_id"]
            .as_str()
            .cmp(&right["service_id"].as_str())
    });
    services.truncate(limit);
    let mut current_service_events = BTreeMap::<String, String>::new();
    for (_seq, entity_kind, entity_id, op, payload_json) in service_event_rows {
        if entity_kind != "node" {
            continue;
        }
        match op.to_ascii_uppercase().as_str() {
            "DELETE" | "TOMBSTONE" | "REMOVE" => {
                current_service_events.remove(&entity_id);
                continue;
            }
            "ADD" | "REPLACE" | "UPSERT" => {}
            _ => continue,
        }
        let Ok(payload) = serde_json::from_str::<Value>(&payload_json) else {
            continue;
        };
        let Some(metadata) = payload.get("metadata").and_then(Value::as_object) else {
            continue;
        };
        if metadata.get("entity_type").and_then(Value::as_str) == Some("service_event")
            && let Some(service_id) = metadata.get("service_id").and_then(Value::as_str)
        {
            current_service_events.insert(entity_id, service_id.to_owned());
        }
    }
    let mut service_event_counts = BTreeMap::<String, usize>::new();
    for service_id in current_service_events.into_values() {
        *service_event_counts.entry(service_id).or_default() += 1;
    }

    for service in services {
        let service_id = service["service_id"].as_str().unwrap_or_default();
        let service_status = service["lifecycle_status"].as_str().unwrap_or_default();
        let target_ref = service["target_ref"].as_str().unwrap_or_default();
        let target_config = service.get("target_config").and_then(Value::as_object);
        let service_conversation = target_config
            .and_then(|config| config.get("conversation_id"))
            .and_then(Value::as_str);
        if status_filter
            .as_deref()
            .is_some_and(|status| status != service_status)
            || workflow_filter
                .as_deref()
                .is_some_and(|workflow| workflow != target_ref)
            || conversation_filter
                .as_deref()
                .is_some_and(|conversation| Some(conversation) != service_conversation)
        {
            continue;
        }
        processes.push(json!({
            "process_id": service_id,
            "process_kind": "service",
            "status": service_status,
            "workflow_id": if service["target_kind"] == "workflow" { service.get("target_ref") } else { None },
            "conversation_id": service_conversation,
            "user_id": Value::Null,
            "user_turn_node_id": Value::Null,
            "assistant_turn_node_id": Value::Null,
            "created_at_ms": service.get("created_at_ms"),
            "updated_at_ms": service.get("updated_at_ms"),
            "started_at_ms": service.get("current_child_started_at_ms"),
            "finished_at_ms": Value::Null,
            "terminal": !service["enabled"].as_bool().unwrap_or(false),
            "event_count": service_event_counts.get(service_id).copied().unwrap_or_default().min(200),
            "last_event_type": Value::Null,
            "last_event_seq": Value::Null,
            "owner": Value::Null,
            "namespace": service.get("execution_namespace"),
            "storage_namespace": service.get("storage_namespace"),
            "security_scope": service.get("security_scope"),
            "service_kind": service.get("service_kind"),
            "health_status": service.get("health_status"),
            "last_heartbeat_ms": service.get("last_heartbeat_ms"),
            "restart_count": service.get("restart_count"),
            "last_trigger_type": service.get("last_trigger_type"),
            "current_child_run_id": service.get("current_child_run_id"),
            "current_child_status": service.get("current_child_status"),
        }));
    }
    processes.sort_by(|left, right| {
        let left_key = (
            left["updated_at_ms"].as_i64().unwrap_or_default(),
            left["process_kind"].as_str().unwrap_or_default(),
            left["process_id"].as_str().unwrap_or_default(),
        );
        let right_key = (
            right["updated_at_ms"].as_i64().unwrap_or_default(),
            right["process_kind"].as_str().unwrap_or_default(),
            right["process_id"].as_str().unwrap_or_default(),
        );
        right_key.cmp(&left_key)
    });
    if request.path_and_query.split('?').next() == Some("/api/workflow/blocked-runs") {
        processes.retain(|process| {
            matches!(
                process["status"].as_str(),
                Some("blocked" | "waiting" | "suspended" | "cancelling")
            )
        });
    }
    json_effect(StatusCode::OK, json!({"processes": processes}))
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#operational_effect; python=kogwistar/server/chat_service.py#ChatRunService.operator_dashboard; fixture=contracts/golden/operator-dashboard-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/workflow_monitoring.rs#sqlite_operator_dashboard_requires_project_view_and_separates_blocked_runs_from_inbox; python_test=tests/server/test_service_daemon_model.py#test_service_operator_dashboard_round_trip

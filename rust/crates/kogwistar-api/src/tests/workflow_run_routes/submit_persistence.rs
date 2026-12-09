// PYTHON_PARITY_NOTE_V1: SQLite MCP submit/cancel persist effects, cancel response matches shared schema, and terminal retry adds no run event; Python counterparts verify submit/cancel behavior and authorization. rust=rust/crates/kogwistar-api/src/tests/workflow_run_routes.rs#sqlite_mcp_run_submit_persists_admission; python=tests/mcp/test_chat_mcp_workflow_runtime_design.py#test_mcp_workflow_runtime_submit_cancel+test_mcp_workflow_run_cancel_matches_shared_contract+test_mcp_workflow_run_submit_matches_shared_contract+test_mcp_workflow_run_submit_denies_missing_capabilities_before_admission; fixture=contracts/golden/workflow-run-submit-mcp-v1.json,contracts/golden/workflow-run-cancel-mcp-v1.json
#[tokio::test]
async fn sqlite_mcp_run_submit_persists_admission() {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
    use std::sync::Arc;
    use tower::ServiceExt;

    let path = std::env::temp_dir().join(format!(
        "kogwistar-sqlite-mcp-submit-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let service = SqliteRunApplicationService::open(&path).unwrap();
    let contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/workflow-run-submit-mcp-v1.json"
    ))
    .unwrap();
    let expected_owner = contract["python_service_arguments"]["user_id"]
        .as_str()
        .unwrap();
    let secret = b"sqlite-mcp-submit-secret";
    let token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub":expected_owner, "user_id":expected_owner, "role":"rw", "ns":["workflow"],
            "capabilities":["spawn_process", "workflow.run.write"],
            "iss":"local", "exp":4102444800_u64
        }),
        &EncodingKey::from_secret(secret),
    )
    .unwrap();
    let app = router_with_application(
        ApiState {
            health: snapshot(),
            required_roles: Vec::new(),
            implementation: ImplementationSnapshot::default(),
            auth: AuthConfig {
                mode: "jwt".to_owned(),
                algorithm: Some("HS256".to_owned()),
                key: Some(String::from_utf8(secret.to_vec()).unwrap()),
                issuer: Some("local".to_owned()),
                ..AuthConfig::default()
            },
        },
        Arc::new(service.clone()),
    );
    let mut arguments = contract["arguments"].clone();
    arguments["user_id"] = json!("caller-controlled-owner");

    let submit_without_spawn_token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub":expected_owner, "user_id":expected_owner, "role":"rw", "ns":["workflow"],
            "capabilities":["workflow.run.write"],
            "iss":"local", "exp":4102444800_u64
        }),
        &EncodingKey::from_secret(secret),
    )
    .unwrap();
    let denied_submit = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header(
                    "authorization",
                    format!("Bearer {submit_without_spawn_token}"),
                )
                .body(Body::from(
                    json!({
                        "jsonrpc":"2.0", "id":"sqlite-submit-denied", "method":"tools/call",
                        "params":{"name":contract["tool"], "arguments":arguments.clone()}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(denied_submit.status(), StatusCode::OK);
    let denied_submit_body = to_bytes(denied_submit.into_body(), 8192).await.unwrap();
    let denied_submit_data = String::from_utf8(denied_submit_body.to_vec()).unwrap();
    let denied_submit_message = denied_submit_data
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap();
    let denied_submit_payload: Value = serde_json::from_str(denied_submit_message).unwrap();
    assert_eq!(
        denied_submit_payload["result"]["isError"], true,
        "{denied_submit_payload}"
    );
    let after_denied_submit = kogwistar_store_sqlite::SqliteStore::open(&path).unwrap();
    assert!(
        after_denied_submit
            .list_server_runs(
                None,
                Some("workflow-contract"),
                Some("conversation-contract"),
                20
            )
            .unwrap()
            .is_empty()
    );
    drop(after_denied_submit);

    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header("authorization", format!("Bearer {token}"))
                .body(Body::from(
                    json!({
                        "jsonrpc":"2.0", "id":"sqlite-submit", "method":"tools/call",
                        "params":{"name":contract["tool"], "arguments":arguments}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 8192).await.unwrap();
    let data = String::from_utf8(body.to_vec()).unwrap();
    let message = data
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap();
    let payload: Value = serde_json::from_str(message).unwrap();
    assert_ne!(payload["result"]["isError"], true, "{payload}");
    let result = &payload["result"]["structuredContent"];
    let expected = &contract["result"];
    for field in [
        "conversation_id",
        "workflow_id",
        "turn_node_id",
        "status",
        "priority_class",
        "token_budget",
        "time_budget_ms",
        "admission",
    ] {
        assert_eq!(result[field], expected[field], "field {field}");
    }
    let run_id = result["run_id"].as_str().unwrap();
    assert!(!run_id.is_empty());

    let reopened = kogwistar_store_sqlite::SqliteStore::open(&path).unwrap();
    let persisted = reopened.get_server_run(run_id).unwrap().unwrap();
    assert_eq!(persisted.workflow_id, "workflow-contract");
    assert_eq!(persisted.conversation_id, "conversation-contract");
    assert_eq!(persisted.user_id.as_deref(), Some(expected_owner));
    assert_eq!(persisted.status, "queued");
    let before_denial_event_count =
        kogwistar_store::ServerRunReadStore::server_run_events(&reopened, run_id, 0, 100)
            .await
            .unwrap()
            .len();

    drop(reopened);

    let read_only_token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub":"alice", "user_id":"alice", "role":"rw", "ns":["workflow"],
            "capabilities":["workflow.run.read"],
            "iss":"local", "exp":4102444800_u64
        }),
        &EncodingKey::from_secret(secret),
    )
    .unwrap();

    let cancel = |bearer: &str| {
        Request::builder()
            .method("POST")
            .uri("/mcp/workflow")
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .header("authorization", format!("Bearer {bearer}"))
            .body(Body::from(
                json!({
                    "jsonrpc":"2.0", "id":"sqlite-cancel", "method":"tools/call",
                    "params":{"name":"workflow.run_cancel", "arguments":{"run_id":run_id}}
                })
                .to_string(),
            ))
            .unwrap()
    };

    let denied = app.clone().oneshot(cancel(&read_only_token)).await.unwrap();
    assert_eq!(denied.status(), StatusCode::OK);
    let denied_body = to_bytes(denied.into_body(), 8192).await.unwrap();
    let denied_data = String::from_utf8(denied_body.to_vec()).unwrap();
    let denied_message = denied_data
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap();
    let denied_payload: Value = serde_json::from_str(denied_message).unwrap();
    assert_eq!(
        denied_payload["result"]["isError"], true,
        "{denied_payload}"
    );

    let after_denial = kogwistar_store_sqlite::SqliteStore::open(&path).unwrap();
    assert_eq!(
        after_denial.get_server_run(run_id).unwrap().unwrap().status,
        "queued"
    );
    let before_cancel_event_count =
        kogwistar_store::ServerRunReadStore::server_run_events(&after_denial, run_id, 0, 100)
            .await
            .unwrap()
            .len();
    assert_eq!(
        before_cancel_event_count, before_denial_event_count,
        "denied cancel must not append a durable run event",
    );
    drop(after_denial);

    let cancelled = app.clone().oneshot(cancel(&token)).await.unwrap();
    assert_eq!(cancelled.status(), StatusCode::OK);
    let cancelled_body = to_bytes(cancelled.into_body(), 8192).await.unwrap();
    let cancelled_data = String::from_utf8(cancelled_body.to_vec()).unwrap();
    let cancelled_message = cancelled_data
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap();
    let cancelled_payload: Value = serde_json::from_str(cancelled_message).unwrap();
    let cancel_result = &cancelled_payload["result"]["structuredContent"];
    let cancel_fixture: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/workflow-run-cancel-mcp-v1.json"
    ))
    .unwrap();
    let expected_cancel = &cancel_fixture["result"];
    let mut actual_fields: Vec<_> = cancel_result.as_object().unwrap().keys().collect();
    let mut expected_fields: Vec<_> = expected_cancel.as_object().unwrap().keys().collect();
    actual_fields.sort();
    expected_fields.sort();
    assert_eq!(actual_fields, expected_fields, "MCP cancel response fields");
    assert_eq!(cancel_result["run_id"], run_id);
    assert_eq!(
        cancel_result["conversation_id"],
        expected["conversation_id"]
    );
    assert_eq!(cancel_result["workflow_id"], expected["workflow_id"]);
    assert_eq!(cancel_result["user_id"], expected_owner);
    assert_eq!(cancel_result["user_turn_node_id"], "turn-contract");
    assert_eq!(
        cancel_result["assistant_turn_node_id"],
        expected_cancel["assistant_turn_node_id"]
    );
    assert_eq!(cancel_result["status"], "cancelled");
    assert_eq!(cancel_result["cancel_requested"], true);
    assert_eq!(cancel_result["result"], expected_cancel["result"]);
    assert_eq!(cancel_result["error"], expected_cancel["error"]);
    assert_eq!(cancel_result["terminal"], true);

    let after_cancel = kogwistar_store_sqlite::SqliteStore::open(&path).unwrap();
    assert_eq!(
        after_cancel.get_server_run(run_id).unwrap().unwrap().status,
        "cancelled"
    );
    let first_event_count =
        kogwistar_store::ServerRunReadStore::server_run_events(&after_cancel, run_id, 0, 100)
            .await
            .unwrap();
    let cancel_contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/run-cancel-v1.json"
    ))
    .unwrap();
    assert!(
        first_event_count
            .iter()
            .any(|event| event.event_type == cancel_contract["nonterminal_cancel_event"])
    );
    let first_event_count = first_event_count.len();
    assert!(
        first_event_count > before_cancel_event_count,
        "authorized cancel must append its durable run event",
    );
    drop(after_cancel);

    let retried = app.oneshot(cancel(&token)).await.unwrap();
    assert_eq!(retried.status(), StatusCode::OK);
    let retry_body = to_bytes(retried.into_body(), 8192).await.unwrap();
    let retry_data = String::from_utf8(retry_body.to_vec()).unwrap();
    let retry_message = retry_data
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap();
    let retry_payload: Value = serde_json::from_str(retry_message).unwrap();
    assert_eq!(
        retry_payload["result"]["structuredContent"]["status"],
        "cancelled"
    );

    let after_retry = kogwistar_store_sqlite::SqliteStore::open(&path).unwrap();
    let retry_event_count =
        kogwistar_store::ServerRunReadStore::server_run_events(&after_retry, run_id, 0, 100)
            .await
            .unwrap()
            .len();
    assert_eq!(cancel_contract["terminal_retry_appends_event"], false);
    assert_eq!(
        retry_event_count, first_event_count,
        "retry must not add a duplicate event"
    );
    drop(after_retry);
    drop(service);
    remove_test_sqlite(&path);
}

#[tokio::test]
#[ignore = "requires KOGWISTAR_TEST_PG_DSN; uses a disposable PostgreSQL schema"]
// PYTHON_PARITY_NOTE_V1: Authenticated MCP workflow submission persists the principal owner, not caller-supplied user_id. rust=rust/crates/kogwistar-api/src/tests/workflow_run_routes.rs#postgres_mcp_run_submit_persists_authenticated_owner; python=tests/mcp/test_chat_mcp_workflow_runtime_design.py#test_mcp_workflow_runtime_submit_cancel; fixture=contracts/golden/workflow-run-submit-mcp-v1.json
async fn postgres_mcp_run_submit_persists_authenticated_owner() {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use tower::ServiceExt;

    let dsn = std::env::var("KOGWISTAR_TEST_PG_DSN")
        .expect("ignored PostgreSQL test requires KOGWISTAR_TEST_PG_DSN");
    let schema = format!("rust_mcp_submit_{}", uuid::Uuid::new_v4().simple());
    let service = PostgresRunApplicationService::from_dsn(&dsn, &schema).unwrap();
    service.ensure_graph_type_schemas().await.unwrap();

    let contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/workflow-run-submit-mcp-v1.json"
    ))
    .unwrap();
    let expected_owner = contract["python_service_arguments"]["user_id"]
        .as_str()
        .unwrap();
    let secret = "postgres-mcp-submit-test-secret";
    let token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub":expected_owner, "user_id":expected_owner, "role":"rw", "ns":["workflow"],
            "capabilities":["spawn_process", "workflow.run.write"],
            "iss":"local", "exp":4102444800_u64
        }),
        &EncodingKey::from_secret(secret.as_bytes()),
    )
    .unwrap();
    let app = router_with_application(
        ApiState {
            health: snapshot(),
            required_roles: Vec::new(),
            implementation: ImplementationSnapshot::default(),
            auth: AuthConfig {
                mode: "jwt".to_owned(),
                algorithm: Some("HS256".to_owned()),
                key: Some(secret.to_owned()),
                issuer: Some("local".to_owned()),
                ..AuthConfig::default()
            },
        },
        Arc::new(service.clone()),
    );
    let mut arguments = contract["arguments"].clone();
    arguments["user_id"] = json!("caller-controlled-owner");

    let response = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header("authorization", format!("Bearer {token}"))
                .body(Body::from(
                    json!({
                        "jsonrpc":"2.0", "id":"postgres-submit", "method":"tools/call",
                        "params":{"name":contract["tool"], "arguments":arguments}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 8192).await.unwrap();
    let data = String::from_utf8(body.to_vec()).unwrap();
    let message = data
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("MCP submit response");
    let payload: Value = serde_json::from_str(message).unwrap();
    assert_ne!(payload["result"]["isError"], true, "{payload}");
    let run_id = payload["result"]["structuredContent"]["run_id"]
        .as_str()
        .expect("submitted run ID");
    let persisted = service.store.get_server_run(run_id).await.unwrap().unwrap();
    assert_eq!(persisted.user_id.as_deref(), Some(expected_owner));
    assert_eq!(persisted.workflow_id, contract["arguments"]["workflow_id"]);
    assert_eq!(
        persisted.conversation_id,
        contract["arguments"]["conversation_id"]
    );
}

#[tokio::test]
#[ignore = "requires KOGWISTAR_TEST_PG_DSN; uses a disposable PostgreSQL schema"]
// PYTHON_PARITY_NOTE_V1: PostgreSQL REST/MCP/syscall cancellation preserves scope; denied active calls leave state unchanged, authorized nonterminal termination appends run.cancelling, and terminal MCP retry succeeds without workflow.run.write or appending another event. rust=rust/crates/kogwistar-api/src/tests/workflow_run_routes.rs#postgres_workflow_run_cancel_contract_enforces_scope_and_write_capability; python=tests/mcp/test_chat_mcp_workflow_run_access.py#test_mcp_workflow_run_submit_matches_shared_contract+test_mcp_workflow_run_submit_uses_authenticated_user_over_argument+test_mcp_workflow_run_cancel_denies_missing_write_capability+test_mcp_workflow_runtime_submit_cancel+tests/server/test_chat_server_api_conversation_syscalls.py#test_conversation_syscalls_use_python_postgres_backend; fixture=contracts/golden/workflow-run-submit-mcp-v1.json,contracts/golden/run-cancel-v1.json
async fn postgres_workflow_run_cancel_contract_enforces_scope_and_write_capability() {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use tower::ServiceExt;

    let dsn = std::env::var("KOGWISTAR_TEST_PG_DSN")
        .expect("ignored PostgreSQL test requires KOGWISTAR_TEST_PG_DSN");
    let schema = format!("rust_run_cancel_{}", uuid::Uuid::new_v4().simple());
    let service = PostgresRunApplicationService::from_dsn(&dsn, &schema).unwrap();
    service.ensure_graph_type_schemas().await.unwrap();
    service
        .store
        .create_server_run(ServerRunCreate {
            run_id: "cancel-auth-run".to_owned(),
            conversation_id: "cancel-auth-conversation".to_owned(),
            workflow_id: "cancel-auth-workflow".to_owned(),
            user_id: Some("alice".to_owned()),
            user_turn_node_id: "cancel-auth-turn".to_owned(),
            status: "running".to_owned(),
        })
        .await
        .unwrap();

    for (principal, expected_code) in [
        (
            json!({"sub":"alice", "ns":["conversation"], "capabilities":["workflow.run.write"]}),
            "KOGWISTAR_NAMESPACE_FORBIDDEN",
        ),
        (
            json!({"sub":"alice", "ns":["workflow"], "capabilities":[]}),
            "KOGWISTAR_CAPABILITY_FORBIDDEN",
        ),
    ] {
        let denied = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "POST".to_owned(),
                path_and_query: "/api/workflow/runs/cancel-auth-run/cancel".to_owned(),
                body: Vec::new(),
                principal,
            })
            .await;
        assert_eq!(denied.status, StatusCode::FORBIDDEN.as_u16());
        assert_eq!(
            serde_json::from_slice::<Value>(&denied.body).unwrap()["code"],
            expected_code
        );
    }
    let unchanged = service
        .store
        .get_server_run("cancel-auth-run")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(unchanged.status, "running");
    assert!(!unchanged.cancel_requested);

    let secret = "workflow-run-cancel-mcp-test-secret";
    let token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub": "alice",
            "role": "rw",
            "ns": ["workflow"],
            "capabilities": [],
            "iss": "local",
            "exp": 4102444800_u64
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
    service
        .store
        .create_server_run(ServerRunCreate {
            run_id: "terminal-cancel-run".to_owned(),
            conversation_id: "terminal-cancel-conversation".to_owned(),
            workflow_id: "terminal-cancel-workflow".to_owned(),
            user_id: Some("alice".to_owned()),
            user_turn_node_id: "terminal-cancel-turn".to_owned(),
            status: "cancelled".to_owned(),
        })
        .await
        .unwrap();
    let terminal_retry = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header("authorization", format!("Bearer {token}"))
                .body(Body::from(
                    r#"{"jsonrpc":"2.0","id":"terminal-cancel-retry","method":"tools/call","params":{"name":"workflow.run_cancel","arguments":{"run_id":"terminal-cancel-run"}}}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(terminal_retry.status(), StatusCode::OK);
    let terminal_retry_wire = String::from_utf8(
        to_bytes(terminal_retry.into_body(), 8192)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let terminal_retry_data = terminal_retry_wire
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("terminal MCP cancellation retry result");
    let terminal_retry_payload: Value = serde_json::from_str(terminal_retry_data).unwrap();
    assert_ne!(terminal_retry_payload["result"]["isError"], true);
    assert_eq!(
        terminal_retry_payload["result"]["structuredContent"]["status"],
        "cancelled"
    );
    assert!(
        kogwistar_store::ServerRunReadStore::server_run_events(
            &service.store,
            "terminal-cancel-run",
            0,
            100,
        )
        .await
        .unwrap()
        .is_empty()
    );
    let submit_denial_token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub":"alice", "user_id":"alice", "role":"rw", "ns":["workflow"],
            "capabilities":["workflow.run.write"],
            "iss":"local", "exp":4102444800_u64
        }),
        &EncodingKey::from_secret(secret.as_bytes()),
    )
    .unwrap();
    let submit_denied = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header("authorization", format!("Bearer {submit_denial_token}"))
                .body(Body::from(
                    json!({
                        "jsonrpc":"2.0", "id":"pg-submit-denied", "method":"tools/call",
                        "params":{
                            "name":"workflow.run_submit",
                            "arguments":{
                                "workflow_id":"denied-submit-workflow",
                                "conversation_id":"denied-submit-conversation",
                                "initial_state":{"counter":1}
                            }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(submit_denied.status(), StatusCode::OK);
    let submit_denied_wire = String::from_utf8(
        to_bytes(submit_denied.into_body(), 8192)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let submit_denied_data = submit_denied_wire
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("MCP Streamable HTTP submit denial data");
    let submit_denied_payload: Value = serde_json::from_str(submit_denied_data).unwrap();
    assert_eq!(submit_denied_payload["result"]["isError"], true);
    assert!(
        service
            .store
            .list_server_runs(
                None,
                Some("denied-submit-workflow"),
                Some("denied-submit-conversation"),
                20,
            )
            .await
            .unwrap()
            .is_empty()
    );

    let submit_contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/workflow-run-submit-mcp-v1.json"
    ))
    .unwrap();
    let mut submit_arguments = submit_contract["arguments"].clone();
    submit_arguments["user_id"] = json!("caller-controlled-owner");
    let submit_token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub":"alice", "user_id":"alice", "role":"rw", "ns":["workflow"],
            "capabilities":["spawn_process", "workflow.run.write"],
            "iss":"local", "exp":4102444800_u64
        }),
        &EncodingKey::from_secret(secret.as_bytes()),
    )
    .unwrap();
    let submitted = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header("authorization", format!("Bearer {submit_token}"))
                .body(Body::from(
                    json!({
                        "jsonrpc":"2.0", "id":"pg-submit-accepted", "method":"tools/call",
                        "params":{
                            "name":submit_contract["tool"],
                            "arguments":submit_arguments
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(submitted.status(), StatusCode::OK);
    let submitted_wire = String::from_utf8(
        to_bytes(submitted.into_body(), 8192)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let submitted_data = submitted_wire
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("MCP Streamable HTTP submit data");
    let submitted_payload: Value = serde_json::from_str(submitted_data).unwrap();
    assert_ne!(
        submitted_payload["result"]["isError"], true,
        "{submitted_payload}"
    );
    let submitted_result = &submitted_payload["result"]["structuredContent"];
    let expected_result = &submit_contract["result"];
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
        assert_eq!(
            submitted_result[field], expected_result[field],
            "field {field}"
        );
    }
    let submitted_run_id = submitted_result["run_id"].as_str().unwrap();
    assert!(!submitted_run_id.is_empty());
    let persisted_submit = service
        .store
        .get_server_run(submitted_run_id)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(persisted_submit.workflow_id, "workflow-contract");
    assert_eq!(persisted_submit.conversation_id, "conversation-contract");
    assert_eq!(persisted_submit.user_id.as_deref(), Some("alice"));
    assert_eq!(persisted_submit.status, "queued");
    let submit_events = kogwistar_store::ServerRunReadStore::server_run_events(
        &service.store,
        submitted_run_id,
        0,
        100,
    )
    .await
    .unwrap();
    let created_event = submit_events.first().expect("durable run.created event");
    assert_eq!(created_event.seq, 1);
    assert_eq!(created_event.event_type, "run.created");
    let created_payload: Value = serde_json::from_str(&created_event.payload_json).unwrap();
    assert_eq!(created_payload["run_id"], submitted_run_id);
    assert_eq!(created_payload["workflow_id"], "workflow-contract");
    assert_eq!(created_payload["conversation_id"], "conversation-contract");
    assert_eq!(created_payload["status"], "queued");

    let mcp_denied = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header("authorization", format!("Bearer {token}"))
                .body(Body::from(
                    r#"{"jsonrpc":"2.0","id":"cancel-denied","method":"tools/call","params":{"name":"workflow.run_cancel","arguments":{"run_id":"cancel-auth-run"}}}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mcp_denied.status(), StatusCode::OK);
    let mcp_wire = String::from_utf8(
        to_bytes(mcp_denied.into_body(), 8192)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let mcp_data = mcp_wire
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("MCP Streamable HTTP result data");
    let mcp_denied: Value = serde_json::from_str(mcp_data).unwrap();
    assert_eq!(mcp_denied["result"]["isError"], true);
    assert!(
        !mcp_denied["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .is_empty()
    );
    let unchanged_after_mcp = service
        .store
        .get_server_run("cancel-auth-run")
        .await
        .unwrap()
        .unwrap();
    assert_eq!(unchanged_after_mcp.status, "running");
    assert!(!unchanged_after_mcp.cancel_requested);

    let accepted = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/api/workflow/runs/cancel-auth-run/cancel".to_owned(),
            body: Vec::new(),
            principal: json!({"sub":"alice", "ns":["workflow"], "capabilities":["workflow.run.write"]}),
        })
        .await;
    let contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/run-cancel-v1.json"
    ))
    .unwrap();
    assert_eq!(
        accepted.status,
        contract["accepted_status"].as_u64().unwrap() as u16
    );
    assert_eq!(
        contract["workflow_route"],
        "POST /api/workflow/runs/{run_id}/cancel"
    );
    let body: Value = serde_json::from_slice(&accepted.body).unwrap();
    for field in contract["required_fields"].as_array().unwrap() {
        let field = field.as_str().unwrap();
        assert!(body.get(field).is_some(), "missing {field}");
    }
    assert!(
        contract["accepted_run_statuses"]
            .as_array()
            .unwrap()
            .contains(&body["status"])
    );
    assert_eq!(body["cancel_requested"], true);

    let first_cancel_events = kogwistar_store::ServerRunReadStore::server_run_events(
        &service.store,
        "cancel-auth-run",
        0,
        100,
    )
    .await
    .unwrap();
    assert_eq!(first_cancel_events.len(), 1);
    assert_eq!(
        first_cancel_events[0].event_type,
        contract["nonterminal_cancel_event"]
    );

    let event_count_before_retry = kogwistar_store::ServerRunReadStore::server_run_events(
        &service.store,
        "cancel-auth-run",
        0,
        100,
    )
    .await
    .unwrap()
    .len();
    let retry_token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub":"alice", "role":"rw", "ns":["workflow"],
            "capabilities":["workflow.run.write"], "iss":"local", "exp":4102444800_u64
        }),
        &EncodingKey::from_secret(secret.as_bytes()),
    )
    .unwrap();
    let mcp_retry = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header("authorization", format!("Bearer {retry_token}"))
                .body(Body::from(
                    r#"{"jsonrpc":"2.0","id":"cancel-retry","method":"tools/call","params":{"name":"workflow.run_cancel","arguments":{"run_id":"cancel-auth-run"}}}"#,
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(mcp_retry.status(), StatusCode::OK);
    let retry_wire = String::from_utf8(
        to_bytes(mcp_retry.into_body(), 8192)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    let retry_data = retry_wire
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .expect("MCP Streamable HTTP retry result data");
    let retry_value: Value = serde_json::from_str(retry_data).unwrap();
    assert_ne!(retry_value["result"]["isError"], true, "{retry_value}");
    let retry_result = &retry_value["result"]["structuredContent"];
    for field in contract["required_fields"].as_array().unwrap() {
        let field = field.as_str().unwrap();
        if field != "updated_at_ms" {
            assert_eq!(retry_result[field], body[field], "retry field {field}");
        }
    }
    assert!(
        retry_result["updated_at_ms"].as_i64().unwrap() >= body["updated_at_ms"].as_i64().unwrap()
    );
    let event_count_after_retry = kogwistar_store::ServerRunReadStore::server_run_events(
        &service.store,
        "cancel-auth-run",
        0,
        100,
    )
    .await
    .unwrap()
    .len();
    assert_eq!(event_count_after_retry, event_count_before_retry + 1);
    let retry_events = kogwistar_store::ServerRunReadStore::server_run_events(
        &service.store,
        "cancel-auth-run",
        0,
        100,
    )
    .await
    .unwrap();
    assert_eq!(
        retry_events.last().unwrap().event_type,
        contract["nonterminal_cancel_event"]
    );

    let syscall_principal = json!({
        "sub":"alice",
        "role":"rw",
        "ns":["workflow"],
        "capabilities":["spawn_process", "workflow.run.write"]
    });
    let spawned = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/api/syscall/v1/spawn_process".to_owned(),
            body: serde_json::to_vec(&json!({
                "version":"v1",
                "op":"spawn_process",
                "args":{
                    "workflow_id":"postgres-syscall-lifecycle",
                    "conversation_id":"postgres-syscall-conversation",
                    "user_id":"alice",
                    "initial_state":{"source":"postgres-syscall"}
                }
            }))
            .unwrap(),
            principal: syscall_principal.clone(),
        })
        .await;
    assert_eq!(spawned.status, StatusCode::OK.as_u16());
    let spawned: Value = serde_json::from_slice(&spawned.body).unwrap();
    assert_eq!(spawned["version"], "v1");
    assert_eq!(spawned["op"], "spawn_process");
    assert_eq!(spawned["status"], "ok");
    let submit_contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/workflow-run-submit-http-v1.json"
    ))
    .unwrap();
    let spawned_result = &spawned["result"];
    assert!(
        submit_contract["required_common_fields"]
            .as_array()
            .unwrap()
            .iter()
            .all(|field| spawned_result.get(field.as_str().unwrap()).is_some())
    );
    for (field, value) in submit_contract["expected_common_values"]
        .as_object()
        .unwrap()
    {
        assert_eq!(&spawned_result[field], value, "field {field}");
    }
    let syscall_run_id = spawned["result"]["run_id"].as_str().unwrap();
    assert!(
        service
            .store
            .get_server_run(syscall_run_id)
            .await
            .unwrap()
            .is_some()
    );
    let terminate_errors: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/syscall-terminate-errors-v1.json"
    ))
    .unwrap();
    for (args, expected_status) in [
        (
            json!({}),
            terminate_errors["missing_run_id_status"].as_u64().unwrap() as u16,
        ),
        (
            json!({"run_id":"unknown-postgres-run"}),
            terminate_errors["unknown_run_id_status"].as_u64().unwrap() as u16,
        ),
    ] {
        let invalid_termination = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "POST".to_owned(),
                path_and_query: "/api/syscall/v1/terminate_process".to_owned(),
                body: serde_json::to_vec(
                    &json!({"version":"v1", "op":"terminate_process", "args":args}),
                )
                .unwrap(),
                principal: syscall_principal.clone(),
            })
            .await;
        assert_eq!(invalid_termination.status, expected_status);
    }
    assert!(
        !service
            .store
            .get_server_run(syscall_run_id)
            .await
            .unwrap()
            .unwrap()
            .cancel_requested
    );
    let resume_errors: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/syscall-resume-errors-v1.json"
    ))
    .unwrap();
    for (args, expected_status) in [
        (
            json!({}),
            resume_errors["missing_run_id_status"].as_u64().unwrap() as u16,
        ),
        (
            json!({
                "run_id":"unknown-postgres-run", "workflow_id":"unknown-workflow",
                "conversation_id":"unknown-conversation", "turn_node_id":"unknown-turn",
                "suspended_node_id":"unknown-node", "suspended_token_id":"unknown-token",
                "client_result":{}
            }),
            resume_errors["unknown_run_id_status"].as_u64().unwrap() as u16,
        ),
    ] {
        let invalid_resume = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "POST".to_owned(),
                path_and_query: "/api/syscall/v1/resume".to_owned(),
                body: serde_json::to_vec(&json!({"version":"v1", "op":"resume", "args":args}))
                    .unwrap(),
                principal: syscall_principal.clone(),
            })
            .await;
        assert_eq!(invalid_resume.status, expected_status);
    }
    assert!(
        !service
            .store
            .get_server_run(syscall_run_id)
            .await
            .unwrap()
            .unwrap()
            .cancel_requested
    );

    let cancel_contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/run-cancel-v1.json"
    ))
    .unwrap();
    let events_before_termination = kogwistar_store::ServerRunReadStore::server_run_events(
        &service.store,
        syscall_run_id,
        0,
        100,
    )
    .await
    .unwrap();
    let denied_termination = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/api/syscall/v1/terminate_process".to_owned(),
            body: serde_json::to_vec(&json!({
                "version":"v1",
                "op":"terminate_process",
                "args":{"run_id":syscall_run_id}
            }))
            .unwrap(),
            principal: json!({
                "sub":"alice", "role":"rw", "ns":["workflow"],
                "capabilities":["workflow.run.read"]
            }),
        })
        .await;
    assert_eq!(denied_termination.status, StatusCode::FORBIDDEN.as_u16());
    assert!(
        !service
            .store
            .get_server_run(syscall_run_id)
            .await
            .unwrap()
            .unwrap()
            .cancel_requested
    );

    let terminated = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/api/syscall/v1/terminate_process".to_owned(),
            body: serde_json::to_vec(&json!({
                "version":"v1",
                "op":"terminate_process",
                "args":{"run_id":syscall_run_id}
            }))
            .unwrap(),
            principal: syscall_principal.clone(),
        })
        .await;
    assert_eq!(terminated.status, StatusCode::OK.as_u16());
    let terminated: Value = serde_json::from_slice(&terminated.body).unwrap();
    assert_eq!(terminated["version"], "v1");
    assert_eq!(terminated["op"], "terminate_process");
    assert_eq!(terminated["status"], "ok");
    for field in cancel_contract["required_fields"].as_array().unwrap() {
        let field = field.as_str().unwrap();
        assert!(terminated["result"].get(field).is_some(), "missing {field}");
    }
    assert!(
        cancel_contract["accepted_run_statuses"]
            .as_array()
            .unwrap()
            .contains(&terminated["result"]["status"])
    );
    assert_eq!(terminated["result"]["cancel_requested"], true);
    let events_after_termination = kogwistar_store::ServerRunReadStore::server_run_events(
        &service.store,
        syscall_run_id,
        0,
        100,
    )
    .await
    .unwrap();
    let cancel_event = cancel_contract["nonterminal_cancel_event"]
        .as_str()
        .unwrap();
    let count_cancel_events = |events: &[kogwistar_store::ServerRunEvent]| {
        events
            .iter()
            .filter(|event| event.event_type == cancel_event)
            .count()
    };
    assert_eq!(
        count_cancel_events(&events_after_termination),
        count_cancel_events(&events_before_termination) + 1
    );
    assert!(
        service
            .store
            .get_server_run(syscall_run_id)
            .await
            .unwrap()
            .unwrap()
            .cancel_requested
    );
    let repeated_termination = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/api/syscall/v1/terminate_process".to_owned(),
            body: serde_json::to_vec(&json!({
                "version":"v1",
                "op":"terminate_process",
                "args":{"run_id":syscall_run_id}
            }))
            .unwrap(),
            principal: syscall_principal,
        })
        .await;
    assert_eq!(repeated_termination.status, StatusCode::OK.as_u16());
    let repeated_termination: Value = serde_json::from_slice(&repeated_termination.body).unwrap();
    assert!(
        cancel_contract["accepted_run_statuses"]
            .as_array()
            .unwrap()
            .contains(&repeated_termination["result"]["status"])
    );
    assert_eq!(repeated_termination["result"]["cancel_requested"], true);
    let events_after_terminal_retry = kogwistar_store::ServerRunReadStore::server_run_events(
        &service.store,
        syscall_run_id,
        0,
        100,
    )
    .await
    .unwrap();
    assert_eq!(
        count_cancel_events(&events_after_terminal_retry),
        count_cancel_events(&events_after_termination)
    );
}

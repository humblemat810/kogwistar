#[test]
fn resume_wait_for_completion_defaults_to_sync_and_accepts_explicit_false() {
    assert!(query_boolean(
        "/api/workflow/runs/run-1/resume",
        "wait_for_completion",
        true
    ));
    assert!(query_boolean(
        "/api/workflow/runs/run-1/resume?wait_for_completion=true",
        "wait_for_completion",
        true
    ));
    assert!(!query_boolean(
        "/api/workflow/runs/run-1/resume?wait_for_completion=false",
        "wait_for_completion",
        true
    ));
    assert!(query_boolean(
        "/api/workflow/runs/run-1/resume?wait_for_completion=invalid",
        "wait_for_completion",
        true
    ));
}

#[tokio::test]
#[ignore = "requires KOGWISTAR_TEST_PG_DSN; uses a disposable PostgreSQL schema"]
async fn postgres_resume_syscall_resumes_persisted_suspended_token() {
    let dsn = std::env::var("KOGWISTAR_TEST_PG_DSN")
        .expect("ignored PostgreSQL test requires KOGWISTAR_TEST_PG_DSN");
    let resume_contract = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/workflow-run-resume-result-v1.json"
    ))
    .unwrap();
    postgres_resume_roundtrip(false, &dsn, resume_contract).await;
}

#[tokio::test]
#[ignore = "requires KOGWISTAR_TEST_PG_DSN; uses a disposable PostgreSQL schema"]
async fn postgres_mcp_resume_continues_persisted_suspended_token() {
    let dsn = std::env::var("KOGWISTAR_TEST_PG_DSN")
        .expect("ignored PostgreSQL test requires KOGWISTAR_TEST_PG_DSN");
    let resume_contract = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/workflow-run-resume-result-v1.json"
    ))
    .unwrap();
    postgres_resume_roundtrip(true, &dsn, resume_contract).await;
}

async fn postgres_resume_roundtrip(resume_via_mcp: bool, dsn: &str, contract: Value) {
    use kogwistar_store::{ProjectionReadStore, RUNTIME_CURRENT_STATE_NAMESPACE};

    let schema = format!("rust_syscall_resume_{}", uuid::Uuid::new_v4().simple());
    let service = PostgresRunApplicationService::from_dsn(dsn, &schema).unwrap();
    service.ensure_graph_type_schemas().await.unwrap();
    let run_id = "postgres-resume-syscall-run";
    let workflow_id = "postgres-resume-syscall-workflow";
    let conversation_id = "postgres-resume-syscall-conversation";
    let principal = json!({
        "sub":"postgres-resume-owner", "role":"rw", "ns":["workflow"],
        "capabilities":["spawn_process", "workflow.run.write"],
        "iss":"local", "exp":4102444800_u64
    });
    let submitted = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/api/workflow/runs".to_owned(),
            body: serde_json::to_vec(&json!({
                "run_id":run_id,
                "workflow_id":workflow_id,
                "conversation_id":conversation_id,
                "turn_node_id":"postgres-resume-turn"
            }))
            .unwrap(),
            principal: principal.clone(),
        })
        .await;
    assert_eq!(submitted.status, StatusCode::ACCEPTED.as_u16());

    let claimed = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/internal/runtime/claim".to_owned(),
            body: serde_json::to_vec(&json!({
                "claimed_by":"postgres-test-suspender", "limit":1, "lease_seconds":60
            }))
            .unwrap(),
            principal: principal.clone(),
        })
        .await;
    assert_eq!(claimed.status, StatusCode::OK.as_u16());
    let claimed: Value = serde_json::from_slice(&claimed.body).unwrap();
    let work = &claimed["work"][0];
    let suspended = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/internal/runtime/results".to_owned(),
            body: serde_json::to_vec(&json!({
                "handoff": {
                    "message_id":work["message_id"], "claimed_by":work["claimed_by"],
                    "run_id":work["run_id"], "step_id":work["step_id"],
                    "correlation_id":work["correlation_id"]
                },
                "effect": {
                    "contract_version":1, "effect_id":"postgres-suspend-for-syscall-resume",
                    "status":"suspended", "state_update":[["u", {"before_suspend":true}]],
                    "successors":[], "wait_reason":"approval",
                    "resume_payload":{"question":"continue?"}
                }
            }))
            .unwrap(),
            principal: principal.clone(),
        })
        .await;
    assert_eq!(
        suspended.status,
        StatusCode::OK.as_u16(),
        "{}",
        String::from_utf8_lossy(&suspended.body)
    );
    let projection = ProjectionReadStore::named_projection(
        &service.store,
        RUNTIME_CURRENT_STATE_NAMESPACE,
        run_id,
    )
    .await
    .unwrap()
    .unwrap();
    let state: RecordedRuntimeState =
        serde_json::from_value(Value::Object(projection.payload)).unwrap();
    let (node_id, _, token_id, _) = state.frontier.suspended[0].clone();

    let resume_future = if resume_via_mcp {
        use axum::body::{Body, to_bytes};
        use axum::http::Request;
        use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
        use std::sync::Arc;
        use tower::ServiceExt;

        let secret = "postgres-mcp-resume-secret";
        let token = encode(
            &Header::new(Algorithm::HS256),
            &principal,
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
        let resume_arguments = json!({
            "run_id":run_id,
            "workflow_id":workflow_id,
            "conversation_id":conversation_id,
            "turn_node_id":"postgres-resume-turn",
            "suspended_node_id":node_id,
            "suspended_token_id":token_id,
            "client_result":{"approved":true}
        });
        let call_resume = move |request_id: &str| {
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header("authorization", format!("Bearer {token}"))
                .body(Body::from(json!({
                    "jsonrpc":"2.0", "id":request_id,
                    "method":"tools/call",
                    "params":{"name":"workflow.run_resume", "arguments":resume_arguments.clone()}
                }).to_string()))
                .unwrap()
        };
        let retry_service = service.clone();
        tokio::spawn(async move {
            async fn response_payload(response: axum::response::Response) -> (StatusCode, Value) {
                let status = response.status();
                let wire = to_bytes(response.into_body(), 8192).await.unwrap();
                let data = String::from_utf8(wire.to_vec()).unwrap();
                let payload = data
                    .lines()
                    .find_map(|line| line.strip_prefix("data: "))
                    .and_then(|line| serde_json::from_str::<Value>(line).ok())
                    .unwrap();
                (status, payload)
            }

            let (response_a, response_b) = tokio::join!(
                app.clone().oneshot(call_resume("postgres-resume-a")),
                app.clone().oneshot(call_resume("postgres-resume-b")),
            );
            let (status_a, payload_a) = response_payload(response_a.unwrap()).await;
            let (status_b, payload_b) = response_payload(response_b.unwrap()).await;
            assert_eq!(status_a, StatusCode::OK);
            assert_eq!(status_b, StatusCode::OK);
            let a_succeeded =
                payload_a["result"]["isError"] != true && !payload_a["error"].is_object();
            let b_succeeded =
                payload_b["result"]["isError"] != true && !payload_b["error"].is_object();
            assert_ne!(a_succeeded, b_succeeded, "{payload_a}; {payload_b}");
            let payload = if a_succeeded { payload_a } else { payload_b };
            let event_count = kogwistar_store::ServerRunReadStore::server_run_events(
                &retry_service.store,
                run_id,
                0,
                100,
            )
            .await
            .unwrap()
            .len();
            let retry = app
                .oneshot(call_resume("postgres-resume-retry"))
                .await
                .unwrap();
            assert_eq!(retry.status(), StatusCode::OK);
            let wire = to_bytes(retry.into_body(), 8192).await.unwrap();
            let data = String::from_utf8(wire.to_vec()).unwrap();
            let retry_payload = data
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .and_then(|line| serde_json::from_str::<Value>(line).ok())
                .unwrap();
            assert_eq!(retry_payload["result"]["isError"], true);
            assert_eq!(
                kogwistar_store::ServerRunReadStore::server_run_events(
                    &retry_service.store,
                    run_id,
                    0,
                    100
                )
                .await
                .unwrap()
                .len(),
                event_count,
                "replayed MCP resume must not append duplicate run events"
            );
            Ok::<Value, String>(payload["result"]["structuredContent"].clone())
        })
    } else {
        let resume_service = service.clone();
        tokio::spawn(async move {
            let response = resume_service.execute(ApiEffectRequest {
                contract_version: 1,
                method: "POST".to_owned(),
                path_and_query: "/api/syscall/v1/resume".to_owned(),
                body: serde_json::to_vec(&json!({
                    "version":"v1", "op":"resume",
                    "args": {
                        "run_id":run_id, "workflow_id":workflow_id,
                        "conversation_id":conversation_id, "turn_node_id":"postgres-resume-turn",
                        "suspended_node_id":node_id, "suspended_token_id":token_id,
                        "client_result":{"approved":true}
                    }
                }))
                .unwrap(),
                principal,
            }).await;
            if !(200..300).contains(&response.status) {
                return Err(String::from_utf8_lossy(&response.body).into_owned());
            }
            let envelope: Value = serde_json::from_slice(&response.body).unwrap();
            Ok::<Value, String>(envelope["result"].clone())
        })
    };
    let mut claimed_work = None;
    for _ in 0..200 {
        let claimed = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "POST".to_owned(),
                path_and_query: "/internal/runtime/claim".to_owned(),
                body: serde_json::to_vec(&json!({
                    "claimed_by":"postgres-test-finisher", "limit":1,
                    "lease_seconds":60, "run_id":run_id
                }))
                .unwrap(),
                principal: json!({
                    "sub":"postgres-resume-owner", "role":"rw", "ns":["workflow"],
                    "capabilities":["workflow.run.write"]
                }),
            })
            .await;
        assert_eq!(claimed.status, StatusCode::OK.as_u16());
        let claimed: Value = serde_json::from_slice(&claimed.body).unwrap();
        if let Some(work) = claimed["work"].as_array().and_then(|items| items.first()) {
            claimed_work = Some(work.clone());
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    let Some(work) = claimed_work else {
        resume_future.abort();
        panic!("PostgreSQL resume did not enqueue claimable continuation within 5 seconds");
    };
    assert_eq!(work["run_id"], run_id);
    let finished = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/internal/runtime/results".to_owned(),
            body: serde_json::to_vec(&json!({
                "handoff": {
                    "message_id":work["message_id"], "claimed_by":work["claimed_by"],
                    "run_id":work["run_id"], "step_id":work["step_id"],
                    "correlation_id":work["correlation_id"]
                },
                "effect": {
                    "contract_version":1,
                    "effect_id":"postgres-finish-after-syscall-resume",
                    "state_update":[["u", {"after_resume":true}]], "successors":[],
                    "result":{"done":true}
                }
            }))
            .unwrap(),
            principal: json!({"role":"rw", "ns":["workflow"]}),
        })
        .await;
    assert_eq!(finished.status, StatusCode::OK.as_u16());

    let resumed = resume_future.await.unwrap().unwrap();
    for field in contract["required_fields"].as_array().unwrap() {
        let field = field.as_str().unwrap();
        assert!(resumed.get(field).is_some(), "missing {field}");
    }
    assert_eq!(resumed["workflow_status"], "succeeded");
    assert_eq!(resumed["final_state"]["after_resume"], true);
    assert_eq!(resumed["budget"], json!({}));

    drop(service);
    let (cleanup, connection) = tokio_postgres::connect(dsn, tokio_postgres::NoTls)
        .await
        .unwrap();
    let cleanup_task = tokio::spawn(connection);
    cleanup
        .batch_execute(&format!(
            "DROP SCHEMA IF EXISTS \"{schema}_conversation\" CASCADE; \
         DROP SCHEMA IF EXISTS \"{schema}_workflow\" CASCADE; \
         DROP SCHEMA IF EXISTS \"{schema}_wisdom\" CASCADE; \
         DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"
        ))
        .await
        .unwrap();
    drop(cleanup);
    cleanup_task.await.unwrap().unwrap();
}

#[tokio::test]
async fn workflow_lineage_checks_authority_before_run_lookup() {
    let sqlite_path = std::env::temp_dir().join(format!(
        "kogwistar-lineage-auth-order-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let sqlite = SqliteRunApplicationService::open(&sqlite_path).unwrap();
    let postgres = PostgresRunApplicationService::from_dsn(
        "postgres://unused:unused@127.0.0.1:1/unused",
        "lineage_auth_order",
    )
    .unwrap();

    for service in [&sqlite as &dyn ApplicationService, &postgres] {
        let response = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "GET".to_owned(),
                path_and_query: "/api/workflow/runs/missing/lineage".to_owned(),
                body: Vec::new(),
                principal: json!({"ns": ["docs"], "capabilities": []}),
            })
            .await;
        assert_eq!(response.status, StatusCode::FORBIDDEN.as_u16());
        assert_eq!(
            serde_json::from_slice::<Value>(&response.body).unwrap()["code"],
            "KOGWISTAR_NAMESPACE_FORBIDDEN"
        );

        let response = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "GET".to_owned(),
                path_and_query: "/api/workflow/runs/missing/lineage".to_owned(),
                body: Vec::new(),
                principal: json!({"ns": ["workflow"], "capabilities": []}),
            })
            .await;
        assert_eq!(response.status, StatusCode::FORBIDDEN.as_u16());
        assert_eq!(
            serde_json::from_slice::<Value>(&response.body).unwrap()["code"],
            "KOGWISTAR_CAPABILITY_FORBIDDEN"
        );
    }

    drop(sqlite);
    remove_test_sqlite(&sqlite_path);
}

#[tokio::test]
async fn resume_contract_checks_authority_before_run_lookup() {
    let sqlite_path = std::env::temp_dir().join(format!(
        "kogwistar-resume-contract-auth-order-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let sqlite = SqliteRunApplicationService::open(&sqlite_path).unwrap();
    let postgres = PostgresRunApplicationService::from_dsn(
        "postgres://unused:unused@127.0.0.1:1/unused",
        "resume_contract_auth_order",
    )
    .unwrap();

    for service in [&sqlite as &dyn ApplicationService, &postgres] {
        for (principal, expected_code) in [
            (
                json!({"ns": ["conversation"], "capabilities": ["workflow.run.read"]}),
                "KOGWISTAR_NAMESPACE_FORBIDDEN",
            ),
            (
                json!({"ns": ["workflow"], "capabilities": []}),
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
            ),
        ] {
            let response = service
                .execute(ApiEffectRequest {
                    contract_version: 1,
                    method: "GET".to_owned(),
                    path_and_query: "/api/workflow/runs/missing/resume-contract".to_owned(),
                    body: Vec::new(),
                    principal,
                })
                .await;
            assert_eq!(response.status, StatusCode::FORBIDDEN.as_u16());
            assert_eq!(
                serde_json::from_slice::<Value>(&response.body).unwrap()["code"],
                expected_code
            );
        }
    }

    drop(sqlite);
    remove_test_sqlite(&sqlite_path);
}

#[tokio::test]
async fn resume_effect_checks_authority_before_run_lookup() {
    let sqlite_path = std::env::temp_dir().join(format!(
        "kogwistar-resume-effect-auth-order-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let sqlite = SqliteRunApplicationService::open(&sqlite_path).unwrap();
    let postgres = PostgresRunApplicationService::from_dsn(
        "postgres://unused:unused@127.0.0.1:1/unused",
        "resume_effect_auth_order",
    )
    .unwrap();

    for service in [&sqlite as &dyn ApplicationService, &postgres] {
        for (principal, expected_code) in [
            (
                json!({"ns": ["conversation"], "capabilities": ["workflow.run.write"]}),
                "KOGWISTAR_NAMESPACE_FORBIDDEN",
            ),
            (
                json!({"ns": ["workflow"], "capabilities": []}),
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
            ),
        ] {
            let response = service
                .execute(ApiEffectRequest {
                    contract_version: 1,
                    method: "POST".to_owned(),
                    path_and_query: "/api/workflow/runs/missing/resume".to_owned(),
                    body: Vec::new(),
                    principal,
                })
                .await;
            assert_eq!(response.status, StatusCode::FORBIDDEN.as_u16());
            assert_eq!(
                serde_json::from_slice::<Value>(&response.body).unwrap()["code"],
                expected_code
            );
        }
    }

    drop(sqlite);
    remove_test_sqlite(&sqlite_path);
}

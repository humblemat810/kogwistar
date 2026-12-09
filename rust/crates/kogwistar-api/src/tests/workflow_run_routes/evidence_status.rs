#[tokio::test]
async fn run_evidence_checks_authority_before_run_lookup() {
    let sqlite_path = std::env::temp_dir().join(format!(
        "kogwistar-evidence-auth-order-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let sqlite = SqliteRunApplicationService::open(&sqlite_path).unwrap();
    let postgres = PostgresRunApplicationService::from_dsn(
        "postgres://unused:unused@127.0.0.1:1/unused",
        "evidence_auth_order",
    )
    .unwrap();

    for service in [&sqlite as &dyn ApplicationService, &postgres] {
        let conversation_scope = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "GET".to_owned(),
                path_and_query: "/api/workflow/runs/missing/evidence".to_owned(),
                body: Vec::new(),
                principal: json!({
                    "ns": ["conversation"],
                    "capabilities": ["workflow.run.read", "project_view"]
                }),
            })
            .await;
        assert_eq!(conversation_scope.status, StatusCode::FORBIDDEN.as_u16());
        assert_eq!(
            serde_json::from_slice::<Value>(&conversation_scope.body).unwrap()["code"],
            "KOGWISTAR_NAMESPACE_FORBIDDEN"
        );

        let response = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "GET".to_owned(),
                path_and_query: "/api/workflow/runs/missing/evidence".to_owned(),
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
                path_and_query: "/api/workflow/runs/missing/evidence".to_owned(),
                body: Vec::new(),
                principal: json!({
                    "ns": ["workflow"],
                    "capabilities": ["workflow.run.read"]
                }),
            })
            .await;
        assert_eq!(response.status, StatusCode::FORBIDDEN.as_u16());
        assert_eq!(
            serde_json::from_slice::<Value>(&response.body).unwrap()["code"],
            "KOGWISTAR_CAPABILITY_FORBIDDEN"
        );

        let response = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "GET".to_owned(),
                path_and_query: "/api/workflow/runs/missing/evidence".to_owned(),
                body: Vec::new(),
                principal: json!({
                    "ns": ["workflow"],
                    "capabilities": ["workflow.run.read"]
                }),
            })
            .await;
        assert_eq!(response.status, StatusCode::FORBIDDEN.as_u16());
        assert_eq!(
            serde_json::from_slice::<Value>(&response.body).unwrap()["code"],
            "KOGWISTAR_CAPABILITY_FORBIDDEN"
        );
    }

    let unsupported = sqlite
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "GET".to_owned(),
            path_and_query: "/api/workflow/runs/missing/evidence".to_owned(),
            body: Vec::new(),
            principal: json!({
                "ns": ["workflow"],
                "capabilities": ["workflow.run.read", "project_view"]
            }),
        })
        .await;
    assert_eq!(unsupported.status, StatusCode::SERVICE_UNAVAILABLE.as_u16());
    assert_eq!(
        serde_json::from_slice::<Value>(&unsupported.body).unwrap()["code"],
        "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED"
    );

    drop(sqlite);
    remove_test_sqlite(&sqlite_path);
}

#[test]
fn runtime_run_route_decodes_encoded_run_id_without_splitting_it() {
    assert_eq!(
        runtime_run_namespace("/api/runs/legacy-run?include=events"),
        Some("conversation")
    );
    assert_eq!(
        runtime_run_namespace("/api/runs/evidence-run/evidence"),
        Some("workflow")
    );
    for suffix in [
        "steps",
        "checkpoints",
        "checkpoints/0",
        "replay?target_step_seq=0",
        "resume-contract",
        "resume",
    ] {
        assert_eq!(
            runtime_run_namespace(&format!("/api/runs/workflow-run/{suffix}")),
            Some("workflow"),
            "{suffix}"
        );
    }
    for suffix in ["events", "events/poll", "cancel"] {
        assert_eq!(
            runtime_run_namespace(&format!("/api/runs/conversation-run/{suffix}")),
            Some("conversation"),
            "{suffix}"
        );
    }
    assert_eq!(
        runtime_run_namespace("/api/workflow/runs/workflow-run"),
        Some("workflow")
    );
    assert_eq!(
        runtime_run_route("/api/runs/run%2F42%3Fx/evidence"),
        Some(("run/42?x".to_owned(), vec!["evidence".to_owned()]))
    );
    assert_eq!(
        runtime_run_route("/api/workflow/runs/plain-run/steps"),
        Some(("plain-run".to_owned(), vec!["steps".to_owned()]))
    );
    assert_eq!(runtime_run_route("/api/runs/run%FF/evidence"), None);
}

#[test]
fn rust_run_evidence_projection_matches_shared_v1_contract() {
    let expected: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/run-evidence-v1.json"
    ))
    .unwrap();
    let metadata =
        serde_json::from_value::<BTreeMap<String, Value>>(expected["snapshot_metadata"].clone())
            .unwrap();
    let digest =
        serde_json::to_string(&expected["source_summary"]["evidence_pack_digest"]).unwrap();
    let snapshot = ContextSnapshotV1 {
        schema_version: 1,
        snapshot_node_id: expected["snapshot_node_id"].as_str().unwrap().to_owned(),
        conversation_id: expected["conversation_id"].as_str().unwrap().to_owned(),
        metadata,
        properties: BTreeMap::from([("evidence_pack_digest".to_owned(), json!(digest))]),
    };
    assert_eq!(
        public_run_evidence_value(expected["run_id"].as_str().unwrap(), snapshot),
        expected
    );
}

#[test]
fn rust_run_status_terminal_flag_matches_shared_contract() {
    let contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/run-status-v1.json"
    ))
    .unwrap();
    let terminal_statuses = contract["terminal_statuses"].as_array().unwrap();

    for status in ["queued", "running", "succeeded", "failed", "cancelled"] {
        let run = ServerRun {
            run_id: "run-status-contract".to_owned(),
            conversation_id: "conversation-status-contract".to_owned(),
            workflow_id: "workflow-status-contract".to_owned(),
            user_id: Some("user-status-contract".to_owned()),
            user_turn_node_id: Some("turn-status-contract".to_owned()),
            assistant_turn_node_id: (status == "succeeded")
                .then(|| "assistant-turn-status-contract".to_owned()),
            status: status.to_owned(),
            cancel_requested: false,
            result_json: (status == "succeeded").then(|| r#"{"answer":"done"}"#.to_owned()),
            error_json: (status == "failed")
                .then(|| r#"{"code":"E_TEST","message":"failed"}"#.to_owned()),
            created_at_ms: 1,
            updated_at_ms: 2,
            started_at_ms: (status != "queued").then_some(3),
            finished_at_ms: terminal_statuses
                .iter()
                .any(|terminal| terminal == status)
                .then_some(4),
        };
        let value = server_run_value(run);

        assert!(
            contract["required_fields"]
                .as_array()
                .unwrap()
                .iter()
                .all(|field| value.get(field.as_str().unwrap()).is_some())
        );
        assert_eq!(value["status"], status);
        assert_eq!(value["run_id"], "run-status-contract");
        assert_eq!(value["conversation_id"], "conversation-status-contract");
        assert_eq!(value["workflow_id"], "workflow-status-contract");
        assert_eq!(value["user_id"], "user-status-contract");
        assert_eq!(value["user_turn_node_id"], "turn-status-contract");
        assert_eq!(
            value["assistant_turn_node_id"],
            if status == "succeeded" {
                json!("assistant-turn-status-contract")
            } else {
                Value::Null
            }
        );
        assert_eq!(value["cancel_requested"], false);
        assert_eq!(
            value["result"],
            if status == "succeeded" {
                json!({"answer": "done"})
            } else {
                Value::Null
            }
        );
        assert_eq!(
            value["error"],
            if status == "failed" {
                json!({"code": "E_TEST", "message": "failed"})
            } else {
                Value::Null
            }
        );
        assert!(value["created_at_ms"].is_i64());
        assert!(value["updated_at_ms"].is_i64());
        assert_eq!(
            value["started_at_ms"],
            if status == "queued" {
                Value::Null
            } else {
                json!(3)
            }
        );
        assert_eq!(
            value["finished_at_ms"],
            if terminal_statuses.iter().any(|terminal| terminal == status) {
                json!(4)
            } else {
                Value::Null
            }
        );
        assert_eq!(
            value["terminal"],
            terminal_statuses.iter().any(|terminal| terminal == status)
        );
    }
}

#[tokio::test]
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/contracts_and_runtime.rs#server_run_value; python=kogwistar/server/chat_api.py#create_chat_router.get_run; fixture=contracts/golden/run-status-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/workflow_run_routes.rs#sqlite_run_status_http_route_matches_shared_contract_for_all_states; python_test=tests/server/test_chat_server_api_runtime_workflow.py#test_run_status_route_matches_shared_v1_contract
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/contracts_and_runtime.rs#server_run_value; python=kogwistar/server/chat_api.py#create_chat_router.get_run; fixture=contracts/golden/run-status-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/workflow_run_routes.rs#sqlite_run_status_http_route_matches_shared_contract_for_all_states; python_test=tests/server/test_chat_server_api_run_inspection.py#test_run_detail_uses_python_defaults_and_checks_namespace
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/sqlite_automation_services.rs#execute_sync; python=kogwistar/server/runtime_api.py#create_runtime_router.get_workflow_run; fixture=contracts/golden/workflow-run-status-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/workflow_run_routes.rs#sqlite_run_status_http_route_matches_shared_contract_for_all_states; python_test=tests/server/test_chat_server_api_runtime_workflow.py#test_run_status_route_matches_shared_v1_contract
async fn sqlite_run_status_http_route_matches_shared_contract_for_all_states() {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
    use std::sync::Arc;
    use tower::ServiceExt;

    let contract: Value = serde_json::from_str(include_str!(
        "../../../../../../contracts/golden/run-status-v1.json"
    ))
    .unwrap();
    let sqlite_path = std::env::temp_dir().join(format!(
        "kogwistar-run-status-http-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let service = Arc::new(SqliteRunApplicationService::open(&sqlite_path).unwrap());
    let terminal_statuses = contract["terminal_statuses"].as_array().unwrap();
    let statuses = ["queued", "running", "succeeded", "failed", "cancelled"];

    for status in statuses {
        let run_id = format!("run-status-{status}");
        service
            .store
            .create_server_run(kogwistar_store::ServerRunCreate {
                run_id: run_id.clone(),
                conversation_id: "conversation-status-contract".to_owned(),
                workflow_id: "workflow-status-contract".to_owned(),
                user_id: Some("user-status-contract".to_owned()),
                user_turn_node_id: "turn-status-contract".to_owned(),
                status: "queued".to_owned(),
            })
            .unwrap();

        if status != "queued" {
            service
                .store
                .update_server_run(
                    &run_id,
                    kogwistar_store::ServerRunUpdate {
                        status: status.to_owned(),
                        assistant_turn_node_id: (status == "succeeded")
                            .then(|| "assistant-turn-status-contract".to_owned()),
                        result_json: (status == "succeeded")
                            .then(|| r#"{"answer":"done"}"#.to_owned()),
                        error_json: (status == "failed")
                            .then(|| r#"{"code":"E_TEST","message":"failed"}"#.to_owned()),
                        started_at_ms: Some(3),
                        finished_at_ms: terminal_statuses
                            .iter()
                            .any(|terminal| terminal == status)
                            .then_some(4),
                        cancel_requested: Some(false),
                    },
                )
                .unwrap();
        }
    }

    let secret = b"run-status-contract-secret";
    let token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub": "user-status-contract",
            "user_id": "user-status-contract",
            "role": "ro",
            "ns": ["conversation", "workflow"],
            "capabilities": ["workflow.run.read"],
            "iss": "local",
            "exp": 4102444800_u64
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
        service.clone(),
    );
    for status in statuses {
        let run_id = format!("run-status-{status}");
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/api/runs/{run_id}"))
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            response.status().as_u16(),
            contract["success_status"].as_u64().unwrap() as u16,
            "run state {status}"
        );
        let body = to_bytes(response.into_body(), 65_536).await.unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        for field in contract["required_fields"].as_array().unwrap() {
            let field = field.as_str().unwrap();
            assert!(body.get(field).is_some(), "{status} missing {field}");
        }
        assert_eq!(body["run_id"], run_id);
        assert_eq!(body["status"], status);
        assert_eq!(body["conversation_id"], "conversation-status-contract");
        assert_eq!(body["workflow_id"], "workflow-status-contract");
        assert_eq!(body["user_id"], "user-status-contract");
        assert_eq!(body["user_turn_node_id"], "turn-status-contract");
        assert_eq!(body["cancel_requested"], false);
        assert_eq!(body["terminal"], terminal_statuses.contains(&json!(status)));
        assert_eq!(
            body["assistant_turn_node_id"],
            if status == "succeeded" {
                json!("assistant-turn-status-contract")
            } else {
                Value::Null
            }
        );
        assert_eq!(
            body["result"],
            if status == "succeeded" {
                json!({"answer":"done"})
            } else {
                Value::Null
            }
        );
        assert_eq!(
            body["error"],
            if status == "failed" {
                json!({"code":"E_TEST","message":"failed"})
            } else {
                Value::Null
            }
        );
        let stored = service.store.get_server_run(&run_id).unwrap().unwrap();
        assert_eq!(body["started_at_ms"], json!(stored.started_at_ms));
        assert_eq!(body["finished_at_ms"], json!(stored.finished_at_ms));
        assert!(body["created_at_ms"].is_i64());
        assert!(body["updated_at_ms"].is_i64());

        let workflow_contract: Value = serde_json::from_str(include_str!(
            "../../../../../../contracts/golden/workflow-run-status-http-v1.json"
        ))
        .unwrap();
        let workflow_response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/api/workflow/runs/{run_id}"))
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            workflow_response.status().as_u16(),
            workflow_contract["success_status"].as_u64().unwrap() as u16,
            "workflow run state {status}"
        );
        let workflow_body = to_bytes(workflow_response.into_body(), 65_536)
            .await
            .unwrap();
        let workflow_body: Value = serde_json::from_slice(&workflow_body).unwrap();
        for field in workflow_contract["required_fields"].as_array().unwrap() {
            let field = field.as_str().unwrap();
            assert!(
                workflow_body.get(field).is_some(),
                "{status} missing {field}"
            );
        }
        assert_eq!(workflow_body["run_id"], run_id);
        assert_eq!(workflow_body["status"], status);
        assert_eq!(
            workflow_body["conversation_id"],
            "conversation-status-contract"
        );
        assert_eq!(workflow_body["workflow_id"], "workflow-status-contract");
        assert_eq!(workflow_body["user_id"], "user-status-contract");
        assert_eq!(workflow_body["user_turn_node_id"], "turn-status-contract");
        assert_eq!(workflow_body["cancel_requested"], false);
        assert_eq!(
            workflow_body["terminal"],
            terminal_statuses.contains(&json!(status))
        );
        assert_eq!(
            workflow_body["assistant_turn_node_id"],
            body["assistant_turn_node_id"]
        );
        assert_eq!(workflow_body["result"], body["result"]);
        assert_eq!(workflow_body["error"], body["error"]);
        assert_eq!(workflow_body["created_at_ms"], body["created_at_ms"]);
        assert_eq!(workflow_body["updated_at_ms"], body["updated_at_ms"]);
        assert_eq!(workflow_body["started_at_ms"], body["started_at_ms"]);
        assert_eq!(workflow_body["finished_at_ms"], body["finished_at_ms"]);
    }

    let missing_workflow_read_token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub": "user-status-contract",
            "user_id": "user-status-contract",
            "role": "ro",
            "ns": ["workflow"],
            "capabilities": ["project_view"],
            "iss": "local",
            "exp": 4102444800_u64
        }),
        &EncodingKey::from_secret(secret),
    )
    .unwrap();
    let missing_capability = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/api/workflow/runs/run-status-succeeded")
                .header(
                    "authorization",
                    format!("Bearer {missing_workflow_read_token}"),
                )
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing_capability.status(), StatusCode::FORBIDDEN);
    let missing_capability_body = to_bytes(missing_capability.into_body(), 65_536)
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&missing_capability_body).unwrap()["code"],
        "KOGWISTAR_CAPABILITY_FORBIDDEN"
    );

    let wrong_scope_token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub": "user-status-contract",
            "user_id": "user-status-contract",
            "role": "ro",
            "ns": ["wisdom"],
            "capabilities": [],
            "iss": "local",
            "exp": 4102444800_u64
        }),
        &EncodingKey::from_secret(secret),
    )
    .unwrap();
    let denied = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/api/runs/run-status-succeeded")
                .header("authorization", format!("Bearer {wrong_scope_token}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(denied.status().as_u16(), 403);
    let denied_body = to_bytes(denied.into_body(), 65_536).await.unwrap();
    assert!(!String::from_utf8_lossy(&denied_body).contains("run-status-succeeded"));

    drop(app);
    drop(service);
    remove_test_sqlite(&sqlite_path);
}

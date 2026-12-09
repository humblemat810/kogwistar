#[tokio::test]
async fn workflow_run_submit_checks_both_capabilities_before_admission() {
    let sqlite_path = std::env::temp_dir().join(format!(
        "kogwistar-run-submit-auth-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let service = SqliteRunApplicationService::open(&sqlite_path).unwrap();
    for (run_id, capabilities) in [
        ("missing-spawn", json!(["workflow.run.write"])),
        ("missing-write", json!(["spawn_process"])),
    ] {
        let response = service
            .execute(ApiEffectRequest {
                contract_version: 1,
                method: "POST".to_owned(),
                path_and_query: "/api/workflow/runs".to_owned(),
                body: serde_json::to_vec(&json!({
                    "run_id": run_id,
                    "workflow_id": "submit-auth-workflow",
                    "conversation_id": "submit-auth-conversation"
                }))
                .unwrap(),
                principal: json!({
                    "sub": "alice",
                    "ns": ["workflow"],
                    "capabilities": capabilities
                }),
            })
            .await;
        assert_eq!(response.status, StatusCode::FORBIDDEN.as_u16());
        assert_eq!(
            serde_json::from_slice::<Value>(&response.body).unwrap()["code"],
            "KOGWISTAR_CAPABILITY_FORBIDDEN"
        );
        assert!(service.store.get_server_run(run_id).unwrap().is_none());
    }

    drop(service);
    remove_test_sqlite(&sqlite_path);
}

#[tokio::test]
async fn workflow_run_submit_enforces_configured_workflow_acl() {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
    use std::sync::Arc;
    use tower::ServiceExt;

    let sqlite_path = std::env::temp_dir().join(format!(
        "kogwistar-run-submit-workflow-acl-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let auth_path = std::env::temp_dir().join(format!(
        "kogwistar-run-submit-workflow-acl-auth-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let auth_config = AuthConfig {
        auth_db_url: Some(format!("sqlite:///{}", auth_path.display())),
        ..AuthConfig::default()
    };
    let service = SqliteRunApplicationService::open(&sqlite_path)
        .unwrap()
        .with_owner_auth_config(&auth_config)
        .await
        .unwrap();
    let auth = rusqlite::Connection::open(&auth_path).unwrap();
    auth.execute(
        "INSERT INTO users (user_id, email, is_active, created_at) VALUES ('alice', 'alice@example.test', 1, CURRENT_TIMESTAMP)",
        [],
    )
    .unwrap();
    auth.execute(
        "INSERT INTO workflow_acl (workflow_id, user_id, role) VALUES ('read-only', 'alice', 'ro')",
        [],
    )
    .unwrap();
    auth.execute(
        "INSERT INTO workflow_acl (workflow_id, user_id, role) VALUES ('writable', 'alice', 'rw')",
        [],
    )
    .unwrap();
    drop(auth);

    let memory_service = InMemoryGraphApplicationService::default()
        .with_owner_auth_config(&auth_config)
        .await
        .unwrap();
    let postgres_service = PostgresRunApplicationService::from_dsn(
        "postgres://unused:unused@127.0.0.1:1/unused",
        "workflow_run_submit_acl_policy",
    )
    .unwrap()
    .with_owner_auth_config(&auth_config)
    .await
    .unwrap();
    let policy_services: [&dyn ApplicationService; 3] =
        [&service, &memory_service, &postgres_service];
    for policy_service in policy_services {
        assert!(
            !policy_service
                .workflow_run_submit_allowed("no-acl".to_owned(), Some("alice".to_owned()))
                .await
                .unwrap()
        );
        assert!(
            !policy_service
                .workflow_run_submit_allowed("read-only".to_owned(), Some("alice".to_owned()))
                .await
                .unwrap()
        );
        assert!(
            policy_service
                .workflow_run_submit_allowed("writable".to_owned(), Some("alice".to_owned()))
                .await
                .unwrap()
        );
        assert!(
            !policy_service
                .workflow_run_submit_allowed("writable".to_owned(), None)
                .await
                .unwrap()
        );
    }

    let secret = b"workflow-acl-ingress-secret";
    let token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub": "alice",
            "user_id": "alice",
            "role": "rw",
            "ns": ["workflow"],
            "capabilities": ["spawn_process", "workflow.run.write"],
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
        Arc::new(service.clone()),
    );

    for (run_id, workflow_id, expected_status) in [
        ("no-acl", "no-acl", StatusCode::FORBIDDEN),
        ("read-only", "read-only", StatusCode::FORBIDDEN),
        ("writable", "writable", StatusCode::ACCEPTED),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/workflow/runs")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::from(
                        json!({
                        "run_id": run_id,
                        "workflow_id": workflow_id,
                        "conversation_id": "workflow-acl-conversation"
                            })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected_status, "{workflow_id}");
        assert_eq!(
            service.store.get_server_run(run_id).unwrap().is_some(),
            expected_status == StatusCode::ACCEPTED,
            "{workflow_id}"
        );
    }

    let route_services: [(&str, Arc<dyn ApplicationService>); 3] = [
        ("sqlite_metadata", Arc::new(service.clone())),
        ("in_memory", Arc::new(memory_service.clone())),
        ("postgres", Arc::new(postgres_service.clone())),
    ];
    for (backend, route_service) in route_services {
        let route_app = router_with_application(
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
            route_service,
        );
        for workflow_id in ["no-acl", "read-only"] {
            let requests = [
                (
                    "submit",
                    "/api/workflow/runs",
                    json!({
                        "run_id": format!("{backend}-{workflow_id}-submit"),
                        "workflow_id": workflow_id,
                        "conversation_id": "workflow-acl-conversation"
                    }),
                ),
                (
                    "resume",
                    "/api/workflow/runs/missing-resume-run/resume",
                    json!({
                        "suspended_node_id": "node",
                        "suspended_token_id": "token",
                        "workflow_id": workflow_id,
                        "conversation_id": "workflow-acl-conversation",
                        "turn_node_id": "turn"
                    }),
                ),
            ];
            for (operation, path, body) in requests {
                let response = route_app
                    .clone()
                    .oneshot(
                        Request::builder()
                            .method("POST")
                            .uri(path)
                            .header("content-type", "application/json")
                            .header("authorization", format!("Bearer {token}"))
                            .body(Body::from(body.to_string()))
                            .unwrap(),
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    response.status(),
                    StatusCode::FORBIDDEN,
                    "{backend}/{operation}/{workflow_id}"
                );
                let body: Value =
                    serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap())
                        .unwrap();
                assert_eq!(
                    body["code"], "KOGWISTAR_WORKFLOW_FORBIDDEN",
                    "{backend}/{operation}/{workflow_id}"
                );
                assert!(
                    !body.to_string().contains("missing-resume-run"),
                    "{backend}/{operation}/{workflow_id}"
                );
            }
        }
    }

    for workflow_id in ["no-acl", "read-only"] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/workflow/runs/missing-resume-run/resume")
                    .header("content-type", "application/json")
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::from(
                        json!({
                            "suspended_node_id": "node",
                            "suspended_token_id": "token",
                            "workflow_id": workflow_id,
                            "conversation_id": "workflow-acl-conversation",
                            "turn_node_id": "turn"
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN, "{workflow_id}");
        let body: Value =
            serde_json::from_slice(&to_bytes(response.into_body(), 8192).await.unwrap()).unwrap();
        assert_eq!(
            body["code"], "KOGWISTAR_WORKFLOW_FORBIDDEN",
            "{workflow_id}"
        );
        assert!(!body.to_string().contains("missing-resume-run"));
    }

    for (request_id, workflow_id, expected_error) in [
        ("mcp-no-acl", "no-acl", true),
        ("mcp-read-only", "read-only", true),
        ("mcp-writable", "writable", false),
    ] {
        let conversation_id = format!("{request_id}-conversation");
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
                            "jsonrpc":"2.0", "id":request_id, "method":"tools/call",
                            "params":{"name":"workflow.run_submit", "arguments":{
                                "workflow_id":workflow_id,
                                "conversation_id":conversation_id
                            }}
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let mcp_body = to_bytes(response.into_body(), 8192).await.unwrap();
        let mcp_text = String::from_utf8(mcp_body.to_vec()).unwrap();
        let mcp_message = mcp_text
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap();
        let mcp_payload: Value = serde_json::from_str(mcp_message).unwrap();
        if expected_error {
            assert_eq!(
                mcp_payload["result"]["isError"], true,
                "{request_id}: {mcp_payload}"
            );
        } else {
            assert_eq!(
                mcp_payload["result"]["structuredContent"]["admission"], "accepted",
                "{request_id}: {mcp_payload}"
            );
        }
        assert_eq!(
            service
                .store
                .list_server_runs(None, Some(workflow_id), Some(&conversation_id), 20)
                .unwrap()
                .len(),
            usize::from(!expected_error),
            "{request_id}"
        );
    }

    drop(app);
    drop(memory_service);
    drop(postgres_service);
    drop(service);
    remove_test_sqlite(&sqlite_path);
    remove_test_sqlite(&auth_path);
}

#[tokio::test]
async fn workflow_design_history_enforces_configured_workflow_acl() {
    use axum::body::Body;
    use axum::http::Request;
    use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
    use std::sync::Arc;
    use tower::ServiceExt;

    let sqlite_path = std::env::temp_dir().join(format!(
        "kogwistar-design-history-workflow-acl-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let auth_path = std::env::temp_dir().join(format!(
        "kogwistar-design-history-workflow-acl-auth-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let auth_config = AuthConfig {
        auth_db_url: Some(format!("sqlite:///{}", auth_path.display())),
        mode: "jwt".to_owned(),
        algorithm: Some("HS256".to_owned()),
        key: Some("design-history-acl-secret".to_owned()),
        ..AuthConfig::default()
    };
    let service = SqliteRunApplicationService::open(&sqlite_path)
        .unwrap()
        .with_owner_auth_config(&auth_config)
        .await
        .unwrap();
    let auth_db = rusqlite::Connection::open(&auth_path).unwrap();
    auth_db
        .execute(
            "INSERT INTO users (user_id, email, is_active, created_at) VALUES ('alice', 'alice@example.test', 1, CURRENT_TIMESTAMP)",
            [],
        )
        .unwrap();
    auth_db
        .execute(
            "INSERT INTO workflow_acl (workflow_id, user_id, role) VALUES ('visible-wf', 'alice', 'ro')",
            [],
        )
        .unwrap();
    auth_db
        .execute(
            "INSERT INTO workflow_acl (workflow_id, user_id, role) VALUES ('read-only-wf', 'alice', 'ro')",
            [],
        )
        .unwrap();
    auth_db
        .execute(
            "INSERT INTO workflow_acl (workflow_id, user_id, role) VALUES ('writable-wf', 'alice', 'rw')",
            [],
        )
        .unwrap();
    drop(auth_db);

    let token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub": "alice",
            "user_id": "alice",
            "role": "ro",
            "ns": ["workflow"],
            "capabilities": ["workflow.design.inspect"],
            "exp": 4102444800_u64
        }),
        &EncodingKey::from_secret(b"design-history-acl-secret"),
    )
    .unwrap();
    let write_token = encode(
        &Header::new(Algorithm::HS256),
        &json!({
            "sub": "alice",
            "user_id": "alice",
            "role": "rw",
            "ns": ["workflow"],
            "capabilities": ["workflow.design.write", "write_graph"],
            "exp": 4102444800_u64
        }),
        &EncodingKey::from_secret(b"design-history-acl-secret"),
    )
    .unwrap();
    let app = router_with_application(
        ApiState {
            health: snapshot(),
            required_roles: Vec::new(),
            implementation: ImplementationSnapshot::default(),
            auth: auth_config,
        },
        Arc::new(service.clone()),
    );

    for (workflow_id, expected) in [
        ("missing-acl-wf", StatusCode::FORBIDDEN),
        ("visible-wf", StatusCode::OK),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/api/workflow/design/{workflow_id}/history"))
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected, "workflow {workflow_id}");
    }
    for (workflow_id, expected) in [
        ("missing-acl-wf", StatusCode::FORBIDDEN),
        ("visible-wf", StatusCode::OK),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("GET")
                    .uri(format!("/api/workflow/design/{workflow_id}/graph"))
                    .header("authorization", format!("Bearer {token}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected, "graph workflow {workflow_id}");
    }
    assert!(
        service
            .store
            .get_named_projection("workflow_design", "missing-acl-wf")
            .unwrap()
            .is_none()
    );
    for (workflow_id, expected) in [
        ("missing-acl-wf", StatusCode::FORBIDDEN),
        ("read-only-wf", StatusCode::FORBIDDEN),
        ("writable-wf", StatusCode::OK),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(format!("/api/workflow/design/{workflow_id}/nodes"))
                    .header("authorization", format!("Bearer {write_token}"))
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "designer_id": "alice",
                            "node_id": "start",
                            "label": "Start",
                            "op": "start",
                            "start": true
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), expected, "workflow {workflow_id}");
    }
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/workflow/design/writable-wf/nodes")
                .header("authorization", format!("Bearer {write_token}"))
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "designer_id": "alice",
                        "node_id": "finish",
                        "label": "Finish",
                        "op": "finish"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/workflow/design/writable-wf/edges")
                .header("authorization", format!("Bearer {write_token}"))
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "designer_id": "alice",
                        "edge_id": "start-to-finish",
                        "src": "start",
                        "dst": "finish",
                        "relation": "next"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    for (method, suffix, body) in [
        (
            "DELETE",
            "edges/start-to-finish",
            json!({"designer_id":"alice"}),
        ),
        ("POST", "undo", json!({"designer_id":"alice"})),
        ("POST", "redo", json!({"designer_id":"alice"})),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(format!("/api/workflow/design/writable-wf/{suffix}"))
                    .header("authorization", format!("Bearer {write_token}"))
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{method} {suffix}");
    }
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/api/workflow/design/writable-wf/nodes/finish")
                .header("authorization", format!("Bearer {write_token}"))
                .header("content-type", "application/json")
                .body(Body::from(json!({"designer_id":"alice"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "DELETE nodes/finish");
    assert!(
        !service
            .store
            .replay_raw_events("wf_design:writable-wf", 0, 100)
            .unwrap()
            .is_empty()
    );
    assert!(
        service
            .store
            .replay_raw_events("wf_design:missing-acl-wf", 0, 10)
            .unwrap()
            .is_empty()
    );
    assert!(
        service
            .store
            .replay_raw_events("wf_design:read-only-wf", 0, 10)
            .unwrap()
            .is_empty()
    );
    for workflow_id in ["missing-acl-wf", "read-only-wf"] {
        let denied_operations = [
            (
                "POST",
                "edges",
                json!({
                    "designer_id": "alice",
                    "edge_id": "e1",
                    "src": "n1",
                    "dst": "n2",
                    "relation": "next"
                }),
            ),
            ("DELETE", "nodes/n1", json!({"designer_id": "alice"})),
            ("DELETE", "edges/e1", json!({"designer_id": "alice"})),
            ("POST", "undo", json!({"designer_id": "alice"})),
            ("POST", "redo", json!({"designer_id": "alice"})),
        ];
        for (method, suffix, body) in denied_operations {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(method)
                        .uri(format!("/api/workflow/design/{workflow_id}/{suffix}"))
                        .header("authorization", format!("Bearer {write_token}"))
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::FORBIDDEN,
                "{method} workflow {workflow_id} route {suffix}"
            );
        }
        assert!(
            service
                .store
                .replay_raw_events(&format!("wf_design:{workflow_id}"), 0, 10)
                .unwrap()
                .is_empty()
        );
        assert!(
            service
                .store
                .get_named_projection("workflow_design", workflow_id)
                .unwrap()
                .is_none()
        );
    }

    drop(app);
    drop(service);
    remove_test_sqlite(&sqlite_path);
    let _ = std::fs::remove_file(auth_path);
}

#[tokio::test]
#[ignore = "requires KOGWISTAR_TEST_PG_DSN; uses a disposable PostgreSQL schema"]
async fn postgres_workflow_design_acl_matrix_matches_python() {
    use axum::body::Body;
    use axum::http::Request;
    use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
    use std::sync::Arc;
    use tower::ServiceExt;

    let dsn = std::env::var("KOGWISTAR_TEST_PG_DSN")
        .expect("ignored PostgreSQL test requires KOGWISTAR_TEST_PG_DSN");
    let schema = format!("rust_workflow_design_acl_{}", uuid::Uuid::new_v4().simple());
    let auth_path = std::env::temp_dir().join(format!(
        "kogwistar-pg-design-acl-auth-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let auth_config = AuthConfig {
        auth_db_url: Some(format!("sqlite:///{}", auth_path.display())),
        mode: "jwt".to_owned(),
        algorithm: Some("HS256".to_owned()),
        key: Some("pg-design-acl-secret".to_owned()),
        ..AuthConfig::default()
    };
    let service = PostgresRunApplicationService::from_dsn(&dsn, &schema)
        .unwrap()
        .with_owner_auth_config(&auth_config)
        .await
        .unwrap();
    service.ensure_schema().await.unwrap();

    let auth = rusqlite::Connection::open(&auth_path).unwrap();
    auth.execute(
        "INSERT INTO users (user_id, email, is_active, created_at) VALUES ('alice', 'alice@example.test', 1, CURRENT_TIMESTAMP)",
        [],
    )
    .unwrap();
    for (workflow_id, role) in [("read-only-wf", "ro"), ("writable-wf", "rw")] {
        auth.execute(
            "INSERT INTO workflow_acl (workflow_id, user_id, role) VALUES (?1, 'alice', ?2)",
            rusqlite::params![workflow_id, role],
        )
        .unwrap();
    }
    drop(auth);

    let token = |role: &str, capabilities: &[&str]| {
        encode(
            &Header::new(Algorithm::HS256),
            &json!({
                "sub": "alice",
                "user_id": "alice",
                "role": role,
                "ns": ["workflow"],
                "capabilities": capabilities,
                "exp": 4102444800_u64
            }),
            &EncodingKey::from_secret(b"pg-design-acl-secret"),
        )
        .unwrap()
    };
    let read_token = token("ro", &["workflow.design.inspect"]);
    let write_token = token(
        "rw",
        &[
            "workflow.design.inspect",
            "workflow.design.write",
            "write_graph",
            "approve_action",
        ],
    );
    let app = router_with_application(
        ApiState {
            health: snapshot(),
            required_roles: Vec::new(),
            implementation: ImplementationSnapshot::default(),
            auth: auth_config,
        },
        Arc::new(service.clone()),
    );

    let read = |workflow_id: &str, suffix: &str| {
        app.clone().oneshot(
            Request::builder()
                .method("GET")
                .uri(format!("/api/workflow/design/{workflow_id}/{suffix}"))
                .header("authorization", format!("Bearer {read_token}"))
                .body(Body::empty())
                .unwrap(),
        )
    };
    for suffix in ["history", "graph"] {
        for (workflow_id, expected) in [
            ("missing-acl-wf", StatusCode::FORBIDDEN),
            ("read-only-wf", StatusCode::OK),
        ] {
            assert_eq!(
                read(workflow_id, suffix).await.unwrap().status(),
                expected,
                "GET {suffix} for {workflow_id}"
            );
        }
    }

    let mutations = [
        (
            "POST",
            "nodes",
            json!({"designer_id":"alice","node_id":"start","label":"Start","op":"start","start":true}),
        ),
        (
            "POST",
            "edges",
            json!({"designer_id":"alice","edge_id":"edge","src":"start","dst":"finish","relation":"next"}),
        ),
        ("DELETE", "nodes/start", json!({"designer_id":"alice"})),
        ("DELETE", "edges/edge", json!({"designer_id":"alice"})),
        ("POST", "undo", json!({"designer_id":"alice"})),
        ("POST", "redo", json!({"designer_id":"alice"})),
    ];
    for workflow_id in ["missing-acl-wf", "read-only-wf"] {
        for (method, suffix, body) in &mutations {
            let response = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method(*method)
                        .uri(format!("/api/workflow/design/{workflow_id}/{suffix}"))
                        .header("authorization", format!("Bearer {write_token}"))
                        .header("content-type", "application/json")
                        .body(Body::from(body.to_string()))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::FORBIDDEN,
                "{method} {suffix} for {workflow_id}"
            );
        }
    }

    for (method, suffix, body) in [
        (
            "POST",
            "nodes",
            json!({"designer_id":"alice","node_id":"start","label":"Start","op":"start","start":true}),
        ),
        (
            "POST",
            "nodes",
            json!({"designer_id":"alice","node_id":"finish","label":"Finish","op":"finish"}),
        ),
        (
            "POST",
            "edges",
            json!({"designer_id":"alice","edge_id":"edge","src":"start","dst":"finish","relation":"next"}),
        ),
        ("DELETE", "edges/edge", json!({"designer_id":"alice"})),
        ("POST", "undo", json!({"designer_id":"alice"})),
        ("POST", "redo", json!({"designer_id":"alice"})),
        ("DELETE", "nodes/finish", json!({"designer_id":"alice"})),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(format!("/api/workflow/design/writable-wf/{suffix}"))
                    .header("authorization", format!("Bearer {write_token}"))
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK, "{method} {suffix}");
    }

    for workflow_id in ["missing-acl-wf", "read-only-wf"] {
        assert!(
            service
                .store
                .replay_raw_events(&format!("wf_design:{workflow_id}"), 0, 10)
                .await
                .unwrap()
                .is_empty()
        );
    }
    assert!(
        !service
            .store
            .replay_raw_events("wf_design:writable-wf", 0, 100)
            .await
            .unwrap()
            .is_empty()
    );

    drop(app);
    drop(service);
    let cleanup_dsn = dsn
        .strip_prefix("postgresql+psycopg://")
        .map(|rest| format!("postgresql://{rest}"))
        .or_else(|| {
            dsn.strip_prefix("postgresql+psycopg2://")
                .map(|rest| format!("postgresql://{rest}"))
        })
        .unwrap_or(dsn);
    let (client, connection) = tokio_postgres::connect(&cleanup_dsn, tokio_postgres::NoTls)
        .await
        .unwrap();
    let connection_task = tokio::spawn(connection);
    client
        .batch_execute(&format!(
            "DROP SCHEMA IF EXISTS \"{schema}_conversation\" CASCADE; \
             DROP SCHEMA IF EXISTS \"{schema}_workflow\" CASCADE; \
             DROP SCHEMA IF EXISTS \"{schema}_wisdom\" CASCADE; \
             DROP SCHEMA IF EXISTS \"{schema}\" CASCADE"
        ))
        .await
        .unwrap();
    drop(client);
    connection_task.await.unwrap().unwrap();
    let _ = std::fs::remove_file(auth_path);
}

#[tokio::test]
async fn sqlite_mcp_run_steps_enforces_workflow_acl_end_to_end() {
    use axum::body::{Body, to_bytes};
    use axum::http::Request;
    use jsonwebtoken::{Algorithm, EncodingKey, Header, encode};
    use std::sync::Arc;
    use tower::ServiceExt;

    let sqlite_path = std::env::temp_dir().join(format!(
        "kogwistar-mcp-run-steps-acl-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let auth_path = std::env::temp_dir().join(format!(
        "kogwistar-mcp-run-steps-acl-auth-{}.sqlite",
        uuid::Uuid::new_v4()
    ));
    let auth_config = AuthConfig {
        auth_db_url: Some(format!("sqlite:///{}", auth_path.display())),
        ..AuthConfig::default()
    };
    let service = SqliteRunApplicationService::open(&sqlite_path)
        .unwrap()
        .with_owner_auth_config(&auth_config)
        .await
        .unwrap();
    let auth = rusqlite::Connection::open(&auth_path).unwrap();
    auth.execute(
        "INSERT INTO users (user_id, email, is_active, created_at) VALUES ('alice', 'alice@example.test', 1, CURRENT_TIMESTAMP)",
        [],
    )
    .unwrap();
    auth.execute(
        "INSERT INTO workflow_acl (workflow_id, user_id, role) VALUES ('visible-workflow', 'alice', 'ro')",
        [],
    )
    .unwrap();
    drop(auth);

    for (run_id, workflow_id) in [
        ("private-run", "private-workflow"),
        ("visible-run", "visible-workflow"),
    ] {
        service
            .store
            .create_server_run(ServerRunCreate {
                run_id: run_id.to_owned(),
                conversation_id: "steps-acl-conversation".to_owned(),
                workflow_id: workflow_id.to_owned(),
                user_id: Some("alice".to_owned()),
                user_turn_node_id: format!("turn-{run_id}"),
                status: "completed".to_owned(),
            })
            .unwrap();
    }

    let secret = b"workflow-run-steps-acl-secret";
    let token_for_capabilities = |capabilities: Value| {
        encode(
            &Header::new(Algorithm::HS256),
            &json!({
                "sub": "alice",
                "user_id": "alice",
                "role": "ro",
                "ns": ["workflow"],
                "capabilities": capabilities,
                "iss": "local",
                "exp": 4102444800_u64
            }),
            &EncodingKey::from_secret(secret),
        )
        .unwrap()
    };
    let no_read_token = token_for_capabilities(json!([]));
    let read_token = token_for_capabilities(json!(["workflow.run.read"]));
    let app = router_with_application(
        ApiState {
            health: snapshot(),
            required_roles: vec!["ro".to_owned()],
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

    let direct_rest = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/api/workflow/runs/visible-run/steps?limit=200")
                .header("authorization", format!("Bearer {no_read_token}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(direct_rest.status(), StatusCode::FORBIDDEN);
    let direct_body = to_bytes(direct_rest.into_body(), 4096).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&direct_body).unwrap()["code"],
        "KOGWISTAR_CAPABILITY_FORBIDDEN"
    );

    for (request_id, run_id, expected_error) in [
        ("private", "private-run", true),
        ("visible", "visible-run", false),
    ] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/mcp/workflow")
                    .header("content-type", "application/json")
                    .header("accept", "application/json, text/event-stream")
                    .header("authorization", format!("Bearer {read_token}"))
                    .body(Body::from(
                        json!({
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "method": "tools/call",
                            "params": {
                                "name": "workflow.run_steps",
                                "arguments": {"run_id": run_id}
                            }
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 8192).await.unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();
        let message = text
            .lines()
            .find_map(|line| line.strip_prefix("data: "))
            .unwrap_or(&text);
        let payload: Value = serde_json::from_str(message).unwrap();
        if expected_error {
            assert_eq!(payload["result"]["isError"], true, "{payload}");
            assert!(!payload.to_string().contains(run_id));
        } else {
            assert_eq!(payload["result"]["structuredContent"]["run_id"], run_id);
            assert_eq!(payload["result"]["structuredContent"]["steps"], json!([]));
        }
    }

    let no_capability_mcp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/mcp/workflow")
                .header("content-type", "application/json")
                .header("accept", "application/json, text/event-stream")
                .header("authorization", format!("Bearer {no_read_token}"))
                .body(Body::from(
                    json!({
                        "jsonrpc": "2.0",
                        "id": "missing-capability",
                        "method": "tools/call",
                        "params": {
                            "name": "workflow.run_steps",
                            "arguments": {"run_id": "visible-run"}
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let body = to_bytes(no_capability_mcp.into_body(), 8192).await.unwrap();
    let text = String::from_utf8(body.to_vec()).unwrap();
    let message = text
        .lines()
        .find_map(|line| line.strip_prefix("data: "))
        .unwrap_or(&text);
    let payload: Value = serde_json::from_str(message).unwrap();
    assert_eq!(payload["result"]["isError"], true, "{payload}");

    drop(app);
    drop(service);
    remove_test_sqlite(&sqlite_path);
    remove_test_sqlite(&auth_path);
}

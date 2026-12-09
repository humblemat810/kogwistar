#[cfg(test)]
mod graph_upsert_tests {
    use super::*;
    use std::collections::BTreeMap;

    fn extraction_fixture() -> GraphExtractionRequestV1 {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../contracts/golden/graph-extraction-v1.json"
        )))
        .expect("shared graph extraction fixture")
    }

    fn principal_scope() -> Value {
        json!({
            "storage_namespace": "tenant-a",
            "workspace": "workspace-a",
            "graph_space": "facts",
        })
    }

    #[test]
    fn graph_upsert_storage_error_matches_shared_python_contract() {
        let fixture: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../contracts/golden/persistence-error-v1.json"
        )))
        .expect("shared persistence error fixture");
        let message = fixture["message"].as_str().expect("fixture message");
        let response = graph_upsert_commit_error(SqliteStoreError::Io(std::io::Error::other(
            message.to_owned(),
        )));
        assert_eq!(
            response.status,
            fixture["rust"]["status"].as_u64().unwrap() as u16
        );
        let body: Value = serde_json::from_slice(&response.body).expect("error response JSON");
        assert_eq!(body["code"], fixture["rust"]["code"]);
        assert_eq!(body["message"], fixture["rust"]["message"]);

        let generic = graph_upsert_commit_error(SqliteStoreError::UnsupportedSchemaVersion {
            found: 2,
            supported: 1,
        });
        let generic_contract = &fixture["generic_store_error"]["rust"];
        assert_eq!(
            generic.status,
            generic_contract["status"].as_u64().unwrap() as u16
        );
        let body: Value = serde_json::from_slice(&generic.body).expect("generic error JSON");
        assert_eq!(body["code"], generic_contract["code"]);
        assert_eq!(body["message"], generic_contract["message"]);

        let conflict = graph_upsert_commit_error(SqliteStoreError::TransactionAborted(
            "duplicate graph mutation".to_owned(),
        ));
        assert_eq!(
            conflict.status,
            fixture["transaction_conflict"]["status"].as_u64().unwrap() as u16
        );
        let body: Value = serde_json::from_slice(&conflict.body).expect("conflict response JSON");
        assert_eq!(body["code"], fixture["transaction_conflict"]["code"]);
    }

    #[test]
    fn graph_upsert_transaction_abort_matches_comparison_fixture() {
        let fixture: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../contracts/golden/transaction-abort-error-v1.json"
        )))
        .expect("shared transaction-abort comparison fixture");
        let message = fixture["message"].as_str().expect("fixture message");
        let response =
            graph_upsert_commit_error(SqliteStoreError::TransactionAborted(message.to_owned()));
        assert_eq!(
            response.status,
            fixture["rust"]["status"].as_u64().unwrap() as u16
        );
        let body: Value = serde_json::from_slice(&response.body).expect("error response JSON");
        assert_eq!(body["code"], fixture["rust"]["code"]);
        assert_eq!(body["message"], fixture["rust"]["message"]);
        assert_eq!(fixture["parity"], false);
    }

    #[test]
    fn graph_role_configuration_matches_python_aliases_and_fails_closed_when_blank() {
        for (input, expected) in [
            ("knowledge", "knowledge"),
            (" KG ", "knowledge"),
            ("chat", "conversation"),
            ("conv", "conversation"),
            ("dialog", "conversation"),
            ("wf", "workflow"),
            ("w", "wisdom"),
            ("custom-role", "custom-role"),
        ] {
            assert_eq!(normalize_graph_role(input).unwrap(), expected);
        }
        assert!(normalize_graph_role("  ").is_err());
    }

    #[test]
    fn legacy_document_tree_request_maps_to_native_graph_contract() {
        let request = ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/api/document.upsert_tree".to_owned(),
            body: serde_json::to_vec(&json!({
                "doc_id": "doc-tree",
                "nodes": [{"id": "node-1"}],
                "edges": [{"id": "edge-1"}],
                "legacy_extra": "ignored by the Python request model",
            }))
            .unwrap(),
            principal: json!({"sub": "alice"}),
        };
        let (native, node_count, edge_count) =
            document_tree_upsert_graph_request(&request).expect("legacy request maps");
        let body: Value = serde_json::from_slice(&native.body).unwrap();
        assert_eq!(native.path_and_query, PUBLIC_GRAPH_UPSERT_ROUTE);
        assert_eq!(body["doc_id"], "doc-tree");
        assert_eq!(body["doc_type"], "text");
        assert_eq!(body["insertion_method"], "document_parser_v1");
        assert_eq!(body["content"], Value::Null);
        assert_eq!((node_count, edge_count), (1, 1));
        assert_eq!(native.principal, request.principal);
    }

    #[test]
    fn legacy_document_tree_request_rejects_invalid_entity_envelopes() {
        for payload in [
            json!({"doc_id": "doc-tree"}),
            json!({"doc_id": "doc-tree", "nodes": [null]}),
            json!({"doc_id": "doc-tree", "nodes": [], "edges": "not-an-array"}),
            json!({"doc_id": "", "nodes": []}),
        ] {
            let request = ApiEffectRequest {
                contract_version: 1,
                method: "POST".to_owned(),
                path_and_query: "/api/document.upsert_tree".to_owned(),
                body: serde_json::to_vec(&payload).unwrap(),
                principal: Value::Null,
            };
            let error = document_tree_upsert_graph_request(&request)
                .expect_err("invalid legacy request must fail closed");
            assert_eq!(error.status, StatusCode::UNPROCESSABLE_ENTITY);
        }
    }

    #[test]
    fn graph_upsert_builds_typed_atomic_batch_from_shared_fixture() {
        let input = extraction_fixture();
        let source = input.content.as_deref().expect("fixture source text");
        let (batch, nodes, edges) = graph_upsert_mutation_batch(
            &input,
            source,
            &principal_scope(),
            &GraphUpsertExternalEndpoints::default(),
            "knowledge",
        )
        .expect("valid fixture converts to a native graph batch");
        assert_eq!(nodes.len(), 2);
        assert_eq!(edges.len(), 1);
        assert!(nodes.iter().all(|id| !id.starts_with("nn:")));
        assert!(edges.iter().all(|id| !id.starts_with("ne:")));
        assert_eq!(batch.mutations.len(), 3);
        assert_eq!(batch.index_jobs.len(), 3);
        batch.validate().expect("atomic batch is valid");
        let mutations = graph_mutation_batch_value(batch.clone()).expect("store DTO conversion");
        validate_graph_mutation_envelopes(&batch, &mutations)
            .expect("persistent graph envelopes match their mutations");
        let edge = batch
            .mutations
            .iter()
            .find(|mutation| mutation.entity_kind == "edge")
            .expect("edge mutation");
        assert_eq!(edge.payload["source_ids"][0], nodes[0]);
        assert_eq!(edge.payload["target_ids"][0], nodes[1]);
        assert_eq!(edge.scope.namespace, "tenant-a");
        assert_eq!(edge.scope.workspace_id.as_deref(), Some("workspace-a"));
        assert_eq!(edge.scope.graph_space.as_deref(), Some("facts"));
    }

    #[test]
    fn graph_role_changes_metadata_without_changing_generic_storage_contract() {
        let input = extraction_fixture();
        let source = input.content.as_deref().expect("fixture source text");
        for role in [
            "knowledge",
            "conversation",
            "workflow",
            "wisdom",
            "acl",
            "custom:research",
        ] {
            let (batch, _, _) = graph_upsert_mutation_batch(
                &input,
                source,
                &principal_scope(),
                &GraphUpsertExternalEndpoints::default(),
                role,
            )
            .expect("each graph role uses the generic graph-upsert contract");
            assert_eq!(batch.mutations.len(), 3);
            for mutation in &batch.mutations {
                let expected_table = match mutation.entity_kind.as_str() {
                    "node" => "gke_nodes",
                    "edge" => "gke_edges",
                    other => panic!("unexpected entity kind {other:?}"),
                };
                assert_eq!(mutation.table, expected_table);
                assert_eq!(mutation.scope.namespace, "tenant-a");
                assert_eq!(mutation.scope.workspace_id.as_deref(), Some("workspace-a"));
                assert_eq!(mutation.scope.graph_space.as_deref(), Some("facts"));
                assert_eq!(mutation.payload["metadata"]["engine_type"], role);
                assert_eq!(
                    mutation
                        .record
                        .metadata
                        .get("_class_name")
                        .and_then(Value::as_str),
                    Some(if mutation.entity_kind == "node" {
                        "Node"
                    } else {
                        "Edge"
                    })
                );
            }
        }
    }

    #[test]
    fn graph_upsert_can_validate_against_host_loaded_existing_document_text() {
        let mut input = extraction_fixture();
        let source = input.content.take().expect("fixture source text");
        let (batch, nodes, edges) = graph_upsert_mutation_batch(
            &input,
            &source,
            &principal_scope(),
            &GraphUpsertExternalEndpoints::default(),
            "knowledge",
        )
        .expect("stored source text validates an extraction without inline content");
        assert_eq!((batch.mutations.len(), nodes.len(), edges.len()), (3, 2, 1));
    }

    #[test]
    fn graph_upsert_creates_placeholder_when_stored_document_has_no_text() {
        assert!(graph_upsert_should_write_document(None, None));
        assert!(graph_upsert_should_write_document(None, Some("")));
        assert!(!graph_upsert_should_write_document(
            None,
            Some("stored source")
        ));
        assert!(graph_upsert_should_write_document(
            Some(""),
            Some("stored source")
        ));
    }

    #[test]
    fn graph_upsert_checks_exact_source_and_does_not_accept_caller_acl_metadata() {
        let mut input = extraction_fixture();
        input.nodes[0].insert(
            "metadata".to_owned(),
            json!({"lifecycle_status":"tombstoned", "acl_mode":"public", "engine_type":"attacker"}),
        );
        let source = input.content.as_deref().expect("fixture source text");
        let (batch, _, _) = graph_upsert_mutation_batch(
            &input,
            source,
            &principal_scope(),
            &GraphUpsertExternalEndpoints::default(),
            "conversation",
        )
        .expect("LLM-only input is normalized without trusting metadata");
        let node = batch
            .mutations
            .iter()
            .find(|mutation| mutation.entity_kind == "node")
            .expect("node mutation");
        assert_eq!(node.payload["metadata"]["lifecycle_status"], "active");
        assert_eq!(node.payload["metadata"]["engine_type"], "conversation");
        assert!(node.payload["metadata"].get("acl_mode").is_none());

        let mut tampered = extraction_fixture();
        tampered.nodes[0]["references"][0]["excerpt"] = json!("Fabricated");
        let sources = BTreeMap::from([(
            tampered.doc_id.clone(),
            tampered.content.clone().expect("fixture source text"),
        )]);
        assert!(tampered.validate_source_spans(&sources).is_err());
    }

    #[test]
    fn graph_upsert_rejects_dangling_node_endpoints() {
        let mut input = extraction_fixture();
        input.edges[0]["source_ids"][0] = json!("nn:unknown");
        let source = input.content.as_deref().expect("fixture source text");
        assert!(
            graph_upsert_mutation_batch(
                &input,
                source,
                &principal_scope(),
                &GraphUpsertExternalEndpoints::default(),
                "knowledge",
            )
            .is_err()
        );
    }

    #[test]
    fn graph_upsert_orders_hyperedges_by_dependency_not_input_order() {
        let mut input = extraction_fixture();
        input.edges[0]["source_edge_ids"] = json!(["ne:inner"]);
        let mut inner = input.edges[0].clone();
        inner.insert("local_id".to_owned(), json!("ne:inner"));
        inner.insert("id".to_owned(), json!("ne:inner"));
        inner.insert("source_edge_ids".to_owned(), Value::Null);
        inner.insert("target_edge_ids".to_owned(), Value::Null);
        input.edges.push(inner);
        let source = input.content.as_deref().expect("fixture source text");
        let (batch, _, edge_ids) = graph_upsert_mutation_batch(
            &input,
            source,
            &principal_scope(),
            &GraphUpsertExternalEndpoints::default(),
            "knowledge",
        )
        .expect("forward-declared hyperedge is topologically ordered");
        assert_eq!(edge_ids.len(), 2);
        let ordered = batch
            .mutations
            .iter()
            .filter(|mutation| mutation.entity_kind == "edge")
            .map(|mutation| mutation.record.id.as_str())
            .collect::<Vec<_>>();
        assert_eq!(ordered, [edge_ids[1].as_str(), edge_ids[0].as_str()]);
        input.edges[1]["source_edge_ids"] = json!(["ne:connects"]);
        assert!(
            graph_upsert_mutation_batch(
                &input,
                source,
                &principal_scope(),
                &GraphUpsertExternalEndpoints::default(),
                "knowledge",
            )
            .is_err_and(|error| error.contains("cycle"))
        );
    }

    #[test]
    fn graph_upsert_preserves_declared_external_node_endpoint_for_host_validation() {
        let input = extraction_fixture();
        let source = input.content.clone().expect("fixture source text");
        let external_id = "persisted-node".to_owned();
        let external_endpoints = GraphUpsertExternalEndpoints {
            node_ids: std::collections::BTreeSet::from([external_id.clone()]),
            edge_ids: std::collections::BTreeSet::new(),
        };
        let mut input = input;
        input.edges[0]["source_ids"][0] = Value::String(external_id.clone());
        let (batch, _, _) = graph_upsert_mutation_batch(
            &input,
            &source,
            &principal_scope(),
            &external_endpoints,
            "knowledge",
        )
        .expect("host-validated external node references remain canonical");
        let edge = batch
            .mutations
            .iter()
            .find(|mutation| mutation.entity_kind == "edge")
            .expect("edge mutation");
        assert_eq!(edge.payload["source_ids"][0], external_id);
    }

    #[test]
    fn graph_upsert_preserves_declared_external_edge_endpoint_for_host_validation() {
        let mut input = extraction_fixture();
        let mut nested = input.edges[0].clone();
        nested.insert("id".to_owned(), json!("ne:nested-local"));
        nested.insert("source_edge_ids".to_owned(), json!(["persisted-edge"]));
        input.edges.push(nested);
        let source = input.content.clone().expect("fixture source text");
        let external_endpoints = GraphUpsertExternalEndpoints {
            node_ids: std::collections::BTreeSet::new(),
            edge_ids: std::collections::BTreeSet::from(["persisted-edge".to_owned()]),
        };
        let (batch, _, _) = graph_upsert_mutation_batch(
            &input,
            &source,
            &principal_scope(),
            &external_endpoints,
            "knowledge",
        )
        .expect("host-validated external edge references remain canonical");
        let nested_edge = batch
            .mutations
            .iter()
            .find(|mutation| {
                mutation
                    .payload
                    .get("source_edge_ids")
                    .and_then(Value::as_array)
                    .is_some_and(|ids| ids.iter().any(|id| id == "persisted-edge"))
            })
            .expect("nested edge mutation");
        assert!(
            nested_edge.payload["source_edge_ids"]
                .as_array()
                .expect("edge endpoint list")
                .iter()
                .any(|id| id == "persisted-edge")
        );
    }
}

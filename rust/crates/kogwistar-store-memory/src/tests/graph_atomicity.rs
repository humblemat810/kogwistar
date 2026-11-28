    #[test]
    fn typed_graph_mutation_guard_is_atomic_at_the_memory_store_seam() {
        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "typed".to_owned(),
            workspace_id: Some("ws".to_owned()),
            graph_space: Some("facts".to_owned()),
        };
        let fixture: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../contracts/golden/python-graph-model-payloads-v1.json"
        )))
        .expect("valid graph model fixture");
        let payload = fixture["cases"][0]["payload"].clone();
        let envelope = kogwistar_contracts::GraphModelEnvelope::new(
            kogwistar_contracts::GraphModelClass::Node,
            payload.clone(),
        );
        let mutation = GraphMutation {
            scope: scope.clone(),
            table: "gke_nodes".to_owned(),
            entity_kind: "node".to_owned(),
            event_id: "typed-event".to_owned(),
            op: "ADD".to_owned(),
            payload: payload.clone(),
            record: GraphRecord {
                id: "parity-node".to_owned(),
                document: None,
                metadata: payload["metadata"].as_object().cloned().unwrap_or_default(),
                embedding: Some(vec![1.0, 0.0, 0.0]),
            },
            embedding_dim: 3,
        };
        let applied = block_on(store.apply_typed_graph_mutation(mutation.clone(), envelope));
        assert!(applied.is_ok());

        let mut invalid = mutation;
        invalid.event_id = "invalid-event".to_owned();
        invalid.record.id = "different-id".to_owned();
        let invalid_envelope = kogwistar_contracts::GraphModelEnvelope::new(
            kogwistar_contracts::GraphModelClass::Node,
            payload,
        );
        assert!(block_on(store.apply_typed_graph_mutation(invalid, invalid_envelope)).is_err());
        block_on(store.apply_graph_mutation(graph_mutation(
            scope.clone(),
            "typed-event-2",
            "a-parity-node",
            &[0.0, 1.0, 0.0],
        )))
        .expect("insert second record for cursor paging");
        let legacy_records = block_on(store.graph_projection_records(GraphProjectionRead {
            scope: scope.clone(),
            table: "gke_nodes".to_owned(),
            ids: None,
            metadata: Default::default(),
            limit: 10,
        }))
        .expect("legacy read preserves insertion order");
        assert_eq!(
            legacy_records
                .iter()
                .map(|record| record.id.as_str())
                .collect::<Vec<_>>(),
            vec!["parity-node", "a-parity-node"]
        );
        let records = block_on(kogwistar_store::graph_projection_records_all(
            &store,
            GraphProjectionRead {
                scope,
                table: "gke_nodes".to_owned(),
                ids: None,
                metadata: Default::default(),
                limit: 1,
            },
        ))
        .expect("read all memory projection pages");
        assert_eq!(
            records
                .iter()
                .map(|record| record.id.as_str())
                .collect::<Vec<_>>(),
            vec!["a-parity-node", "parity-node"]
        );
        let mut visited = Vec::new();
        let mut page_count = 0;
        block_on(kogwistar_store::for_each_graph_projection_page(
            &store,
            GraphProjectionRead {
                scope: GraphScope {
                    namespace: "typed".to_owned(),
                    workspace_id: Some("ws".to_owned()),
                    graph_space: Some("facts".to_owned()),
                },
                table: "gke_nodes".to_owned(),
                ids: None,
                metadata: Default::default(),
                limit: 1,
            },
            |page| {
                page_count += 1;
                visited.extend(page.iter().map(|record| record.id.clone()));
                Ok(())
            },
        ))
        .expect("visit pages without collecting projection records");
        assert_eq!(page_count, 2);
        assert_eq!(visited, vec!["a-parity-node", "parity-node"]);
    }

    #[test]
    fn graph_projection_keeps_same_id_separate_by_table() {
        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "same-id-projection".to_owned(),
            workspace_id: Some("ws".to_owned()),
            graph_space: Some("universal".to_owned()),
        };
        let node = graph_mutation(scope.clone(), "node-event", "shared-id", &[1.0, 0.0]);
        block_on(store.apply_graph_mutation(node)).unwrap();

        let mut edge = graph_mutation(scope.clone(), "edge-event", "shared-id", &[0.0, 1.0]);
        edge.table = "gke_edges".to_owned();
        edge.entity_kind = "edge".to_owned();
        block_on(store.apply_graph_mutation(edge)).unwrap();

        for (table, expected_embedding) in
            [("gke_nodes", vec![1.0, 0.0]), ("gke_edges", vec![0.0, 1.0])]
        {
            let records = block_on(store.graph_projection_records(GraphProjectionRead {
                scope: scope.clone(),
                table: table.to_owned(),
                ids: None,
                metadata: MetadataFilter::default(),
                limit: 10,
            }))
            .unwrap();
            assert_eq!(records.len(), 1, "{table}");
            assert_eq!(records[0].id, "shared-id");
            assert_eq!(records[0].embedding, Some(expected_embedding.clone()));

            let hits = block_on(
                store.graph_projection_vector_query(GraphProjectionVectorQuery {
                    scope: scope.clone(),
                    table: table.to_owned(),
                    query: VectorQuery {
                        embedding: vec![1.0, 0.0],
                        limit: 10,
                        metadata: MetadataFilter::default(),
                        metric: DistanceMetric::Cosine,
                    },
                    embedding_dim: 2,
                }),
            )
            .unwrap();
            assert_eq!(hits.len(), 1, "{table}");
            assert_eq!(hits[0].record.embedding, Some(expected_embedding));
        }
    }

    #[test]
    fn atomic_graph_mutation_batch_is_supported() {
        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "atomic".to_owned(),
            workspace_id: Some("ws".to_owned()),
            graph_space: Some("facts".to_owned()),
        };
        let mutation = graph_mutation(scope, "atomic-event", "atomic-node", &[1.0, 0.0]);

        let applied = block_on(store.apply_graph_mutations_atomic(vec![mutation]))
            .expect("in-memory store supports atomic graph batches");
        assert_eq!(applied.len(), 1);
        assert!(applied[0].inserted && applied[0].mutated);
    }

    #[test]
    fn graph_mutations_are_full_scope_isolated_and_share_namespace_event_sequence() {
        block_on(async {
            let store = InMemoryStore::new();
            let left = GraphScope {
                namespace: "ns".to_owned(),
                workspace_id: Some("one".to_owned()),
                graph_space: Some("facts".to_owned()),
            };
            let right = GraphScope {
                namespace: "ns".to_owned(),
                workspace_id: Some("two".to_owned()),
                graph_space: Some("facts".to_owned()),
            };
            let other_space = GraphScope {
                namespace: "ns".to_owned(),
                workspace_id: Some("one".to_owned()),
                graph_space: Some("other".to_owned()),
            };
            assert_eq!(
                store
                    .append_entity_event("ns", event("normal", "normal"))
                    .await
                    .unwrap()
                    .event
                    .seq,
                1
            );
            assert_eq!(
                store
                    .apply_graph_mutation(graph_mutation(left.clone(), "left", "same", &[1.0, 0.0]))
                    .await
                    .unwrap()
                    .event
                    .seq,
                2
            );
            assert_eq!(
                store
                    .apply_graph_mutation(graph_mutation(
                        right.clone(),
                        "right",
                        "same",
                        &[0.0, 1.0]
                    ))
                    .await
                    .unwrap()
                    .event
                    .seq,
                3
            );
            assert_eq!(
                store
                    .apply_graph_mutation(graph_mutation(
                        other_space.clone(),
                        "space",
                        "same",
                        &[0.5, 0.5],
                    ))
                    .await
                    .unwrap()
                    .event
                    .seq,
                4
            );
            let retry = store
                .apply_graph_mutation(graph_mutation(left.clone(), "left", "changed", &[1.0, 0.0]))
                .await
                .unwrap();
            assert!(!retry.inserted && !retry.mutated && retry.event.entity_id == "same");
            let read = |scope| GraphProjectionRead {
                scope,
                table: "gke_nodes".to_owned(),
                ids: None,
                metadata: MetadataFilter::default(),
                limit: 10,
            };
            assert_eq!(
                store
                    .graph_projection_records(read(left.clone()))
                    .await
                    .unwrap()[0]
                    .embedding,
                Some(vec![1.0, 0.0])
            );
            assert_eq!(
                store
                    .graph_projection_records(read(right.clone()))
                    .await
                    .unwrap()[0]
                    .embedding,
                Some(vec![0.0, 1.0])
            );
            assert_eq!(
                store
                    .graph_projection_records(read(other_space))
                    .await
                    .unwrap()[0]
                    .embedding,
                Some(vec![0.5, 0.5])
            );
            let matches = store
                .graph_projection_vector_query(GraphProjectionVectorQuery {
                    scope: left,
                    table: "gke_nodes".to_owned(),
                    query: VectorQuery {
                        embedding: vec![1.0, 0.0],
                        limit: 10,
                        metadata: MetadataFilter::default(),
                        metric: DistanceMetric::InnerProduct,
                    },
                    embedding_dim: 2,
                })
                .await
                .unwrap();
            assert_eq!(matches[0].record.id, "same");
            assert_eq!(matches[0].distance, -1.0);
        });
    }

    #[test]
    // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-store-memory/src/lib.rs#memory_mutation_scope_matches_shared_python_contract; python=tests/core/test_backend_contract.py#test_in_memory_vector_mutation_scope_matches_shared_rust_contract; fixture=contracts/golden/graph-mutation-scope-memory-v1.json; rust_test=rust/crates/kogwistar-store-memory/src/lib.rs#memory_mutation_scope_matches_shared_python_contract; python_test=tests/core/test_backend_contract.py#test_in_memory_vector_mutation_scope_matches_shared_rust_contract
    fn memory_mutation_scope_matches_shared_python_contract() {
        block_on(async {
            let fixture: Value = serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../contracts/golden/graph-mutation-scope-memory-v1.json"
            )))
            .expect("shared graph mutation scope contract");
            let store = InMemoryStore::new();

            for record in fixture["records"].as_array().expect("records") {
                let scope = &record["scope"];
                let graph_scope = GraphScope {
                    namespace: scope["namespace"].as_str().unwrap().to_owned(),
                    workspace_id: scope["workspace_id"].as_str().map(str::to_owned),
                    graph_space: scope["graph_space"].as_str().map(str::to_owned),
                };
                let id = record["id"].as_str().expect("record id");
                let embedding = record["embedding"]
                    .as_array()
                    .expect("record embedding")
                    .iter()
                    .map(|value| value.as_f64().expect("embedding component") as f32)
                    .collect::<Vec<_>>();
                let applied = store
                    .apply_graph_mutation(graph_mutation(
                        graph_scope,
                        &format!("event-{id}"),
                        id,
                        &embedding,
                    ))
                    .await
                    .expect("scoped graph mutation");
                assert!(applied.inserted && applied.mutated);
            }

            let embedding = fixture["query_embedding"]
                .as_array()
                .expect("query embedding")
                .iter()
                .map(|value| value.as_f64().expect("query component") as f32)
                .collect::<Vec<_>>();
            for case in fixture["queries"].as_array().expect("queries") {
                let scope = &case["scope"];
                let matches = store
                    .graph_projection_vector_query(GraphProjectionVectorQuery {
                        scope: GraphScope {
                            namespace: scope["namespace"].as_str().unwrap().to_owned(),
                            workspace_id: scope["workspace_id"].as_str().map(str::to_owned),
                            graph_space: scope["graph_space"].as_str().map(str::to_owned),
                        },
                        table: "gke_nodes".to_owned(),
                        query: VectorQuery {
                            embedding: embedding.clone(),
                            limit: 10,
                            metadata: MetadataFilter::default(),
                            metric: DistanceMetric::Cosine,
                        },
                        embedding_dim: embedding.len(),
                    })
                    .await
                    .expect("scope-filtered vector query");
                let actual = matches
                    .iter()
                    .map(|item| item.record.id.as_str())
                    .collect::<Vec<_>>();
                let expected = case["expected_ids"]
                    .as_array()
                    .expect("expected IDs")
                    .iter()
                    .map(|id| id.as_str().expect("expected ID"))
                    .collect::<Vec<_>>();
                assert_eq!(actual, expected);
            }
        });
    }

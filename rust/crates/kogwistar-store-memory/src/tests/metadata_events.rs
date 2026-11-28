    fn record(id: &str, team: &str, embedding: &[f32]) -> GraphRecord {
        let mut result = GraphRecord::new(id);
        result.document = Some(format!("document-{id}"));
        result.metadata.insert("team".to_owned(), json!(team));
        result.embedding = Some(embedding.to_vec());
        result
    }

    #[test]
    fn server_run_memory_keeps_python_divergences() {
        let store = InMemoryStore::new();
        block_on(store.create_server_run(ServerRunCreate {
            run_id: "z".into(),
            conversation_id: "c".into(),
            workflow_id: "w".into(),
            user_id: None,
            user_turn_node_id: "u".into(),
            status: "queued".into(),
        }))
        .unwrap();
        block_on(store.create_server_run(ServerRunCreate {
            run_id: "a".into(),
            conversation_id: "c".into(),
            workflow_id: "w".into(),
            user_id: Some("new".into()),
            user_turn_node_id: "u2".into(),
            status: "running".into(),
        }))
        .unwrap();
        // Explicitly overwrite a duplicate, Python memory semantics.
        block_on(store.create_server_run(ServerRunCreate {
            run_id: "z".into(),
            conversation_id: "c2".into(),
            workflow_id: "w2".into(),
            user_id: None,
            user_turn_node_id: "u3".into(),
            status: "queued".into(),
        }))
        .unwrap();
        assert_eq!(
            block_on(store.server_run("z"))
                .unwrap()
                .unwrap()
                .conversation_id,
            "c2"
        );
        let first = block_on(store.append_server_run_event("z", "one", "{}".into())).unwrap();
        let other = block_on(store.append_server_run_event("a", "one", "{}".into())).unwrap();
        let second = block_on(store.append_server_run_event("z", "two", "{}".into())).unwrap();
        assert_eq!((first.seq, other.seq, second.seq), (1, 1, 2));
        let rows = block_on(store.server_runs(None, None, None, 10)).unwrap();
        assert!(
            rows.windows(2)
                .all(|items| (items[0].created_at_ms, &items[0].run_id)
                    <= (items[1].created_at_ms, &items[1].run_id))
        );
    }

    #[test]
    fn graph_reads_are_namespace_scoped_and_insertion_ordered() {
        block_on(async {
            let store = InMemoryStore::new();
            store
                .upsert_graph_record("alpha", record("z", "red", &[1.0, 0.0]))
                .await
                .unwrap();
            store
                .upsert_graph_record("alpha", record("a", "blue", &[0.0, 1.0]))
                .await
                .unwrap();
            store
                .upsert_graph_record("beta", record("a", "red", &[1.0, 1.0]))
                .await
                .unwrap();
            let all = store
                .graph_records("alpha", &MetadataFilter::default())
                .await
                .unwrap();
            assert_eq!(
                all.iter().map(|item| item.id.as_str()).collect::<Vec<_>>(),
                ["z", "a"]
            );
            assert_eq!(store.graph_record("beta", "z").await.unwrap(), None);
            assert_eq!(
                store
                    .graph_record("beta", "a")
                    .await
                    .unwrap()
                    .unwrap()
                    .metadata["team"],
                Value::String("red".to_owned())
            );
        });
    }

    #[test]
    fn record_upsert_keeps_order_and_delete_reinsert_appends() {
        block_on(async {
            let store = InMemoryStore::new();
            store
                .upsert_graph_record("ns", record("first", "red", &[1.0, 0.0]))
                .await
                .unwrap();
            store
                .upsert_graph_record("ns", record("second", "red", &[0.0, 1.0]))
                .await
                .unwrap();
            store
                .upsert_graph_record("ns", record("first", "blue", &[1.0, 1.0]))
                .await
                .unwrap();
            assert_eq!(
                store
                    .graph_records("ns", &MetadataFilter::default())
                    .await
                    .unwrap()
                    .iter()
                    .map(|record| record.id.as_str())
                    .collect::<Vec<_>>(),
                ["first", "second"]
            );
            assert!(store.delete_graph_record("ns", "first").await.unwrap());
            store
                .upsert_graph_record("ns", record("first", "blue", &[1.0, 1.0]))
                .await
                .unwrap();
            assert_eq!(
                store
                    .graph_records("ns", &MetadataFilter::default())
                    .await
                    .unwrap()
                    .iter()
                    .map(|record| record.id.as_str())
                    .collect::<Vec<_>>(),
                ["second", "first"]
            );
        });
    }

    #[test]
    fn metadata_filter_requires_every_exact_predicate() {
        block_on(async {
            let store = InMemoryStore::new();
            let mut first = record("first", "red", &[1.0, 0.0]);
            first.metadata.insert("active".to_owned(), json!(true));
            store.upsert_graph_record("ns", first).await.unwrap();
            store
                .upsert_graph_record("ns", record("second", "red", &[0.0, 1.0]))
                .await
                .unwrap();
            let filter = MetadataFilter {
                equals: BTreeMap::from([
                    ("team".to_owned(), json!("red")),
                    ("active".to_owned(), json!(true)),
                ]),
            };
            assert_eq!(
                store
                    .graph_records("ns", &filter)
                    .await
                    .unwrap()
                    .iter()
                    .map(|item| item.id.as_str())
                    .collect::<Vec<_>>(),
                ["first"]
            );
        });
    }

    #[test]
    fn event_identity_is_idempotent_and_replay_is_ordered() {
        block_on(async {
            let store = InMemoryStore::new();
            let first = store
                .append_entity_event("ns", event("evt-1", "one"))
                .await
                .unwrap();
            let second = store
                .append_entity_event("ns", event("evt-2", "two"))
                .await
                .unwrap();
            let retry = store
                .append_entity_event("ns", event("evt-1", "changed"))
                .await
                .unwrap();
            let other = store
                .append_entity_event("other", event("evt-1", "one"))
                .await
                .unwrap();
            assert_eq!(
                (first.event.seq, second.event.seq, other.event.seq),
                (1, 2, 1)
            );
            assert!(!retry.inserted);
            assert_eq!(retry.event.entity_id, "one");
            assert_eq!(
                store
                    .replay_events("ns", 0, 10)
                    .await
                    .unwrap()
                    .iter()
                    .map(|item| item.seq)
                    .collect::<Vec<_>>(),
                [1, 2]
            );
            assert_eq!(store.replay_events("ns", 1, 1).await.unwrap()[0].seq, 2);
        });
    }

    #[test]
    fn restore_event_snapshot_preserves_retained_sequences_cursors_and_identity() {
        block_on(async {
            let store = InMemoryStore::new();
            store
                .restore_event_snapshot(
                    vec![
                        EntityEvent {
                            namespace: "ns".to_owned(),
                            seq: 3,
                            event_id: "evt-3".to_owned(),
                            entity_kind: "node".to_owned(),
                            entity_id: "three".to_owned(),
                            op: "UPSERT".to_owned(),
                            payload: json!({"id": "three"}),
                        },
                        EntityEvent {
                            namespace: "ns".to_owned(),
                            seq: 5,
                            event_id: "evt-5".to_owned(),
                            entity_kind: "node".to_owned(),
                            entity_id: "five".to_owned(),
                            op: "UPSERT".to_owned(),
                            payload: json!({"id": "five"}),
                        },
                    ],
                    vec![
                        ReplayCursor {
                            namespace: "ns".to_owned(),
                            consumer: "replay".to_owned(),
                            last_seq: 9,
                        },
                        ReplayCursor {
                            namespace: "empty".to_owned(),
                            consumer: "replay".to_owned(),
                            last_seq: 12,
                        },
                    ],
                )
                .unwrap();
            assert_eq!(store.latest_event_seq("ns").await.unwrap(), 5);
            assert_eq!(
                store
                    .replay_events("ns", 0, 10)
                    .await
                    .unwrap()
                    .iter()
                    .map(|event| event.seq)
                    .collect::<Vec<_>>(),
                [3, 5]
            );
            assert_eq!(
                store.replay_cursor("ns", "replay").await.unwrap().last_seq,
                9
            );
            assert_eq!(store.latest_event_seq("empty").await.unwrap(), 0);
            assert_eq!(
                store
                    .replay_cursor("empty", "replay")
                    .await
                    .unwrap()
                    .last_seq,
                12
            );
            assert_eq!(
                store
                    .append_entity_event("ns", event("evt-6", "six"))
                    .await
                    .unwrap()
                    .event
                    .seq,
                6
            );
            assert!(
                !store
                    .append_entity_event("ns", event("evt-3", "changed"))
                    .await
                    .unwrap()
                    .inserted
            );
            assert_eq!(
                store
                    .advance_replay_cursor("ns", "new", 7)
                    .await
                    .unwrap_err(),
                StoreError::CursorOutOfRange {
                    cursor: 7,
                    latest: 6
                }
            );
        });
    }

    #[test]
    fn restore_event_snapshot_rejects_invalid_event_shapes() {
        let store = InMemoryStore::new();
        let valid = |seq: i64, event_id: &str| EntityEvent {
            namespace: "ns".to_owned(),
            seq,
            event_id: event_id.to_owned(),
            entity_kind: "node".to_owned(),
            entity_id: event_id.to_owned(),
            op: "UPSERT".to_owned(),
            payload: json!({}),
        };
        assert_eq!(
            store
                .restore_event_snapshot(
                    vec![EntityEvent {
                        namespace: String::new(),
                        ..valid(1, "evt")
                    }],
                    vec![]
                )
                .unwrap_err(),
            StoreError::EmptyNamespace
        );
        assert_eq!(
            store
                .restore_event_snapshot(vec![valid(0, "evt")], vec![])
                .unwrap_err(),
            StoreError::InvalidRestoredEventSequence {
                namespace: "ns".to_owned(),
                seq: 0
            }
        );
        assert_eq!(
            store
                .restore_event_snapshot(vec![valid(3, "first"), valid(3, "second")], vec![])
                .unwrap_err(),
            StoreError::InvalidRestoredEventSequence {
                namespace: "ns".to_owned(),
                seq: 3
            }
        );
        assert_eq!(
            store
                .restore_event_snapshot(vec![valid(3, "duplicate"), valid(5, "duplicate")], vec![])
                .unwrap_err(),
            StoreError::DuplicateRestoredEventId {
                namespace: "ns".to_owned(),
                event_id: "duplicate".to_owned()
            }
        );
        assert_eq!(
            store
                .restore_event_snapshot(
                    vec![],
                    vec![ReplayCursor {
                        namespace: String::new(),
                        consumer: "replay".to_owned(),
                        last_seq: 1
                    }]
                )
                .unwrap_err(),
            StoreError::EmptyNamespace
        );
    }

    #[test]
    fn restore_projection_snapshot_is_key_ordered_and_shadow_read_only() {
        block_on(async {
            let store = InMemoryStore::new();
            let projection = |namespace: &str, key: &str, payload: Value| NamedProjection {
                namespace: namespace.to_owned(),
                key: key.to_owned(),
                payload: payload.as_object().unwrap().clone(),
                last_authoritative_seq: 8,
                last_materialized_seq: 7,
                projection_schema_version: 2,
                materialization_status: "ready".to_owned(),
                updated_at_ms: 1234,
            };
            store
                .restore_projection_snapshot(vec![
                    projection("bridge", "z", json!({"nested": {"v": [1, true]}})),
                    projection("bridge", "a", json!({"name": "first"})),
                    projection("other", "a", json!({"name": "isolated"})),
                ])
                .unwrap();
            let shadow = store.shadow_inspection();
            assert_eq!(
                shadow
                    .named_projections("bridge")
                    .await
                    .unwrap()
                    .iter()
                    .map(|projection| projection.key.as_str())
                    .collect::<Vec<_>>(),
                ["a", "z"]
            );
            assert_eq!(
                shadow
                    .named_projection("bridge", "z")
                    .await
                    .unwrap()
                    .unwrap()
                    .payload,
                json!({"nested": {"v": [1, true]}})
                    .as_object()
                    .unwrap()
                    .clone()
            );
            assert_eq!(
                store
                    .named_projection("other", "a")
                    .await
                    .unwrap()
                    .unwrap()
                    .payload["name"],
                Value::String("isolated".to_owned())
            );
        });
    }

    #[test]
    fn restore_projection_snapshot_rejects_duplicate_namespace_key() {
        let store = InMemoryStore::new();
        let projection = |payload: Value| NamedProjection {
            namespace: "bridge".to_owned(),
            key: "same".to_owned(),
            payload: payload.as_object().unwrap().clone(),
            last_authoritative_seq: 1,
            last_materialized_seq: 1,
            projection_schema_version: 1,
            materialization_status: "ready".to_owned(),
            updated_at_ms: 1,
        };
        assert_eq!(
            store
                .restore_projection_snapshot(vec![
                    projection(json!({"v": 1})),
                    projection(json!({"v": 2})),
                ])
                .unwrap_err(),
            StoreError::DuplicateRestoredProjection {
                namespace: "bridge".to_owned(),
                key: "same".to_owned()
            }
        );
    }

    #[test]
    fn named_projection_writes_are_cas_safe_key_ordered_and_namespace_isolated() {
        block_on(async {
            let store = InMemoryStore::new();
            let write = |value: i64| NamedProjectionWrite {
                payload: json!({"z": "雪", "a": value}).as_object().unwrap().clone(),
                last_authoritative_seq: value,
                last_materialized_seq: value,
                projection_schema_version: 1,
                materialization_status: "ready".to_owned(),
            };
            assert!(
                store
                    .compare_and_swap_named_projection("ns", "z", None, None, write(1))
                    .await
                    .unwrap()
            );
            assert!(
                !store
                    .compare_and_swap_named_projection("ns", "z", None, None, write(2))
                    .await
                    .unwrap()
            );
            assert!(
                !store
                    .compare_and_swap_named_projection("ns", "z", Some(0), Some(0), write(2))
                    .await
                    .unwrap()
            );
            assert!(
                store
                    .compare_and_swap_named_projection("ns", "z", Some(1), Some(1), write(2))
                    .await
                    .unwrap()
            );
            store
                .replace_named_projection("ns", "a", write(3))
                .await
                .unwrap();
            store
                .replace_named_projection("other", "a", write(4))
                .await
                .unwrap();
            assert_eq!(
                store
                    .named_projections("ns")
                    .await
                    .unwrap()
                    .iter()
                    .map(|row| row.key.as_str())
                    .collect::<Vec<_>>(),
                ["a", "z"]
            );
            store.clear_projection_namespace("ns").await.unwrap();
            assert!(store.named_projections("ns").await.unwrap().is_empty());
            assert!(
                store
                    .named_projection("other", "a")
                    .await
                    .unwrap()
                    .is_some()
            );
        });
    }

    #[test]
    fn replay_cursor_is_per_consumer_monotonic_and_bounded() {
        block_on(async {
            let store = InMemoryStore::new();
            store
                .append_entity_event("ns", event("evt-1", "one"))
                .await
                .unwrap();
            store
                .append_entity_event("ns", event("evt-2", "two"))
                .await
                .unwrap();
            assert_eq!(store.replay_cursor("ns", "sink").await.unwrap().last_seq, 0);
            assert_eq!(
                store
                    .advance_replay_cursor("ns", "sink", 1)
                    .await
                    .unwrap()
                    .last_seq,
                1
            );
            assert_eq!(
                store.replay_cursor("ns", "other").await.unwrap().last_seq,
                0
            );
            assert_eq!(
                store
                    .advance_replay_cursor("ns", "sink", 0)
                    .await
                    .unwrap_err(),
                StoreError::CursorRegresses {
                    current: 1,
                    requested: 0
                }
            );
            assert_eq!(
                store
                    .advance_replay_cursor("ns", "sink", 3)
                    .await
                    .unwrap_err(),
                StoreError::CursorOutOfRange {
                    cursor: 3,
                    latest: 2
                }
            );
        });
    }

    #[test]
    fn cosine_vector_query_matches_python_memory_candidates_and_ties() {
        block_on(async {
            let store = InMemoryStore::new();
            store
                .upsert_graph_record("ns", record("z", "keep", &[1.0, 0.0]))
                .await
                .unwrap();
            store
                .upsert_graph_record("ns", record("a", "keep", &[0.0, 1.0]))
                .await
                .unwrap();
            let mut missing = GraphRecord::new("missing");
            missing.metadata.insert("team".to_owned(), json!("keep"));
            store.upsert_graph_record("ns", missing).await.unwrap();
            store
                .upsert_graph_record("ns", record("mismatch", "keep", &[1.0, 0.0, 0.0]))
                .await
                .unwrap();
            store
                .upsert_graph_record("ns", record("zero", "keep", &[0.0, 0.0]))
                .await
                .unwrap();
            store
                .upsert_graph_record("ns", record("skip", "skip", &[1.0, 0.0]))
                .await
                .unwrap();
            let query = VectorQuery {
                embedding: vec![1.0, 1.0],
                limit: 5,
                metadata: MetadataFilter {
                    equals: BTreeMap::from([("team".to_owned(), json!("keep"))]),
                },
                metric: DistanceMetric::Cosine,
            };
            let results = store.vector_query("ns", &query).await.unwrap();
            assert_eq!(
                results
                    .iter()
                    .map(|item| item.record.id.as_str())
                    .collect::<Vec<_>>(),
                ["z", "a", "mismatch", "zero"]
            );
            assert_eq!(results[0].distance, results[1].distance);
            assert_eq!(results[2].distance, 2.0);
            assert_eq!(results[3].distance, 2.0);

            let zero_query = VectorQuery {
                embedding: vec![0.0, 0.0],
                limit: 5,
                metadata: MetadataFilter::default(),
                metric: DistanceMetric::Cosine,
            };
            assert!(
                store
                    .vector_query("ns", &zero_query)
                    .await
                    .unwrap()
                    .iter()
                    .all(|match_| match_.distance == 2.0)
            );

            let strict_l2 = VectorQuery {
                embedding: vec![1.0],
                limit: 5,
                metadata: MetadataFilter::default(),
                metric: DistanceMetric::L2,
            };
            assert_eq!(
                store.vector_query("ns", &strict_l2).await.unwrap_err(),
                StoreError::VectorDimensionMismatch {
                    expected: 1,
                    actual: 2
                }
            );
        });
    }

    #[test]
    // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-store-memory/src/graph.rs#vector_query; python=kogwistar/engine_core/subsystems/read.py#ReadSubsystem.query_nodes; fixture=contracts/golden/graph-vector-metric-semantics-v1.json; rust_test=rust/crates/kogwistar-store-memory/src/tests/metadata_events.rs#graph_vector_metrics_match_shared_python_rust_contract; python_test=tests/core/test_search_nodes_as_of.py#test_postgres_vector_metric_contract_is_shared_with_rust
    fn graph_vector_metrics_match_shared_python_rust_contract() {
        block_on(async {
            let fixture: Value = serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../contracts/golden/graph-vector-metric-semantics-v1.json"
            )))
            .expect("shared graph vector metric contract");
            let store = InMemoryStore::new();
            let query_embedding = fixture["query_embedding"]
                .as_array()
                .expect("query embedding")
                .iter()
                .map(|value| value.as_f64().expect("query component") as f32)
                .collect::<Vec<_>>();
            for vector in fixture["vectors"].as_array().expect("vectors") {
                let id = vector["id"].as_str().expect("vector id");
                let embedding = vector["embedding"]
                    .as_array()
                    .expect("embedding")
                    .iter()
                    .map(|value| value.as_f64().expect("embedding component") as f32)
                    .collect::<Vec<_>>();
                store
                    .upsert_graph_record("metric-contract", record(id, "keep", &embedding))
                    .await
                    .unwrap();
            }

            for case in fixture["cases"].as_array().expect("metric cases") {
                let metric = match case["metric"].as_str() {
                    Some("cosine") => DistanceMetric::Cosine,
                    Some("l2") => DistanceMetric::L2,
                    Some("ip") => DistanceMetric::InnerProduct,
                    other => panic!("unknown metric in shared fixture: {other:?}"),
                };
                let results = store
                    .vector_query(
                        "metric-contract",
                        &VectorQuery {
                            embedding: query_embedding.clone(),
                            limit: 10,
                            metadata: MetadataFilter::default(),
                            metric,
                        },
                    )
                    .await
                    .unwrap();
                let ids = results
                    .iter()
                    .map(|result| result.record.id.as_str())
                    .collect::<Vec<_>>();
                let expected_ids = case["expected_ids"]
                    .as_array()
                    .expect("expected ids")
                    .iter()
                    .map(|value| value.as_str().expect("expected id"))
                    .collect::<Vec<_>>();
                assert_eq!(ids, expected_ids);
                for (index, result) in results.iter().enumerate() {
                    let expected_distance = case["expected_distances"][index]
                        .as_f64()
                        .expect("expected distance");
                    let expected_similarity = case["expected_similarities"][index]
                        .as_f64()
                        .expect("expected similarity");
                    assert!((result.distance - expected_distance).abs() < 1e-6);
                    let similarity =
                        kogwistar_store::similarity_from_distance(Some(result.distance), metric)
                            .expect("finite similarity");
                    assert!((similarity - expected_similarity).abs() < 1e-6);
                }
            }
        });
    }

    #[test]
    fn shadow_inspection_is_read_only_and_does_not_mutate_state() {
        block_on(async {
            let store = InMemoryStore::new();
            store
                .upsert_graph_record("ns", record("one", "red", &[1.0, 0.0]))
                .await
                .unwrap();
            store
                .append_entity_event("ns", event("evt-1", "one"))
                .await
                .unwrap();
            store.advance_replay_cursor("ns", "sink", 1).await.unwrap();
            let shadow = store.shadow_inspection();
            assert_eq!(
                shadow
                    .graph_records("ns", &MetadataFilter::default())
                    .await
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(shadow.replay_events("ns", 0, 10).await.unwrap().len(), 1);
            assert_eq!(
                shadow.replay_cursor("ns", "sink").await.unwrap().last_seq,
                1
            );
            assert_eq!(
                store
                    .graph_records("ns", &MetadataFilter::default())
                    .await
                    .unwrap()
                    .len(),
                1
            );
            assert_eq!(store.latest_event_seq("ns").await.unwrap(), 1);
            assert_eq!(store.replay_cursor("ns", "sink").await.unwrap().last_seq, 1);
        });
    }

    #[test]
    fn graph_authority_capability_declares_atomic_batches_and_index_jobs() {
        let capability = InMemoryStore::new().graph_authority_capability();
        assert_eq!(
            capability,
            GraphAuthorityCapability::AtomicBatchWithIndexJobs
        );
        assert!(capability.supports_single_mutation());
        assert!(capability.supports_atomic_index_jobs());
    }

    #[test]
    fn cloned_handles_share_volatile_state_but_new_store_starts_empty() {
        let store = InMemoryStore::new();
        let shared_handle = store.clone();
        let scope = GraphScope {
            namespace: "volatile-contract".to_owned(),
            workspace_id: None,
            graph_space: None,
        };
        block_on(store.apply_graph_mutation(graph_mutation(
            scope.clone(),
            "volatile-event",
            "volatile-node",
            &[1.0, 0.0],
        )))
        .expect("write to shared in-memory state");

        assert_eq!(
            block_on(shared_handle.replay_events(&scope.namespace, 0, 10))
                .expect("cloned handle reads shared state")
                .len(),
            1
        );
        assert!(
            block_on(InMemoryStore::new().replay_events(&scope.namespace, 0, 10))
                .expect("fresh store has independent volatile state")
                .is_empty()
        );
    }

    #[test]
    fn named_vector_collection_isolated_from_graph_and_other_namespaces() {
        let store = InMemoryStore::new();
        let record = |id: &str, embedding: Vec<f32>| GraphRecord {
            id: id.to_owned(),
            document: Some(format!("index entry {id}")),
            metadata: serde_json::Map::from_iter([("entry".to_owned(), json!(true))]),
            embedding: Some(embedding),
        };
        block_on(store.upsert_vector_collection(
            "knowledge",
            "node_index",
            vec![
                record("idx:one", vec![1.0, 0.0]),
                record("idx:two", vec![0.0, 1.0]),
            ],
        ))
        .expect("named vector entries upsert");
        block_on(store.upsert_vector_collection(
            "other",
            "node_index",
            vec![record("idx:private", vec![1.0, 0.0])],
        ))
        .expect("other namespace entry upsert");

        let query = VectorQuery {
            embedding: vec![1.0, 0.0],
            limit: 10,
            metadata: MetadataFilter::default(),
            metric: DistanceMetric::Cosine,
        };
        let results = block_on(store.query_vector_collection("knowledge", "node_index", &query))
            .expect("query named vector collection");
        assert_eq!(
            results
                .iter()
                .map(|item| item.record.id.as_str())
                .collect::<Vec<_>>(),
            ["idx:one", "idx:two"]
        );
        assert_eq!(results[0].distance, 0.0);
        assert!(
            block_on(store.graph_record("knowledge", "idx:one"))
                .expect("graph read")
                .is_none()
        );
        assert!(
            block_on(store.query_vector_collection("missing", "node_index", &query))
                .expect("isolated namespace query")
                .is_empty()
        );

        block_on(store.delete_vector_collection_records(
            "knowledge",
            "node_index",
            vec!["idx:one".to_owned()],
        ))
        .expect("delete from only the selected collection");
        let remaining = block_on(store.query_vector_collection("knowledge", "node_index", &query))
            .expect("query after delete");
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].record.id, "idx:two");
    }

    #[test]
    fn dedicated_node_index_store_preserves_lookup_order_and_collection_isolation() {
        let store = InMemoryStore::new();
        let make_record = |id: &str, embedding: Vec<f32>| GraphRecord {
            id: id.to_owned(),
            document: Some(format!("entry {id}")),
            metadata: serde_json::Map::new(),
            embedding: Some(embedding),
        };
        block_on(store.upsert_node_index(
            "graph-index",
            vec![
                make_record("idx:a", vec![1.0, 0.0]),
                make_record("idx:b", vec![0.0, 1.0]),
            ],
        ))
        .expect("index upsert");

        let ids = vec!["idx:b".to_owned(), "missing".to_owned(), "idx:a".to_owned()];
        let records = block_on(store.get_node_index("graph-index", &ids)).expect("index read");
        assert_eq!(
            records
                .iter()
                .map(|record| record.id.as_str())
                .collect::<Vec<_>>(),
            ["idx:b", "idx:a"]
        );
        assert!(
            block_on(store.get_node_index("other-index", &ids))
                .expect("isolated index")
                .is_empty()
        );

        let matches = block_on(store.query_node_index(
            "graph-index",
            &VectorQuery {
                embedding: vec![1.0, 0.0],
                limit: 1,
                metadata: MetadataFilter::default(),
                metric: DistanceMetric::Cosine,
            },
        ))
        .expect("index query");
        assert_eq!(matches[0].record.id, "idx:a");
    }

    #[test]
    fn graph_mutation_batch_commits_events_projection_and_index_jobs_atomically() {
        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "memory-atomic".to_owned(),
            workspace_id: Some("workspace".to_owned()),
            graph_space: Some("knowledge".to_owned()),
        };
        let first = graph_mutation(scope.clone(), "first-event", "first", &[1.0, 0.0]);
        let second = graph_mutation(scope.clone(), "second-event", "second", &[0.0, 1.0]);
        let job = NewIndexJob {
            job_id: "first-index-job".to_owned(),
            namespace: scope.namespace.clone(),
            entity_kind: "node".to_owned(),
            entity_id: "first".to_owned(),
            index_kind: "embedding".to_owned(),
            op: "UPSERT".to_owned(),
            payload_json: Some("{}".to_owned()),
            max_retries: 3,
        };
        let batch = GraphMutationBatch {
            mutations: vec![first.clone(), second],
            index_jobs: vec![job],
        };

        let applied = block_on(store.apply_graph_mutations_with_index_jobs_atomic(batch.clone()))
            .expect("valid batch commits");
        assert_eq!(applied.len(), 2);
        assert!(applied.iter().all(|item| item.inserted && item.mutated));
        assert_eq!(
            block_on(store.replay_events(&scope.namespace, 0, 10))
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            block_on(store.graph_projection_records(GraphProjectionRead {
                scope: scope.clone(),
                table: "gke_nodes".to_owned(),
                ids: None,
                metadata: MetadataFilter::default(),
                limit: 10,
            }))
            .unwrap()
            .len(),
            2
        );
        assert_eq!(
            block_on(store.index_jobs(
                Some(&scope.namespace),
                Some("PENDING"),
                None,
                None,
                None,
                10,
            ))
            .unwrap()
            .len(),
            1
        );

        let replay = block_on(store.apply_graph_mutations_with_index_jobs_atomic(batch))
            .expect("exact batch replay is idempotent");
        assert!(replay.iter().all(|item| !item.inserted && !item.mutated));
        assert_eq!(
            block_on(store.replay_events(&scope.namespace, 0, 10))
                .unwrap()
                .len(),
            2
        );
    }

    #[test]
    fn graph_node_edge_snapshot_never_mixes_atomic_batch_revisions() {
        fn graph_batch(scope: &GraphScope, generation: i64) -> GraphMutationBatch {
            let mutation = |table: &str, kind: &str, id: &str| GraphMutation {
                scope: scope.clone(),
                table: table.to_owned(),
                entity_kind: kind.to_owned(),
                event_id: format!("{kind}-{generation}"),
                op: if generation == 0 { "ADD" } else { "REPLACE" }.to_owned(),
                payload: json!({"id": id, "generation": generation}),
                record: GraphRecord {
                    id: id.to_owned(),
                    document: None,
                    metadata: json!({"generation": generation})
                        .as_object()
                        .unwrap()
                        .clone(),
                    embedding: None,
                },
                embedding_dim: 0,
            };
            GraphMutationBatch {
                mutations: vec![
                    mutation("gke_nodes", "node", "node-1"),
                    mutation("gke_edges", "edge", "edge-1"),
                ],
                index_jobs: vec![],
            }
        }

        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "memory-snapshot".to_owned(),
            workspace_id: Some("workspace".to_owned()),
            graph_space: Some("knowledge".to_owned()),
        };
        block_on(store.apply_graph_mutations_with_index_jobs_atomic(graph_batch(&scope, 0)))
            .expect("initial graph pair is valid");

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let writer_store = store.clone();
        let writer_scope = scope.clone();
        let writer_barrier = barrier.clone();
        let writer =
            std::thread::spawn(move || {
                writer_barrier.wait();
                for generation in 1..=500 {
                    block_on(writer_store.apply_graph_mutations_with_index_jobs_atomic(
                        graph_batch(&writer_scope, generation),
                    ))
                    .expect("replacement graph pair is atomic");
                }
            });
        barrier.wait();
        for _ in 0..1_000 {
            let (nodes, edges) = store
                .graph_node_edge_snapshot(&scope, 10)
                .expect("snapshot read succeeds");
            let node_generation = nodes[0].metadata["generation"].as_i64().unwrap();
            let edge_generation = edges[0].metadata["generation"].as_i64().unwrap();
            assert_eq!(node_generation, edge_generation);
        }
        writer.join().expect("writer thread completes");
    }

    #[test]
    fn in_memory_scoped_adjacency_fails_closed_on_invalid_endpoints() {
        use kogwistar_store::{
            GraphAclPrincipal, graph_neighbors_from_records, graph_records_visible_by_acl,
        };
        use std::collections::BTreeSet;

        fn mutation(
            scope: &GraphScope,
            id: &str,
            table: &str,
            kind: &str,
            metadata: serde_json::Map<String, Value>,
            document: Option<String>,
        ) -> GraphMutation {
            GraphMutation {
                scope: scope.clone(),
                table: table.to_owned(),
                entity_kind: kind.to_owned(),
                event_id: format!("event-{id}"),
                op: "ADD".to_owned(),
                payload: json!({"id": id, "metadata": metadata}),
                record: GraphRecord {
                    id: id.to_owned(),
                    document,
                    metadata,
                    embedding: None,
                },
                embedding_dim: 0,
            }
        }

        fn acl_mutation(scope: &GraphScope, id: &str, grain: &str) -> GraphMutation {
            let metadata = json!({
                "entity_type": "acl_record",
                "acl_truth_graph": "knowledge",
                "acl_target_grain": grain,
                "acl_target_entity_id": id,
                "acl_version": 1,
                "acl_mode": "public"
            })
            .as_object()
            .expect("ACL metadata is an object")
            .clone();
            mutation(
                scope,
                &format!("acl-{id}"),
                "gke_nodes",
                "node",
                metadata,
                None,
            )
        }

        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "endpoint-scope-test".to_owned(),
            workspace_id: Some("workspace-a".to_owned()),
            graph_space: Some("facts".to_owned()),
        };
        let foreign_scope = GraphScope {
            graph_space: Some("other-facts".to_owned()),
            ..scope.clone()
        };
        let mut mutations = vec![
            mutation(
                &scope,
                "source-public",
                "gke_nodes",
                "node",
                json!({"label":"source"}).as_object().unwrap().clone(),
                None,
            ),
            acl_mutation(&scope, "source-public", "node"),
            mutation(
                &scope,
                "target-public",
                "gke_nodes",
                "node",
                json!({"label":"target"}).as_object().unwrap().clone(),
                None,
            ),
            acl_mutation(&scope, "target-public", "node"),
        ];

        let edges = [
            (
                "edge-valid",
                json!(["source-public"]),
                json!(["target-public"]),
            ),
            (
                "edge-absent-endpoint",
                json!(["source-public"]),
                json!(["missing-node"]),
            ),
            (
                "edge-malformed-endpoint",
                json!([123]),
                json!(["target-public"]),
            ),
            (
                "edge-cross-scope-endpoint",
                json!(["source-public"]),
                json!(["foreign-node"]),
            ),
        ];
        for (id, source_ids, target_ids) in edges {
            let metadata = json!({
                "source_ids": source_ids,
                "target_ids": target_ids,
                "relation": "links"
            });
            mutations.push(mutation(
                &scope,
                id,
                "gke_edges",
                "edge",
                metadata.as_object().unwrap().clone(),
                Some(metadata.to_string()),
            ));
            mutations.push(acl_mutation(&scope, id, "edge"));
        }
        let foreign_mutations = vec![
            mutation(
                &foreign_scope,
                "foreign-node",
                "gke_nodes",
                "node",
                json!({"label":"out-of-scope"}).as_object().unwrap().clone(),
                None,
            ),
            acl_mutation(&foreign_scope, "foreign-node", "node"),
        ];

        block_on(
            store.apply_graph_mutations_with_index_jobs_atomic(GraphMutationBatch {
                mutations,
                index_jobs: Vec::new(),
            }),
        )
        .expect("fixture graph writes succeed");
        block_on(
            store.apply_graph_mutations_with_index_jobs_atomic(GraphMutationBatch {
                mutations: foreign_mutations,
                index_jobs: Vec::new(),
            }),
        )
        .expect("foreign-scope fixture graph writes succeed");

        let (nodes, edges) = store
            .graph_node_edge_snapshot(&scope, 100)
            .expect("scoped snapshot reads");
        assert!(nodes.iter().all(|node| node.id != "foreign-node"));
        assert_eq!(edges.len(), 4);

        let principal = GraphAclPrincipal {
            principal_id: "reader".to_owned(),
            groups: BTreeSet::new(),
            security_scope: None,
        };
        let (visible_nodes, visible_edges) =
            graph_records_visible_by_acl(&nodes, &edges, "knowledge", &principal);
        assert_eq!(
            visible_edges
                .iter()
                .map(|edge| edge.id.as_str())
                .collect::<BTreeSet<_>>(),
            BTreeSet::from(["edge-valid"])
        );

        let neighbors =
            graph_neighbors_from_records("source-public", &visible_nodes, &visible_edges, None);
        assert_eq!(neighbors.edges, BTreeSet::from(["edge-valid".to_owned()]));
        assert_eq!(
            neighbors.nodes,
            BTreeSet::from(["target-public".to_owned()])
        );
    }

    #[test]
    fn conflicting_graph_writes_are_serialized_within_process() {
        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "memory-conflicting-writes".to_owned(),
            workspace_id: Some("workspace".to_owned()),
            graph_space: Some("knowledge".to_owned()),
        };
        let barrier = Arc::new(std::sync::Barrier::new(3));
        let mut writers = Vec::new();

        for writer_id in ["writer-a", "writer-b"] {
            let writer_store = store.clone();
            let writer_scope = scope.clone();
            let writer_barrier = barrier.clone();
            writers.push(std::thread::spawn(move || {
                let mut mutation = graph_mutation(
                    writer_scope,
                    &format!("event-{writer_id}"),
                    "shared-node",
                    &[1.0, 0.0],
                );
                mutation.op = "REPLACE".to_owned();
                mutation.payload = json!({"id": "shared-node", "writer": writer_id});
                mutation
                    .record
                    .metadata
                    .insert("writer".to_owned(), json!(writer_id));

                writer_barrier.wait();
                block_on(writer_store.apply_graph_mutation(mutation))
                    .expect("serialized conflicting write succeeds")
            }));
        }
        barrier.wait();
        for writer in writers {
            writer.join().expect("writer thread completes");
        }

        let events =
            block_on(store.replay_events(&scope.namespace, 0, 10)).expect("event replay succeeds");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].seq + 1, events[1].seq);

        let records = block_on(store.graph_projection_records(GraphProjectionRead {
            scope,
            table: "gke_nodes".to_owned(),
            ids: None,
            metadata: MetadataFilter::default(),
            limit: 10,
        }))
        .expect("materialized graph read succeeds");
        assert_eq!(records.len(), 1);
        assert_eq!(
            records[0].metadata.get("writer"),
            events[1].payload.get("writer")
        );
    }

    #[test]
    fn graph_vector_snapshot_never_mixes_atomic_graph_revisions() {
        fn graph_batch(scope: &GraphScope, generation: i64) -> GraphMutationBatch {
            let vectors = if generation % 2 == 0 {
                [("north", [1.0, 0.0]), ("east", [0.0, 1.0])]
            } else {
                [("north", [0.0, 1.0]), ("east", [1.0, 0.0])]
            };
            let mutations = vectors
                .into_iter()
                .map(|(id, embedding)| GraphMutation {
                    scope: scope.clone(),
                    table: "gke_nodes".to_owned(),
                    entity_kind: "node".to_owned(),
                    event_id: format!("{id}-{generation}"),
                    op: if generation == 0 { "ADD" } else { "REPLACE" }.to_owned(),
                    payload: json!({"id": id, "generation": generation}),
                    record: GraphRecord {
                        id: id.to_owned(),
                        document: Some(generation.to_string()),
                        metadata: json!({"generation": generation})
                            .as_object()
                            .unwrap()
                            .clone(),
                        embedding: Some(embedding.to_vec()),
                    },
                    embedding_dim: 2,
                })
                .collect();
            GraphMutationBatch {
                mutations,
                index_jobs: Vec::new(),
            }
        }

        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "memory-vector-snapshot".to_owned(),
            workspace_id: Some("workspace".to_owned()),
            graph_space: Some("knowledge".to_owned()),
        };
        block_on(store.apply_graph_mutations_with_index_jobs_atomic(graph_batch(&scope, 0)))
            .expect("initial graph batch is valid");

        let barrier = Arc::new(std::sync::Barrier::new(2));
        let writer_store = store.clone();
        let writer_scope = scope.clone();
        let writer_barrier = barrier.clone();
        let writer =
            std::thread::spawn(move || {
                writer_barrier.wait();
                for generation in 1..=500 {
                    block_on(writer_store.apply_graph_mutations_with_index_jobs_atomic(
                        graph_batch(&writer_scope, generation),
                    ))
                    .expect("replacement graph batch is atomic");
                }
            });
        barrier.wait();
        let query = VectorQuery {
            embedding: vec![1.0, 0.0],
            limit: 10,
            metadata: MetadataFilter::default(),
            metric: DistanceMetric::Cosine,
        };
        for _ in 0..1_000 {
            let (nodes, edges, matches) = store
                .graph_node_edge_vector_snapshot(
                    &scope,
                    10,
                    "gke_nodes",
                    std::slice::from_ref(&query),
                )
                .expect("consistent graph and vector snapshot succeeds");
            assert!(edges.is_empty());
            let generation = nodes[0].metadata["generation"].as_i64().unwrap();
            assert!(
                nodes
                    .iter()
                    .all(|node| node.metadata["generation"].as_i64() == Some(generation))
            );
            let best = matches[0].first().expect("vector candidate exists");
            assert_eq!(
                best.record.metadata["generation"].as_i64(),
                Some(generation)
            );
            assert_eq!(
                best.record.id,
                if generation % 2 == 0 { "north" } else { "east" }
            );
        }
        writer.join().expect("writer thread completes");
    }

    #[test]
    fn invalid_graph_mutation_batch_has_no_partial_memory_effects() {
        let store = InMemoryStore::new();
        let scope = GraphScope {
            namespace: "memory-rollback".to_owned(),
            workspace_id: None,
            graph_space: None,
        };
        let first = graph_mutation(scope.clone(), "valid-event", "valid", &[1.0, 0.0]);
        let mut invalid = graph_mutation(scope.clone(), "invalid-event", "invalid", &[0.0, 1.0]);
        invalid.payload = serde_json::json!({"id": 4});
        let result = block_on(store.apply_graph_mutations_with_index_jobs_atomic(
            GraphMutationBatch {
                mutations: vec![first, invalid],
                index_jobs: vec![NewIndexJob {
                    job_id: "must-not-appear".to_owned(),
                    namespace: scope.namespace.clone(),
                    entity_kind: "node".to_owned(),
                    entity_id: "valid".to_owned(),
                    index_kind: "embedding".to_owned(),
                    op: "UPSERT".to_owned(),
                    payload_json: None,
                    max_retries: 3,
                }],
            },
        ));
        assert!(result.is_err());
        assert!(
            block_on(store.replay_events(&scope.namespace, 0, 10))
                .unwrap()
                .is_empty()
        );
        assert!(
            block_on(store.index_jobs(Some(&scope.namespace), None, None, None, None, 10,))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn direct_graph_records_keep_node_and_edge_identity_disjoint() {
        let store = InMemoryStore::new();
        block_on(store.upsert_graph_record_of_kind(
            "typed-direct",
            GraphEntityKind::Node,
            record("shared-id", "node", &[1.0, 0.0]),
        ))
        .unwrap();
        block_on(store.upsert_graph_record_of_kind(
            "typed-direct",
            GraphEntityKind::Edge,
            record("shared-id", "edge", &[0.0, 1.0]),
        ))
        .unwrap();

        let node = block_on(store.graph_record_of_kind(
            "typed-direct",
            GraphEntityKind::Node,
            "shared-id",
        ))
        .unwrap()
        .unwrap();
        let edge = block_on(store.graph_record_of_kind(
            "typed-direct",
            GraphEntityKind::Edge,
            "shared-id",
        ))
        .unwrap()
        .unwrap();
        assert_eq!(node.metadata["team"], "node");
        assert_eq!(edge.metadata["team"], "edge");
        assert_eq!(
            block_on(store.graph_records_of_kind(
                "typed-direct",
                GraphEntityKind::Node,
                &MetadataFilter::default(),
            ))
            .unwrap()
            .len(),
            1
        );
        assert_eq!(
            block_on(store.graph_records_of_kind(
                "typed-direct",
                GraphEntityKind::Edge,
                &MetadataFilter::default(),
            ))
            .unwrap()
            .len(),
            1
        );

        let query = VectorQuery {
            embedding: vec![1.0, 0.0],
            limit: 5,
            metadata: MetadataFilter::default(),
            metric: DistanceMetric::Cosine,
        };
        let node_hits =
            block_on(store.vector_query_of_kind("typed-direct", GraphEntityKind::Node, &query))
                .unwrap();
        let edge_hits =
            block_on(store.vector_query_of_kind("typed-direct", GraphEntityKind::Edge, &query))
                .unwrap();
        assert_eq!(node_hits[0].distance, 0.0);
        assert_eq!(edge_hits[0].distance, 1.0);
        assert!(block_on(store.graph_record("typed-direct", "shared-id")).is_err());
        assert!(block_on(store.delete_graph_record("typed-direct", "shared-id")).is_err());
        assert!(
            block_on(store.delete_graph_record_of_kind(
                "typed-direct",
                GraphEntityKind::Node,
                "shared-id",
            ))
            .unwrap()
        );
        assert!(
            block_on(store.graph_record_of_kind(
                "typed-direct",
                GraphEntityKind::Node,
                "shared-id",
            ))
            .unwrap()
            .is_none()
        );
        assert!(
            block_on(store.graph_record_of_kind(
                "typed-direct",
                GraphEntityKind::Edge,
                "shared-id",
            ))
            .unwrap()
            .is_some()
        );
    }

    #[test]
    fn graph_vector_query_as_of_preserves_backend_order_and_redirect_scores() {
        let store = InMemoryStore::new();
        let mut old_nearest = record("old-nearest", "team", &[1.0, 0.0]);
        old_nearest
            .metadata
            .insert("lifecycle_status".to_owned(), json!("tombstoned"));
        old_nearest
            .metadata
            .insert("deleted_at".to_owned(), json!("2026-01-01T00:00:00Z"));
        old_nearest
            .metadata
            .insert("redirect_to_id".to_owned(), json!("current"));
        let mut old_next = record("old-next", "team", &[0.8, 0.6]);
        old_next
            .metadata
            .insert("lifecycle_status".to_owned(), json!("tombstoned"));
        old_next
            .metadata
            .insert("deleted_at".to_owned(), json!("2026-01-01T00:00:00Z"));
        old_next
            .metadata
            .insert("redirect_to_id".to_owned(), json!("current"));
        for node in [
            old_nearest,
            record("current", "team", &[0.5, 0.8660254]),
            record("live", "team", &[0.0, 1.0]),
            old_next,
        ] {
            block_on(store.upsert_graph_record_of_kind("as-of-query", GraphEntityKind::Node, node))
                .unwrap();
        }

        let hits = block_on(store.vector_query_nodes_as_of(
            "as-of-query",
            &VectorQuery {
                embedding: vec![1.0, 0.0],
                limit: 10,
                metadata: MetadataFilter::default(),
                metric: DistanceMetric::Cosine,
            },
            "2026-01-02T00:00:00Z",
            true,
            16,
        ))
        .unwrap();

        assert_eq!(
            hits.iter()
                .map(|hit| hit.record.id.as_str())
                .collect::<Vec<_>>(),
            ["current", "live"]
        );
        assert_eq!(
            hits[0].distance, 0.0,
            "redirect keeps source candidate score"
        );
        assert!((hits[1].distance - 1.0).abs() < 1e-6);
    }

    #[test]
    fn numeric_lte_vector_filter_is_applied_before_top_n() {
        let store = InMemoryStore::new();
        for (id, level, embedding) in [
            ("nearest-deep", 4, vec![1.0_f32, 0.0]),
            ("next-shallow", 1, vec![0.9, 0.1]),
            ("last-shallow", 2, vec![0.8, 0.2]),
        ] {
            let mut metadata = serde_json::Map::new();
            metadata.insert("level_from_root".to_owned(), json!(level));
            block_on(store.upsert_graph_record_of_kind(
                "level-filter",
                GraphEntityKind::Node,
                GraphRecord {
                    id: id.to_owned(),
                    document: None,
                    metadata,
                    embedding: Some(embedding),
                },
            ))
            .unwrap();
        }
        let query = VectorQuery {
            embedding: vec![1.0, 0.0],
            limit: 1,
            metadata: MetadataFilter::default(),
            metric: DistanceMetric::Cosine,
        };
        let matches = block_on(store.vector_query_of_kind_numeric_lte(
            "level-filter",
            GraphEntityKind::Node,
            &query,
            "level_from_root",
            2.0,
        ))
        .unwrap();
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].record.id, "next-shallow");
        let shadow = store.shadow_inspection();
        let shadow_matches = block_on(shadow.vector_query_of_kind_numeric_lte(
            "level-filter",
            GraphEntityKind::Node,
            &query,
            "level_from_root",
            2.0,
        ))
        .unwrap();
        assert_eq!(shadow_matches, matches);
    }

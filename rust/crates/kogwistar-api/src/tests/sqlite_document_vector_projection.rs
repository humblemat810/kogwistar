use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Default)]
struct RecordingDocumentVectorStore {
    fail_next: AtomicBool,
    records: Mutex<Vec<(String, String, GraphRecord)>>,
}

impl kogwistar_store::VectorCollectionStore for RecordingDocumentVectorStore {
    async fn upsert_vector_collection(
        &self,
        namespace: &str,
        collection: &str,
        records: Vec<GraphRecord>,
    ) -> Result<(), StoreError> {
        if self.fail_next.swap(false, Ordering::SeqCst) {
            return Err(StoreError::Backend {
                backend: "test-vector-store".to_owned(),
                message: "temporary Chroma outage".to_owned(),
            });
        }
        self.records.lock().unwrap().extend(
            records
                .into_iter()
                .map(|record| (namespace.to_owned(), collection.to_owned(), record)),
        );
        Ok(())
    }

    async fn delete_vector_collection_records(
        &self,
        _namespace: &str,
        _collection: &str,
        _ids: Vec<String>,
    ) -> Result<(), StoreError> {
        Ok(())
    }

    async fn query_vector_collection(
        &self,
        _namespace: &str,
        _collection: &str,
        _query: &VectorQuery,
    ) -> Result<Vec<kogwistar_store::VectorMatch>, StoreError> {
        Ok(Vec::new())
    }
}

fn queue_document_projection(store: &SqliteStore, id: &str, workspace: &str) {
    let scope = GraphScope {
        namespace: "tenant-a".to_owned(),
        workspace_id: Some(workspace.to_owned()),
        graph_space: Some("knowledge".to_owned()),
    };
    let record = GraphRecord {
        id: id.to_owned(),
        document: Some(format!("OCR content for {id}")),
        metadata: serde_json::json!({"doc_type": "ocr", "origin": "fixture"})
            .as_object()
            .unwrap()
            .clone(),
        embedding: Some(vec![0.6, 0.8, 0.0]),
    };
    let write = DocumentProjectionUpsert {
        scope: scope.clone(),
        record,
        embedding_dim: 3,
    };
    let job = NewIndexJob {
        job_id: format!("document-vector-{id}"),
        namespace: scope.namespace.clone(),
        entity_kind: "document".to_owned(),
        entity_id: id.to_owned(),
        index_kind: "document_embedding".to_owned(),
        op: "UPSERT".to_owned(),
        payload_json: Some(
            serde_json::json!({
                "workspace_id": scope.workspace_id,
                "graph_space": scope.graph_space,
            })
            .to_string(),
        ),
        max_retries: 5,
    };
    store
        .upsert_source_document_projection_with_index_job(write, job)
        .unwrap();
}

#[tokio::test]
async fn sqlite_document_vector_worker_projects_scoped_records_to_named_collection() {
    let path = std::env::temp_dir().join(format!(
        "kogwistar-document-vector-worker-{}.sqlite",
        uuid::Uuid::new_v4().simple()
    ));
    let store = SqliteStore::open(&path).unwrap();
    queue_document_projection(&store, "doc-visible", "workspace-a");
    queue_document_projection(&store, "doc-other", "workspace-b");
    let vectors = RecordingDocumentVectorStore::default();

    let summary = SqliteRunApplicationService::run_sqlite_document_vector_projection_jobs_once(
        &store,
        &vectors,
        "documents",
        10,
        30,
        Some("tenant-a"),
    )
    .await
    .unwrap();

    assert_eq!(summary.claimed, 2);
    assert_eq!(summary.projected, 2);
    let records = vectors.records.lock().unwrap();
    assert_eq!(records.len(), 2);
    assert!(records.iter().all(|(namespace, collection, _)| {
        namespace == "tenant-a" && collection == "documents"
    }));
    let visible = records
        .iter()
        .find(|(_, _, record)| record.id == "doc-visible")
        .unwrap();
    assert_eq!(visible.2.document.as_deref(), Some("OCR content for doc-visible"));
    assert_eq!(visible.2.embedding.as_deref(), Some(&[0.6, 0.8, 0.0][..]));
    assert_eq!(visible.2.metadata["workspace_id"], "workspace-a");
    assert_eq!(visible.2.metadata["graph_space"], "knowledge");
    let jobs = store
        .list_index_jobs(
            Some("tenant-a"),
            Some("DONE"),
            Some("document"),
            None,
            Some("document_embedding"),
            10,
        )
        .unwrap();
    assert_eq!(jobs.len(), 2);

    drop(store);
    remove_test_sqlite(&path);
}

#[tokio::test]
async fn sqlite_document_vector_worker_retries_after_store_reopen() {
    let path = std::env::temp_dir().join(format!(
        "kogwistar-document-vector-retry-{}.sqlite",
        uuid::Uuid::new_v4().simple()
    ));
    let store = SqliteStore::open(&path).unwrap();
    queue_document_projection(&store, "doc-retry", "workspace-a");
    let vectors = RecordingDocumentVectorStore {
        fail_next: AtomicBool::new(true),
        records: Mutex::new(Vec::new()),
    };

    let failed = SqliteRunApplicationService::run_sqlite_document_vector_projection_jobs_once(
        &store,
        &vectors,
        "documents",
        1,
        30,
        Some("tenant-a"),
    )
    .await
    .unwrap();
    assert_eq!(failed.retried, 1);
    assert!(vectors.records.lock().unwrap().is_empty());
    drop(store);

    let reopened = SqliteStore::open(&path).unwrap();
    let recovered = SqliteRunApplicationService::run_sqlite_document_vector_projection_jobs_once(
        &reopened,
        &vectors,
        "documents",
        1,
        30,
        Some("tenant-a"),
    )
    .await
    .unwrap();
    assert_eq!(recovered.projected, 1);
    assert_eq!(vectors.records.lock().unwrap().len(), 1);
    assert_eq!(
        reopened
            .list_index_jobs(
                Some("tenant-a"),
                Some("DONE"),
                Some("document"),
                Some("doc-retry"),
                Some("document_embedding"),
                10,
            )
            .unwrap()
            .len(),
        1
    );

    drop(reopened);
    remove_test_sqlite(&path);
}

#[tokio::test]
#[ignore = "requires live Chroma at KOGWISTAR_TEST_CHROMA_URL"]
async fn sqlite_document_vector_worker_projects_and_retrieves_from_live_chroma() {
    use kogwistar_store::VectorCollectionStore;

    struct FixedEmbeddingProvider;
    impl kogwistar_engine::embedding::EmbeddingProvider for FixedEmbeddingProvider {
        fn profile(&self) -> &kogwistar_engine::embedding::EmbeddingProfile {
            static PROFILE: std::sync::OnceLock<kogwistar_engine::embedding::EmbeddingProfile> =
                std::sync::OnceLock::new();
            PROFILE.get_or_init(|| kogwistar_engine::embedding::EmbeddingProfile {
                provider: "test".to_owned(),
                model: "live-chroma-fixture".to_owned(),
                dimension: 3,
                similarity_metric: "cosine".to_owned(),
                endpoint_fingerprint: None,
                max_sequence_length: None,
                crop_token_budget: None,
                tokenizer_fingerprint: None,
                crop_policy: None,
                embedding_kind: None,
                model_revision: None,
                preprocessing_fingerprint: None,
                max_image_patches: None,
            })
        }

        fn embed<'a>(
            &'a self,
            texts: &'a [String],
        ) -> kogwistar_engine::embedding::EmbeddingFuture<'a> {
            Box::pin(async move { Ok(texts.iter().map(|_| vec![0.6, 0.8, 0.0]).collect()) })
        }
    }

    let endpoint = std::env::var("KOGWISTAR_TEST_CHROMA_URL")
        .expect("set KOGWISTAR_TEST_CHROMA_URL to a disposable Chroma service");
    let collection = format!("kogwistar-doc-{}", uuid::Uuid::new_v4().simple());
    let chroma_config = |name: String| kogwistar_store_chroma::ChromaStoreConfig {
        endpoint: endpoint.clone(),
        collection: name,
        ..Default::default()
    };
    let graph = kogwistar_store_chroma::ChromaGraphStore::connect_entity_collections(
        chroma_config(format!("kogwistar-doc-n-{}", uuid::Uuid::new_v4().simple())),
        chroma_config(format!("kogwistar-doc-e-{}", uuid::Uuid::new_v4().simple())),
    )
    .await
    .expect("connect live Chroma graph collections");
    let index = kogwistar_store_chroma::ChromaVectorCollectionStore::connect(
        chroma_config(collection.clone()),
    )
    .await
    .expect("connect disposable live Chroma collection");
    let path = std::env::temp_dir().join(format!(
        "kogwistar-document-vector-live-{}.sqlite",
        uuid::Uuid::new_v4().simple()
    ));
    let service = SqliteRunApplicationService::open(&path)
        .unwrap()
        .with_chroma_graph(graph)
        .with_chroma_document_index(index.clone(), collection.clone())
        .with_embedding_provider(Arc::new(FixedEmbeddingProvider));
    let upsert = service
        .execute(ApiEffectRequest {
            contract_version: 1,
            method: "POST".to_owned(),
            path_and_query: "/api/document".to_owned(),
            body: serde_json::to_vec(&json!({
                "contract_version": 1,
                "doc_id": "live-doc",
                "doc_type": "text",
                "content": "OCR content for live-doc",
                "metadata": {"origin": "live-smoke"}
            }))
            .unwrap(),
            principal: json!({
                "sub": "live-owner",
                "user_id": "live-owner",
                "role": "rw",
                "ns": ["tenant-a"],
                "storage_ns": "tenant-a",
                "workspace": "workspace-live",
                "graph_space": "knowledge",
                "capabilities": ["write_graph"]
            }),
        })
        .await;
    assert_eq!(upsert.status, StatusCode::OK.as_u16());
    let store = &service.store;
    let queued = store
        .list_index_jobs(
            Some("tenant-a"),
            Some("PENDING"),
            Some("document"),
            Some("live-doc"),
            Some("document_embedding"),
            10,
        )
        .unwrap();
    assert_eq!(queued.len(), 1, "API write must durably enqueue projection");

    let summary = service
        .run_document_embedding_projection_jobs_once(10, 30, Some("tenant-a"))
        .await
        .expect("project queued document into live Chroma");
    assert_eq!(summary.projected, 1);
    assert_eq!(summary.failed, 0);

    let matches = index
        .query_vector_collection(
            "tenant-a",
            &collection,
            &VectorQuery {
                embedding: vec![0.6, 0.8, 0.0],
                limit: 5,
                metadata: MetadataFilter {
                    equals: BTreeMap::from([("workspace_id".to_owned(), json!("workspace-live"))]),
                },
                metric: DistanceMetric::Cosine,
            },
        )
        .await
        .expect("retrieve projected document from live Chroma");
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].record.id, "live-doc");
    assert_eq!(matches[0].record.document.as_deref(), Some("OCR content for live-doc"));
    assert_eq!(matches[0].record.metadata["graph_space"], "knowledge");

    let wrong_namespace = index
        .query_vector_collection(
            "tenant-b",
            &collection,
            &VectorQuery {
                embedding: vec![0.6, 0.8, 0.0],
                limit: 5,
                metadata: MetadataFilter::default(),
                metric: DistanceMetric::Cosine,
            },
        )
        .await
        .expect("query live Chroma with a different namespace");
    assert!(wrong_namespace.is_empty());
    index
        .delete_vector_collection_records("tenant-a", &collection, vec!["live-doc".to_owned()])
        .await
        .expect("remove live smoke record");

    drop(service);
    remove_test_sqlite(&path);
}

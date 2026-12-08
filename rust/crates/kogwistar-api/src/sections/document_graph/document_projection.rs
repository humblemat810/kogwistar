const INTERNAL_DOCUMENT_PROJECTION_ROUTE: &str = "/internal/document/projection";
const INTERNAL_DOCUMENT_LOOKUP_ROUTE: &str = "/internal/document/lookup";
const PUBLIC_DOCUMENT_UPSERT_ROUTE: &str = "/api/document";
const PUBLIC_GRAPH_UPSERT_ROUTE: &str = "/api/graph/upsert";
const PUBLIC_DOCUMENT_TREE_UPSERT_ROUTE: &str = "/api/document.upsert_tree";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct DocumentLookupRequest {
    file_name: String,
}

async fn document_id_lookup_effect<S: DocumentStore>(
    request: &ApiEffectRequest,
    store: &S,
    capabilities: &SharedCapabilityState,
) -> ApiEffectResponse {
    if !capability_allowed(request, capabilities, "read_graph", &["read_graph"]) {
        return effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_CAPABILITY_FORBIDDEN",
            "Document lookup requires read_graph capability",
        );
    }
    if !store.supports_document_projection_lookup() {
        return effect_error(
            StatusCode::NOT_IMPLEMENTED,
            "KOGWISTAR_DOCUMENT_LOOKUP_UNSUPPORTED",
            "The configured document store does not support scoped document lookup",
        );
    }
    let input = match serde_json::from_slice::<DocumentLookupRequest>(&request.body) {
        Ok(input) if !input.file_name.trim().is_empty() => input,
        Ok(_) => {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                "file_name must be a non-empty string",
            );
        }
        Err(error) => {
            return effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error.to_string(),
            );
        }
    };
    let security_scope = security_scope_value(&request.principal);
    let scope = GraphScope {
        namespace: security_scope["storage_namespace"]
            .as_str()
            .unwrap_or("default")
            .to_owned(),
        workspace_id: request
            .principal
            .get("workspace_id")
            .or_else(|| request.principal.get("workspace"))
            .and_then(Value::as_str)
            .map(str::to_owned),
        graph_space: request
            .principal
            .get("graph_space")
            .and_then(Value::as_str)
            .map(str::to_owned),
    };
    match store
        .document_projection_ids(scope, vec![input.file_name])
        .await
    {
        Ok(ids) => json_effect(StatusCode::OK, json!({"ids": ids})),
        Err(error) => effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_STORE_ERROR",
            error.to_string(),
        ),
    }
}

fn admin_document_delete_id(path_and_query: &str) -> Option<&str> {
    let path = path_and_query.split('?').next()?;
    let id = path.strip_prefix("/admin/doc/")?;
    (!id.is_empty() && !id.contains('/')).then_some(id)
}

// PYTHON_PARITY_NOTE_V1: Match Python's document rollback response and durable tombstone semantics; rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#admin_document_delete_effect; python=kogwistar/server_mcp_with_admin.py#admin_delete_doc; fixture=contracts/golden/document-delete-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/server_readiness.rs#admin_document_delete_commits_rollback_and_index_intent; python_test=tests/server/test_chat_server_api_admin.py#test_admin_delete_doc_uses_engine_rollback_lifecycle
async fn admin_document_delete_effect<S: DocumentStore>(
    request: &ApiEffectRequest,
    store: &S,
    document_id: &str,
) -> ApiEffectResponse {
    if principal_role(&request.principal) != "rw" {
        return effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_ROLE_FORBIDDEN",
            "Document deletion requires rw role",
        );
    }
    if document_id.trim().is_empty() {
        return effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            "doc_id must be a non-empty string",
        );
    }
    if !store.supports_document_rollback() {
        return effect_error(
            StatusCode::NOT_IMPLEMENTED,
            "KOGWISTAR_DOCUMENT_ROLLBACK_UNSUPPORTED",
            "The configured document store does not support atomic document rollback",
        );
    }

    let security_scope = security_scope_value(&request.principal);
    let namespace = security_scope["storage_namespace"]
        .as_str()
        .unwrap_or("default")
        .to_owned();
    if !principal_strings(&request.principal, "ns")
        .iter()
        .any(|allowed| allowed == "*" || allowed == &namespace)
    {
        return effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_NAMESPACE_FORBIDDEN",
            "Document deletion is outside the principal namespace",
        );
    }
    let scope = GraphScope {
        namespace,
        workspace_id: request
            .principal
            .get("workspace_id")
            .or_else(|| request.principal.get("workspace"))
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned),
        graph_space: request
            .principal
            .get("graph_space")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned),
    };
    let deleted_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
        .to_string();
    let rollback = match store
        .rollback_document(DocumentRollbackRequest {
            scope,
            document_id: document_id.to_owned(),
            operation_id: format!("admin-document-delete:{}", uuid::Uuid::new_v4()),
            deleted_at,
            page_size: 500,
        })
        .await
    {
        Ok(rollback) => rollback,
        Err(error) => {
            return effect_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "KOGWISTAR_DOCUMENT_ROLLBACK_FAILED",
                error.to_string(),
            );
        }
    };
    json_effect(
        StatusCode::OK,
        json!({
            "ok": true,
            "doc_id": document_id,
            "deleted": {
                "nodes": rollback.removed_node_ids.len(),
                "edges": rollback.removed_edge_ids.len(),
            }
        }),
    )
}

fn is_document_projection_route(method: &str, path_and_query: &str) -> bool {
    method == "POST"
        && matches!(
            path_and_query.split('?').next(),
            Some(INTERNAL_DOCUMENT_PROJECTION_ROUTE | PUBLIC_DOCUMENT_UPSERT_ROUTE)
        )
}

fn is_public_graph_upsert_route(method: &str, path_and_query: &str) -> bool {
    method == "POST" && path_and_query.split('?').next() == Some(PUBLIC_GRAPH_UPSERT_ROUTE)
}

fn graph_upsert_commit_error(error: SqliteStoreError) -> ApiEffectResponse {
    match error {
        SqliteStoreError::TransactionAborted(message) => effect_error(
            StatusCode::CONFLICT,
            "KOGWISTAR_GRAPH_UPSERT_CONFLICT",
            message,
        ),
        SqliteStoreError::Io(error) => effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_STORE_ERROR",
            error.to_string(),
        ),
        error => effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_STORE_ERROR",
            error.to_string(),
        ),
    }
}

fn is_public_document_tree_upsert_route(method: &str, path_and_query: &str) -> bool {
    method == "POST" && path_and_query.split('?').next() == Some(PUBLIC_DOCUMENT_TREE_UPSERT_ROUTE)
}

fn document_tree_upsert_graph_request(
    request: &ApiEffectRequest,
) -> Result<(ApiEffectRequest, usize, usize), ApiEffectResponse> {
    let payload: Value = serde_json::from_slice(&request.body).map_err(|error| {
        effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            error.to_string(),
        )
    })?;
    let Some(payload) = payload.as_object() else {
        return Err(effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            "document tree upsert body must be an object",
        ));
    };
    let doc_id = payload.get("doc_id").and_then(Value::as_str);
    if doc_id.is_none_or(|value| value.trim().is_empty()) {
        return Err(effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            "doc_id must be a non-empty string",
        ));
    }
    let nodes = payload
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                "nodes must be an array",
            )
        })?;
    let edges = match payload.get("edges") {
        None => Vec::new(),
        Some(Value::Array(edges)) => edges.clone(),
        Some(_) => {
            return Err(effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                "edges must be an array",
            ));
        }
    };
    if nodes.iter().chain(&edges).any(|entity| !entity.is_object()) {
        return Err(effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            "nodes and edges must contain objects",
        ));
    }
    let node_count = nodes.len();
    let edge_count = edges.len();
    let graph_payload = json!({
        "contract_version": 1,
        "doc_id": doc_id,
        "content": null,
        "doc_type": "text",
        "insertion_method": payload
            .get("insertion_method")
            .cloned()
            .unwrap_or_else(|| json!("document_parser_v1")),
        "nodes": nodes,
        "edges": edges,
    });
    let mut graph_request = request.clone();
    graph_request.path_and_query = PUBLIC_GRAPH_UPSERT_ROUTE.to_owned();
    graph_request.body = serde_json::to_vec(&graph_payload).map_err(|error| {
        effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_REQUEST_ENCODING_FAILED",
            error.to_string(),
        )
    })?;
    Ok((graph_request, node_count, edge_count))
}

fn document_projection_input(
    request: &ApiEffectRequest,
) -> Result<DocumentUpsertV1, ApiEffectResponse> {
    let input: DocumentUpsertV1 = serde_json::from_slice(&request.body).map_err(|error| {
        effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            error.to_string(),
        )
    })?;
    input.validate().map_err(|error| {
        effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            error.to_string(),
        )
    })?;
    Ok(input)
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#document_projection_write; python=kogwistar/server_mcp_with_admin.py#document_upsert; fixture=contracts/golden/document-upsert-http-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/postgres_document_projection.rs#postgres_document_projection_route_persists_reopens_and_retries_when_dsn_available; python_test=tests/server/test_document_api_auth.py#test_document_upsert_keeps_rw_write_path
fn python_repr_string(value: &str) -> String {
    let quote = if value.contains('\'') && !value.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut output = String::with_capacity(value.len() + 2);
    output.push(quote);
    for character in value.chars() {
        match character {
            '\\' => output.push_str("\\\\"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            value if value == quote => {
                output.push('\\');
                output.push(value);
            }
            value if value.is_control() && (value as u32) <= 0xff => {
                output.push_str(&format!("\\x{:02x}", value as u32));
            }
            value if value.is_control() && (value as u32) <= 0xffff => {
                output.push_str(&format!("\\u{:04x}", value as u32));
            }
            value if value.is_control() => {
                output.push_str(&format!("\\U{:08x}", value as u32));
            }
            value => output.push(value),
        }
    }
    output.push(quote);
    output
}

fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(value) => if *value { "True" } else { "False" }.to_owned(),
        Value::Number(value) => value.to_string(),
        Value::String(value) => python_repr_string(value),
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(python_repr)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(key, value)| format!("{}: {}", python_repr_string(key), python_repr(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn python_string_value(value: &Value) -> String {
    match value {
        Value::String(value) => value.clone(),
        Value::Null => "None".to_owned(),
        Value::Bool(value) => if *value { "True" } else { "False" }.to_owned(),
        _ => python_repr(value),
    }
}

#[cfg(test)]
// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#normalize_ocr_document_with_source_map; python=kogwistar/engine_core/models.py#Document.from_ocr; fixture=contracts/golden/document-ocr-source-map-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/document_validation.rs#ocr_source_map_matches_shared_python_source_map_contract; python_test=tests/server/test_document_api_auth.py#test_ocr_document_payload_matches_shared_source_map_contract
fn normalize_ocr_document_with_source_map(
    content: &str,
) -> Result<(String, serde_json::Map<String, Value>), String> {
    normalize_ocr_document_inner(content, true).map(|(document, source_map)| {
        (
            python_repr(&document),
            source_map.expect("source map requested for OCR parity projection"),
        )
    })
}

fn normalize_ocr_document_inner(
    content: &str,
    include_source_map: bool,
) -> Result<(Value, Option<serde_json::Map<String, Value>>), String> {
    let mut document: Value = serde_json::from_str(content).map_err(|error| error.to_string())?;
    let mut source_map = include_source_map.then(serde_json::Map::new);
    let pages = document
        .as_object_mut()
        .and_then(|object| {
            let filename = object.keys().next()?.clone();
            object.get_mut(&filename)?.as_array_mut()
        })
        .ok_or_else(|| {
            "OCR content must be a non-empty object whose first value is a page list".to_owned()
        })?;

    for page in pages {
        let Some(page) = page.as_object_mut() else {
            return Err("OCR page must be an object".to_owned());
        };
        let (Some(page_number), Some(clusters)) = (
            page.get("pdf_page_num").cloned(),
            page.get_mut("OCR_text_clusters"),
        ) else {
            continue;
        };
        let page_number = python_string_value(&page_number);
        let clusters = clusters
            .as_array_mut()
            .ok_or_else(|| "OCR_text_clusters must be a list".to_owned())?;
        for (index, cluster) in clusters.iter_mut().enumerate() {
            let cluster = cluster
                .as_object_mut()
                .ok_or_else(|| "OCR text cluster must be an object".to_owned())?;
            cluster.insert(
                "id".to_owned(),
                Value::String(format!("p{page_number}_c{index}")),
            );
            if let Some(source_map) = &mut source_map {
                source_map.insert(
                    format!("p{page_number}_c{index}"),
                    Value::Object(cluster.clone()),
                );
            }
        }
        let non_text_objects = page
            .get_mut("non_text_objects")
            .ok_or_else(|| "OCR page is missing non_text_objects".to_owned())?
            .as_array_mut()
            .ok_or_else(|| "non_text_objects must be a list".to_owned())?;
        for (index, object) in non_text_objects.iter_mut().enumerate() {
            let object = object
                .as_object_mut()
                .ok_or_else(|| "OCR non-text object must be an object".to_owned())?;
            object.insert(
                "id".to_owned(),
                Value::String(format!("p{page_number}_c{index}")),
            );
            if let Some(source_map) = &mut source_map {
                source_map.insert(
                    format!("p{page_number}_c{index}"),
                    Value::Object(object.clone()),
                );
            }
        }
    }

    Ok((document, source_map))
}

#[cfg(test)]
fn document_upsert_change_payload(input: &DocumentUpsertV1) -> Result<Value, String> {
    Ok(prepare_document_upsert_payload(input)?.change_payload)
}

struct PreparedDocumentUpsertPayload {
    document_type: &'static str,
    stored_content: String,
    change_payload: Value,
}

// PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#prepare_document_upsert_payload; python=kogwistar/engine_core/subsystems/write.py#_entity_payload; fixture=contracts/golden/document-ocr-change-event-payload-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/document_change_events.rs#ocr_change_event_payload_matches_shared_python_model_fixture; python_test=tests/server/test_document_change_event_payload.py#test_ocr_change_event_payload_matches_shared_python_model_fixture
fn prepare_document_upsert_payload(
    input: &DocumentUpsertV1,
) -> Result<PreparedDocumentUpsertPayload, String> {
    let (document_type, content, stored_content, source_map) = match input.doc_type.as_str() {
        "text" => (
            "text",
            Value::String(input.content.clone()),
            input.content.clone(),
            Value::Null,
        ),
        "ocr" => {
            let (document, source_map) = normalize_ocr_document_inner(&input.content, true)?;
            (
                "ocr_document",
                document.clone(),
                python_repr(&document),
                Value::Object(source_map.expect("source map requested for OCR payload")),
            )
        }
        _ => return Err("document type must be text or OCR".to_owned()),
    };
    let mut metadata = input.metadata.clone();
    metadata.insert(
        "insertion_method".to_owned(),
        Value::String(input.insertion_method.clone()),
    );
    let change_payload = json!({
        "id": input.doc_id,
        "content": content,
        "type": document_type,
        "metadata": metadata,
        "domain_id": null,
        "processed": false,
        "embeddings": null,
        "source_map": source_map
    });
    Ok(PreparedDocumentUpsertPayload {
        document_type,
        stored_content,
        change_payload,
    })
}

#[derive(Debug)]
struct PreparedDocumentProjection {
    write: DocumentProjectionUpsert,
    doc_id: String,
    change_payload: Value,
}

fn document_projection_write(
    request: &ApiEffectRequest,
    capabilities: &SharedCapabilityState,
) -> Result<PreparedDocumentProjection, ApiEffectResponse> {
    if !capability_allowed(request, capabilities, "write_graph", &["write_graph"]) {
        return Err(effect_error(
            StatusCode::FORBIDDEN,
            "KOGWISTAR_CAPABILITY_FORBIDDEN",
            "Document projection requires write_graph capability",
        ));
    }
    let input = document_projection_input(request)?;
    let prepared = prepare_document_upsert_payload(&input).map_err(|error| {
        effect_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "KOGWISTAR_DOCUMENT_PROJECTION_FAILED",
            error,
        )
    })?;
    let scope = security_scope_value(&request.principal);
    let mut metadata = input.metadata;
    metadata.insert(
        "doc_type".to_owned(),
        Value::String(prepared.document_type.to_owned()),
    );
    metadata.insert(
        "insertion_method".to_owned(),
        Value::String(input.insertion_method),
    );
    Ok(PreparedDocumentProjection {
        write: DocumentProjectionUpsert {
            scope: GraphScope {
                namespace: scope["storage_namespace"]
                    .as_str()
                    .unwrap_or("docs")
                    .to_owned(),
                workspace_id: scope["workspace"].as_str().map(str::to_owned),
                graph_space: scope["graph_space"].as_str().map(str::to_owned),
            },
            record: GraphRecord {
                id: input.doc_id.clone(),
                document: Some(prepared.stored_content),
                metadata,
                embedding: None,
            },
            embedding_dim: 0,
        },
        doc_id: input.doc_id,
        change_payload: prepared.change_payload,
    })
}

async fn embed_document_projection(
    mut write: DocumentProjectionUpsert,
    provider: Option<&dyn EmbeddingProvider>,
) -> Result<DocumentProjectionUpsert, ()> {
    let Some(provider) = provider else {
        return Err(());
    };
    let profile = provider.profile();
    profile.validate().map_err(|_| ())?;
    let text = write.record.document.as_ref().ok_or(())?.clone();
    let vectors = provider
        .embed(std::slice::from_ref(&text))
        .await
        .map_err(|_| ())?;
    if vectors.len() != 1 || vectors[0].len() != profile.dimension {
        return Err(());
    }
    let vector = vectors[0]
        .iter()
        .map(|value| {
            let value = *value as f32;
            value.is_finite().then_some(value).ok_or(())
        })
        .collect::<Result<Vec<_>, _>>()?;
    write.record.embedding = Some(vector);
    write.embedding_dim = profile.dimension;
    Ok(write)
}

#[cfg(test)]
mod document_embedding_contract_tests {
    use super::embed_document_projection;
    use kogwistar_store::{DocumentProjectionUpsert, GraphRecord};
    use serde_json::Map;

    #[tokio::test]
    async fn document_projection_requires_embedding_provider() {
        let write = DocumentProjectionUpsert {
            scope: Default::default(),
            record: GraphRecord {
                id: "ocr-doc".to_owned(),
                document: Some("normalized OCR text".to_owned()),
                metadata: Map::new(),
                embedding: None,
            },
            embedding_dim: 0,
        };

        assert!(embed_document_projection(write, None).await.is_err());
    }
}

fn graph_upsert_request(
    request: &ApiEffectRequest,
) -> Result<GraphExtractionRequestV1, ApiEffectResponse> {
    let input: GraphExtractionRequestV1 =
        serde_json::from_slice(&request.body).map_err(|error| {
            effect_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                "KOGWISTAR_INVALID_REQUEST",
                error.to_string(),
            )
        })?;
    input.validate().map_err(|error| {
        effect_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "KOGWISTAR_INVALID_REQUEST",
            error.to_string(),
        )
    })?;
    Ok(input)
}

fn graph_upsert_should_write_document(
    inline_content: Option<&str>,
    stored_content: Option<&str>,
) -> bool {
    inline_content.is_some() || stored_content.is_none_or(str::is_empty)
}

fn graph_upsert_endpoint_snapshot_matches(
    actual: &[GraphRecord],
    expected: &[GraphRecord],
) -> bool {
    if actual.len() != expected.len() {
        return false;
    }
    let expected_by_id = expected
        .iter()
        .map(|record| (record.id.as_str(), record))
        .collect::<BTreeMap<_, _>>();
    actual.iter().all(|record| {
        expected_by_id
            .get(record.id.as_str())
            .is_some_and(|expected| {
                record.document == expected.document && record.metadata == expected.metadata
            })
    })
}

#[derive(Clone, Debug, Default)]
pub(crate) struct GraphUpsertExternalEndpoints {
    pub node_ids: std::collections::BTreeSet<String>,
    pub edge_ids: std::collections::BTreeSet<String>,
}

pub(crate) fn graph_upsert_external_endpoints(
    input: &GraphExtractionRequestV1,
) -> Result<GraphUpsertExternalEndpoints, String> {
    let local_node_ids = input
        .nodes
        .iter()
        .flat_map(|node| [node.get("local_id"), node.get("id")])
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect::<std::collections::BTreeSet<_>>();
    let local_edge_ids = input
        .edges
        .iter()
        .flat_map(|edge| [edge.get("local_id"), edge.get("id")])
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect::<std::collections::BTreeSet<_>>();
    let mut external = GraphUpsertExternalEndpoints::default();
    for edge in &input.edges {
        for field in ["source_ids", "target_ids"] {
            let endpoints = edge
                .get(field)
                .and_then(Value::as_array)
                .ok_or_else(|| format!("edge {field} must be an array"))?;
            for endpoint in endpoints {
                let id = endpoint
                    .as_str()
                    .ok_or_else(|| format!("edge {field} entries must be strings"))?;
                if id.is_empty() {
                    return Err(format!("edge {field} endpoint IDs must not be empty"));
                }
                if !local_node_ids.contains(id) && !id.starts_with("nn:") {
                    external.node_ids.insert(id.to_owned());
                }
            }
        }
        for field in ["source_edge_ids", "target_edge_ids"] {
            let Some(endpoints) = edge.get(field).and_then(Value::as_array) else {
                continue;
            };
            for endpoint in endpoints {
                let id = endpoint
                    .as_str()
                    .ok_or_else(|| format!("edge {field} entries must be strings"))?;
                if id.is_empty() {
                    return Err(format!("edge {field} endpoint IDs must not be empty"));
                }
                if !local_edge_ids.contains(id) && !id.starts_with("ne:") {
                    external.edge_ids.insert(id.to_owned());
                }
            }
        }
    }
    Ok(external)
}

fn normalize_extraction_entity(
    raw: &serde_json::Map<String, Value>,
    doc_id: &str,
    insertion_method: &str,
    id: String,
    is_edge: bool,
) -> Result<Value, String> {
    let mut entity = raw.clone();
    entity.remove("local_id");
    entity.remove("references");
    entity.remove("groundings");
    entity.insert("id".to_owned(), Value::String(id));
    entity.insert("doc_id".to_owned(), Value::String(doc_id.to_owned()));
    entity.remove("embedding");
    entity.insert("metadata".to_owned(), Value::Object(serde_json::Map::new()));
    let metadata = entity
        .get_mut("metadata")
        .and_then(Value::as_object_mut)
        .ok_or_else(|| "graph metadata must be an object".to_owned())?;
    metadata
        .entry("lifecycle_status".to_owned())
        .or_insert_with(|| Value::String("active".to_owned()));
    metadata
        .entry("redirect_to_id".to_owned())
        .or_insert(Value::Null);

    let raw_mentions = entity
        .remove("mentions")
        .or_else(|| raw.get("groundings").cloned());
    let mentions = match raw_mentions {
        Some(Value::Array(mentions)) => mentions,
        Some(_) => return Err("mentions must be an array".to_owned()),
        None => raw
            .get("references")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .map(|span| json!({"spans": [span]}))
            .collect(),
    };
    let mentions = mentions
        .into_iter()
        .map(|mention| normalize_extraction_mention(mention, doc_id, insertion_method))
        .collect::<Result<Vec<_>, _>>()?;
    if mentions.is_empty() {
        return Err("graph entities require at least one source mention".to_owned());
    }
    entity.insert("mentions".to_owned(), Value::Array(mentions));
    if is_edge {
        for field in ["source_ids", "target_ids"] {
            if !entity.get(field).is_some_and(Value::is_array) {
                return Err(format!("edge {field} must be an array"));
            }
        }
        for field in ["source_edge_ids", "target_edge_ids"] {
            entity.entry(field.to_owned()).or_insert(Value::Null);
        }
    }
    Ok(Value::Object(entity))
}

fn normalize_extraction_mention(
    mut mention: Value,
    doc_id: &str,
    insertion_method: &str,
) -> Result<Value, String> {
    if mention.get("spans").is_none() && mention.get("start_char").is_some() {
        mention = json!({"spans": [mention]});
    }
    let spans = mention
        .get_mut("spans")
        .and_then(Value::as_array_mut)
        .ok_or_else(|| "each graph mention must contain spans".to_owned())?;
    for (index, span) in spans.iter_mut().enumerate() {
        let object = span
            .as_object_mut()
            .ok_or_else(|| "mention spans must be objects".to_owned())?;
        object
            .entry("doc_id".to_owned())
            .or_insert_with(|| Value::String(doc_id.to_owned()));
        object
            .entry("collection_page_url".to_owned())
            .or_insert_with(|| Value::String(format!("doc://{doc_id}")));
        object
            .entry("document_page_url".to_owned())
            .or_insert_with(|| Value::String(format!("doc://{doc_id}#span-{index}")));
        object
            .entry("insertion_method".to_owned())
            .or_insert_with(|| Value::String(insertion_method.to_owned()));
        object
            .entry("page_number".to_owned())
            .or_insert(Value::from(1));
        object
            .entry("context_before".to_owned())
            .or_insert_with(|| Value::String(String::new()));
        object
            .entry("context_after".to_owned())
            .or_insert_with(|| Value::String(String::new()));
        object.entry("chunk_id".to_owned()).or_insert(Value::Null);
        object
            .entry("source_cluster_id".to_owned())
            .or_insert(Value::Null);
    }
    Ok(mention)
}

fn graph_upsert_mutation_batch(
    input: &GraphExtractionRequestV1,
    source_text: &str,
    security_scope: &Value,
    external_endpoints: &GraphUpsertExternalEndpoints,
    graph_role: &str,
) -> Result<(GraphMutationBatchInput, Vec<String>, Vec<String>), String> {
    use std::collections::BTreeMap;

    input
        .validate_source_spans(&BTreeMap::from([(
            input.doc_id.clone(),
            source_text.to_owned(),
        )]))
        .map_err(|error| error.to_string())?;

    let mut node_ids = BTreeMap::<String, String>::new();
    let mut edge_ids = BTreeMap::<String, String>::new();
    let mut normalized_nodes = Vec::with_capacity(input.nodes.len());
    let mut normalized_edges = Vec::with_capacity(input.edges.len());
    let mut result_nodes = Vec::with_capacity(input.nodes.len());
    let mut result_edges = Vec::with_capacity(input.edges.len());
    let mut edge_ids_in_input = Vec::with_capacity(input.edges.len());
    for raw in &input.nodes {
        let token = raw
            .get("local_id")
            .or_else(|| raw.get("id"))
            .and_then(Value::as_str);
        let id = match token {
            Some(value) if value.starts_with("nn:") => node_ids
                .entry(value.to_owned())
                .or_insert_with(|| uuid::Uuid::new_v4().to_string())
                .clone(),
            Some(value) if !value.is_empty() => value.to_owned(),
            Some(_) => return Err("node id must not be empty".to_owned()),
            None => uuid::Uuid::new_v4().to_string(),
        };
        for alias in [raw.get("local_id"), raw.get("id")].into_iter().flatten() {
            if let Some(alias) = alias.as_str() {
                node_ids.insert(alias.to_owned(), id.clone());
            }
        }
        result_nodes.push(id.clone());
        normalized_nodes.push(normalize_extraction_entity(
            raw,
            &input.doc_id,
            &input.insertion_method,
            id,
            false,
        )?);
    }
    for raw in &input.edges {
        let token = raw
            .get("local_id")
            .or_else(|| raw.get("id"))
            .and_then(Value::as_str);
        let id = match token {
            Some(value) if value.starts_with("ne:") => edge_ids
                .entry(value.to_owned())
                .or_insert_with(|| uuid::Uuid::new_v4().to_string())
                .clone(),
            Some(value) if !value.is_empty() => value.to_owned(),
            Some(_) => return Err("edge id must not be empty".to_owned()),
            None => uuid::Uuid::new_v4().to_string(),
        };
        for alias in [raw.get("local_id"), raw.get("id")].into_iter().flatten() {
            if let Some(alias) = alias.as_str() {
                edge_ids.insert(alias.to_owned(), id.clone());
            }
        }
        edge_ids_in_input.push(id.clone());
        result_edges.push(id.clone());
    }
    let mut pending_edges = Vec::with_capacity(input.edges.len());
    for (index, raw) in input.edges.iter().enumerate() {
        let id = edge_ids_in_input[index].clone();
        let mut entity =
            normalize_extraction_entity(raw, &input.doc_id, &input.insertion_method, id, true)?;
        for field in ["source_ids", "target_ids"] {
            let endpoints = entity[field]
                .as_array_mut()
                .ok_or_else(|| format!("edge {field} must be an array"))?;
            for endpoint in endpoints {
                let token = endpoint
                    .as_str()
                    .ok_or_else(|| format!("edge {field} entries must be strings"))?;
                *endpoint = Value::String(
                    node_ids
                        .get(token)
                        .cloned()
                        .or_else(|| {
                            external_endpoints
                                .node_ids
                                .contains(token)
                                .then(|| token.to_owned())
                        })
                        .ok_or_else(|| {
                            format!("edge endpoint {token:?} is not a node in this request")
                        })?,
                );
            }
        }
        pending_edges.push(entity);
    }
    let mut materialized_edge_ids = BTreeSet::new();
    while !pending_edges.is_empty() {
        let mut progress = false;
        let mut next = Vec::new();
        for mut entity in pending_edges {
            let mut dependencies_ready = true;
            for field in ["source_edge_ids", "target_edge_ids"] {
                if let Some(endpoints) = entity[field].as_array_mut() {
                    for endpoint in endpoints {
                        let token = endpoint
                            .as_str()
                            .ok_or_else(|| format!("edge {field} entries must be strings"))?;
                        let local_edge_id = edge_ids.get(token);
                        let resolved = local_edge_id.map(String::as_str).unwrap_or(token);
                        let resolved_local = local_edge_id.is_some()
                            || edge_ids.values().any(|edge_id| edge_id == token);
                        if !resolved_local && !external_endpoints.edge_ids.contains(token) {
                            return Err(format!(
                                "hyperedge endpoint {token:?} is not an edge in this request"
                            ));
                        }
                        if resolved_local && !materialized_edge_ids.contains(resolved) {
                            dependencies_ready = false;
                        }
                        *endpoint = Value::String(resolved.to_owned());
                    }
                }
            }
            if dependencies_ready {
                materialized_edge_ids.insert(
                    entity["id"]
                        .as_str()
                        .ok_or_else(|| "normalized edge has no id".to_owned())?
                        .to_owned(),
                );
                normalized_edges.push(entity);
                progress = true;
            } else {
                next.push(entity);
            }
        }
        if !progress {
            return Err("hyperedge endpoints contain a cycle or unresolved dependency".to_owned());
        }
        pending_edges = next;
    }

    for payload in normalized_nodes.iter_mut().chain(&mut normalized_edges) {
        payload["metadata"]["engine_type"] = Value::String(graph_role.to_owned());
    }

    let scope = GraphScope {
        namespace: security_scope["storage_namespace"]
            .as_str()
            .unwrap_or("docs")
            .to_owned(),
        workspace_id: security_scope["workspace"].as_str().map(str::to_owned),
        graph_space: security_scope["graph_space"].as_str().map(str::to_owned),
    };
    let mut mutations = Vec::with_capacity(normalized_nodes.len() + normalized_edges.len());
    for (entity_kind, table, model_class, entities) in [
        ("node", "gke_nodes", GraphModelClass::Node, normalized_nodes),
        ("edge", "gke_edges", GraphModelClass::Edge, normalized_edges),
    ] {
        for payload in entities {
            let id = payload["id"]
                .as_str()
                .ok_or_else(|| "normalized graph entity has no id".to_owned())?
                .to_owned();
            let envelope = GraphModelEnvelope::new(model_class, payload.clone());
            envelope
                .decode_persistent_v1()
                .map_err(|error| error.to_string())?;
            let mut document_payload = payload.clone();
            let object = document_payload
                .as_object_mut()
                .ok_or_else(|| "normalized graph entity must be an object".to_owned())?;
            if entity_kind == "node" {
                object.remove("metadata");
                object.remove("embedding");
            } else {
                object.insert("embedding".to_owned(), Value::Null);
            }
            let document =
                serde_json::to_string(&document_payload).map_err(|error| error.to_string())?;
            let mut metadata = payload
                .as_object()
                .and_then(|object| object.get("metadata"))
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            for field in [
                "doc_id",
                "label",
                "type",
                "summary",
                "domain_id",
                "canonical_entity_id",
            ] {
                if let Some(value) = payload.get(field) {
                    metadata.insert(field.to_owned(), value.clone());
                }
            }
            if let Some(properties) = payload.get("properties") {
                metadata.insert(
                    "properties".to_owned(),
                    Value::String(
                        serde_json::to_string(properties).map_err(|error| error.to_string())?,
                    ),
                );
            }
            if let Some(mentions) = payload.get("mentions") {
                metadata.insert(
                    "mentions".to_owned(),
                    Value::String(
                        serde_json::to_string(mentions).map_err(|error| error.to_string())?,
                    ),
                );
            }
            if entity_kind == "edge" {
                for field in ["relation", "source_ids", "target_ids"] {
                    if let Some(value) = payload.get(field) {
                        metadata.insert(
                            field.to_owned(),
                            Value::String(
                                serde_json::to_string(value).map_err(|error| error.to_string())?,
                            ),
                        );
                    }
                }
            }
            metadata.insert(
                "namespace".to_owned(),
                Value::String(scope.namespace.clone()),
            );
            metadata.insert(
                "_class_name".to_owned(),
                Value::String(
                    if entity_kind == "node" {
                        "Node"
                    } else {
                        "Edge"
                    }
                    .to_owned(),
                ),
            );
            let mut record_metadata = serde_json::Map::new();
            for (key, value) in metadata {
                record_metadata.insert(key, value);
            }
            mutations.push(GraphMutationInput {
                scope: kogwistar_contracts::GraphScopeV1 {
                    namespace: scope.namespace.clone(),
                    workspace_id: scope.workspace_id.clone(),
                    graph_space: scope.graph_space.clone(),
                },
                table: table.to_owned(),
                entity_kind: entity_kind.to_owned(),
                event_id: uuid::Uuid::new_v4().to_string(),
                op: "ADD".to_owned(),
                payload: payload.clone(),
                record: kogwistar_contracts::GraphRecordV1 {
                    id,
                    document: Some(document),
                    metadata: record_metadata,
                    embedding: None,
                },
                embedding_dim: 0,
                model_envelope: Some(envelope),
            });
        }
    }
    let mut index_jobs = Vec::with_capacity(mutations.len());
    for mutation in &mutations {
        index_jobs.push(GraphIndexJobInput {
            job_id: uuid::Uuid::new_v4().to_string(),
            namespace: scope.namespace.clone(),
            entity_kind: mutation.entity_kind.clone(),
            entity_id: mutation.record.id.clone(),
            index_kind: "node_embedding".to_owned(),
            op: "UPSERT".to_owned(),
            payload_json: None,
            max_retries: 10,
        });
    }
    let batch = GraphMutationBatchInput {
        contract_version: 1,
        atomic: true,
        mutations,
        index_jobs,
    };
    if !batch.mutations.is_empty() {
        batch.validate().map_err(|error| error.to_string())?;
    }
    Ok((batch, result_nodes, result_edges))
}

fn normalize_graph_role(role: &str) -> Result<String, String> {
    if role.trim().is_empty() {
        return Err("graph role must not be empty".to_owned());
    }
    Ok(kogwistar_contracts::normalize_graph_kind(Some(role)))
}

impl SqliteRunApplicationService {
    async fn sqlite_public_graph_upsert_effect(
        &self,
        request: &ApiEffectRequest,
    ) -> ApiEffectResponse {
        if self.chroma_graph.is_none() {
            return effect_error(
                StatusCode::NOT_IMPLEMENTED,
                "KOGWISTAR_GRAPH_AUTHORITY_UNSUPPORTED",
                "Graph upsert requires SQLite canonical events and a configured Chroma projection",
            );
        }
        if principal_role(&request.principal) != "rw" {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_CAPABILITY_FORBIDDEN",
                "Graph upsert requires rw role",
            );
        }
        let Some(owner_id) = authenticated_run_owner_id(&request.principal) else {
            return effect_error(
                StatusCode::FORBIDDEN,
                "KOGWISTAR_GRAPH_OWNER_REQUIRED",
                "Graph upsert requires an authenticated owner identity",
            );
        };
        let input = match graph_upsert_request(request) {
            Ok(input) => input,
            Err(response) => return response,
        };
        let security_scope = security_scope_value(&request.principal);
        let scope = GraphScope {
            namespace: security_scope["storage_namespace"]
                .as_str()
                .unwrap_or("docs")
                .to_owned(),
            workspace_id: security_scope["workspace"].as_str().map(str::to_owned),
            graph_space: security_scope["graph_space"].as_str().map(str::to_owned),
        };
        let external_endpoints = match graph_upsert_external_endpoints(&input) {
            Ok(endpoints) => endpoints,
            Err(error) => {
                return effect_error(
                    StatusCode::UNPROCESSABLE_ENTITY,
                    "KOGWISTAR_INVALID_REQUEST",
                    error,
                );
            }
        };
        let owner_id = owner_id.to_owned();
        let acl_principal = graph_acl_principal_from_claims(
            &request.principal,
            security_scope["security_scope"].as_str(),
        );
        let acl_security_scope = security_scope["security_scope"].as_str().map(str::to_owned);
        let effect_id = uuid::Uuid::new_v4().to_string();
        let graph_role = self.graph_role.clone();
        let committed = self.store.immediate_transaction(|uow| {
            let existing_document = uow.source_document_projection(&scope, &input.doc_id)?;
            let source_text = input
                .content
                .clone()
                .or_else(|| {
                    existing_document
                        .as_ref()
                        .and_then(|record| record.document.clone())
                })
                .unwrap_or_default();
            let should_write_document = graph_upsert_should_write_document(
                input.content.as_deref(),
                existing_document
                    .as_ref()
                    .and_then(|record| record.document.as_deref()),
            );
            let (batch, node_ids, edge_ids) = graph_upsert_mutation_batch(
                &input,
                &source_text,
                &security_scope,
                &external_endpoints,
                &self.graph_role,
            )
            .map_err(SqliteStoreError::TransactionAborted)?;
            let mutations = graph_mutation_batch_value(batch.clone())
                .map_err(SqliteStoreError::TransactionAborted)?;
            validate_graph_mutation_envelopes(&batch, &mutations)
                .map_err(SqliteStoreError::TransactionAborted)?;
            if mutations
                .iter()
                .any(|mutation| !graph_mutation_scope_allowed(&mutation.scope, &security_scope))
            {
                return Err(SqliteStoreError::TransactionAborted(
                    "graph mutation scope is outside the principal storage scope".to_owned(),
                ));
            }

            if !mutations.is_empty() {
                let references = graph_mutation_references(&mutations);
                let target_nodes = mutations
                    .iter()
                    .filter(|mutation| mutation.entity_kind == "node")
                    .map(|mutation| mutation.record.id.clone())
                    .collect::<BTreeSet<_>>();
                let target_edges = mutations
                    .iter()
                    .filter(|mutation| mutation.entity_kind == "edge")
                    .map(|mutation| mutation.record.id.clone())
                    .collect::<BTreeSet<_>>();
                let mut external_edges = BTreeMap::<String, GraphRecord>::new();
                let mut endpoint_refs = references;
                loop {
                    let pending = endpoint_refs
                        .edge_ids
                        .iter()
                        .filter(|id| {
                            !target_edges.contains(*id) && !external_edges.contains_key(*id)
                        })
                        .cloned()
                        .collect::<Vec<_>>();
                    if pending.is_empty() {
                        break;
                    }
                    if endpoint_refs
                        .node_ids
                        .len()
                        .saturating_add(endpoint_refs.edge_ids.len())
                        > 10_000
                    {
                        return Err(SqliteStoreError::TransactionAborted(
                            "graph endpoint closure exceeds 10000 entities".to_owned(),
                        ));
                    }
                    let records = sqlite_canonical_graph_records(uow, &scope, "edge", &pending)?;
                    if records.len() != pending.len() {
                        return Err(SqliteStoreError::TransactionAborted(
                            "one or more external graph edges are missing from the principal scope"
                                .to_owned(),
                        ));
                    }
                    for record in records {
                        endpoint_refs.node_ids.extend(
                            ["source_ids", "target_ids"]
                                .into_iter()
                                .flat_map(|field| graph_record_string_ids(&record, field)),
                        );
                        endpoint_refs.edge_ids.extend(
                            ["source_edge_ids", "target_edge_ids"]
                                .into_iter()
                                .flat_map(|field| graph_record_string_ids(&record, field)),
                        );
                        external_edges.insert(record.id.clone(), record);
                    }
                }
                endpoint_refs
                    .node_ids
                    .retain(|id| !target_nodes.contains(id));
                endpoint_refs
                    .edge_ids
                    .retain(|id| !target_edges.contains(id));
                if endpoint_refs
                    .node_ids
                    .len()
                    .saturating_add(endpoint_refs.edge_ids.len())
                    > 10_000
                {
                    return Err(SqliteStoreError::TransactionAborted(
                        "graph endpoint closure exceeds 10000 entities".to_owned(),
                    ));
                }
                let mut node_ids_to_check =
                    endpoint_refs.node_ids.iter().cloned().collect::<Vec<_>>();
                node_ids_to_check.extend(target_nodes.iter().cloned());
                node_ids_to_check.sort();
                node_ids_to_check.dedup();
                let mut edge_ids_to_check =
                    endpoint_refs.edge_ids.iter().cloned().collect::<Vec<_>>();
                edge_ids_to_check.extend(target_edges.iter().cloned());
                edge_ids_to_check.sort();
                edge_ids_to_check.dedup();
                let nodes =
                    sqlite_canonical_graph_records(uow, &scope, "node", &node_ids_to_check)?;
                let edges =
                    sqlite_canonical_graph_records(uow, &scope, "edge", &edge_ids_to_check)?;
                if endpoint_refs
                    .node_ids
                    .iter()
                    .any(|id| !nodes.iter().any(|node| &node.id == id))
                    || endpoint_refs
                        .edge_ids
                        .iter()
                        .any(|id| !edges.iter().any(|edge| &edge.id == id))
                {
                    return Err(SqliteStoreError::TransactionAborted(
                        "one or more graph endpoints are missing from the principal scope"
                            .to_owned(),
                    ));
                }
                let existing_ids = nodes
                    .iter()
                    .chain(&edges)
                    .map(|record| record.id.clone())
                    .collect::<Vec<_>>();
                let acl_records =
                    uow.graph_acl_records_for_entities(&scope, "knowledge", &existing_ids)?;
                let mut acl_index = GraphAclIndex::default();
                acl_index.extend_from_records(&acl_records, "knowledge");
                let (visible_nodes, visible_edges) = graph_records_visible_by_acl_with_index(
                    &nodes,
                    &edges,
                    &acl_index,
                    &acl_principal,
                );
                let expected = nodes
                    .iter()
                    .map(|record| ("node", record.id.as_str()))
                    .chain(edges.iter().map(|record| ("edge", record.id.as_str())))
                    .collect::<BTreeSet<_>>();
                let visible = visible_nodes
                    .iter()
                    .map(|record| ("node", record.id.as_str()))
                    .chain(
                        visible_edges
                            .iter()
                            .map(|record| ("edge", record.id.as_str())),
                    )
                    .collect::<BTreeSet<_>>();
                if expected != visible
                    || nodes.iter().any(|record| {
                        target_nodes.contains(&record.id) && wisdom_record_is_tombstoned(record)
                    })
                    || edges.iter().any(|record| {
                        target_edges.contains(&record.id) && wisdom_record_is_tombstoned(record)
                    })
                {
                    return Err(SqliteStoreError::TransactionAborted(
                        "one or more graph endpoints are hidden or tombstoned".to_owned(),
                    ));
                }
                let existing_targets = nodes
                    .iter()
                    .filter(|record| target_nodes.contains(&record.id))
                    .map(|record| ("node".to_owned(), record.id.clone()))
                    .chain(
                        edges
                            .iter()
                            .filter(|record| target_edges.contains(&record.id))
                            .map(|record| ("edge".to_owned(), record.id.clone())),
                    )
                    .collect::<BTreeSet<_>>();
                let new_mutations = mutations
                    .iter()
                    .filter(|mutation| {
                        !existing_targets
                            .contains(&(mutation.entity_kind.clone(), mutation.record.id.clone()))
                    })
                    .cloned()
                    .collect::<Vec<_>>();
                let (acl_mutations, acl_jobs) = derive_default_acl_graph_effects_from_records(
                    &scope,
                    &new_mutations,
                    acl_targets_for_graph_mutations(&new_mutations).0,
                    acl_records,
                    AclDefaultsContext {
                        truth_graph: &graph_role,
                        owner_id: &owner_id,
                        security_scope: acl_security_scope.as_deref(),
                        effect_id: &effect_id,
                    },
                )
                .map_err(SqliteStoreError::TransactionAborted)?;
                let mut all_mutations = mutations;
                all_mutations.extend(acl_mutations);
                if should_write_document {
                    let mut metadata = serde_json::Map::new();
                    metadata.insert("doc_type".to_owned(), json!(input.doc_type));
                    metadata.insert("insertion_method".to_owned(), json!(input.insertion_method));
                    uow.upsert_source_document_projection(DocumentProjectionUpsert {
                        scope: scope.clone(),
                        record: GraphRecord {
                            id: input.doc_id.clone(),
                            document: Some(source_text.clone()),
                            metadata,
                            embedding: None,
                        },
                        embedding_dim: 0,
                    })?;
                }
                // SQLite creates the canonical revision-fenced embedding intent for each
                // graph event itself; the generic PostgreSQL DTO's duplicate intents are
                // not copied into this backend's transaction.
                uow.apply_canonical_graph_mutation_batch(GraphMutationBatch {
                    mutations: all_mutations,
                    index_jobs: acl_jobs,
                })?;
                return Ok((input.doc_id.clone(), node_ids, edge_ids));
            }

            if should_write_document {
                let mut metadata = serde_json::Map::new();
                metadata.insert("doc_type".to_owned(), json!(input.doc_type));
                metadata.insert("insertion_method".to_owned(), json!(input.insertion_method));
                uow.upsert_source_document_projection(DocumentProjectionUpsert {
                    scope: scope.clone(),
                    record: GraphRecord {
                        id: input.doc_id.clone(),
                        document: Some(source_text),
                        metadata,
                        embedding: None,
                    },
                    embedding_dim: 0,
                })?;
            }
            Ok((input.doc_id.clone(), node_ids, edge_ids))
        });
        match committed {
            Ok((document_id, node_ids, edge_ids)) => json_effect(
                StatusCode::OK,
                json!({
                    "document_id": document_id,
                    "node_ids": node_ids,
                    "edge_ids": edge_ids,
                    "nodes_added": node_ids.len(),
                    "edges_added": edge_ids.len(),
                }),
            ),
            Err(error) => graph_upsert_commit_error(error),
        }
    }

    // PYTHON_PARITY_V1: rust=rust/crates/kogwistar-api/src/sections/document_graph.rs#sqlite_public_document_tree_upsert_effect; python=kogwistar/server_mcp_with_admin.py#document_upsert_tree; fixture=contracts/golden/graph-extraction-v1.json; rust_test=rust/crates/kogwistar-api/src/tests/sqlite_wisdom_retrieval.rs#sqlite_chroma_public_graph_upsert_uses_shared_extraction_contract; python_test=tests/server/test_chat_server_api_documents.py#test_document_upsert_tree_accepts_nonempty_shared_graph_extraction
    async fn sqlite_public_document_tree_upsert_effect(
        &self,
        request: &ApiEffectRequest,
    ) -> ApiEffectResponse {
        let (graph_request, inserted_nodes, inserted_edges) =
            match document_tree_upsert_graph_request(request) {
                Ok(parsed) => parsed,
                Err(response) => return response,
            };
        if inserted_nodes == 0 && inserted_edges == 0 {
            let payload: Value =
                serde_json::from_slice(&request.body).expect("validated document tree body");
            let doc_id = payload["doc_id"]
                .as_str()
                .expect("validated document tree doc_id")
                .to_owned();
            return json_effect(
                StatusCode::OK,
                json!({
                    "status": "ok",
                    "inserted_nodes": 0,
                    "inserted_edges": 0,
                    "engine_result": {
                        "document_id": doc_id,
                        "node_ids": [],
                        "edge_ids": [],
                        "nodes_added": 0,
                        "edges_added": 0
                    }
                }),
            );
        }
        let response = self.sqlite_public_graph_upsert_effect(&graph_request).await;
        if !(200..300).contains(&response.status) {
            return response;
        }
        let result: Value = match serde_json::from_slice(&response.body) {
            Ok(result) => result,
            Err(error) => {
                return effect_error(
                    StatusCode::BAD_GATEWAY,
                    "KOGWISTAR_GRAPH_UPSERT_RESPONSE_INVALID",
                    error.to_string(),
                );
            }
        };
        let Some(document_id) = result.get("document_id").and_then(Value::as_str) else {
            return effect_error(
                StatusCode::BAD_GATEWAY,
                "KOGWISTAR_GRAPH_UPSERT_RESPONSE_INVALID",
                "graph upsert response did not include document_id",
            );
        };
        let engine_result = json!({
            "document_id": document_id,
            "node_ids": result.get("node_ids").cloned().unwrap_or_else(|| json!([])),
            "edge_ids": result.get("edge_ids").cloned().unwrap_or_else(|| json!([])),
            "nodes_added": result.get("nodes_added").cloned().unwrap_or_else(|| json!(0)),
            "edges_added": result.get("edges_added").cloned().unwrap_or_else(|| json!(0)),
        });
        json_effect(
            StatusCode::OK,
            json!({
                "status": "ok",
                "inserted_nodes": inserted_nodes,
                "inserted_edges": inserted_edges,
                "engine_result": engine_result,
            }),
        )
    }
}

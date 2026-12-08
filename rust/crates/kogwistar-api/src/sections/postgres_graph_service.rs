fn graph_record_string_ids(record: &GraphRecord, field: &str) -> Vec<String> {
    let document = record
        .document
        .as_deref()
        .and_then(|document| serde_json::from_str::<Value>(document).ok());
    let field_value = record
        .metadata
        .get(field)
        .or_else(|| document.as_ref().and_then(|document| document.get(field)));
    let decoded_field = field_value.and_then(|value| match value {
        Value::String(encoded) => serde_json::from_str::<Value>(encoded).ok(),
        value => Some(value.clone()),
    });
    decoded_field
        .as_ref()
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .collect()
}

fn graph_record_string_id(record: &GraphRecord, field: &str) -> Option<String> {
    let document = record
        .document
        .as_deref()
        .and_then(|document| serde_json::from_str::<Value>(document).ok());
    record
        .metadata
        .get(field)
        .or_else(|| document.as_ref().and_then(|document| document.get(field)))
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
}

fn brute_force_pair_kinds(pair_kind: &str) -> Option<(&'static str, &'static str)> {
    match pair_kind {
        "node_node" => Some(("node", "node")),
        "edge_edge" => Some(("edge", "edge")),
        "node_edge" => Some(("node", "edge")),
        "any_any" => Some(("any", "any")),
        "any_node" => Some(("any", "node")),
        "any_edge" => Some(("any", "edge")),
        "node_any" => Some(("node", "any")),
        "edge_any" => Some(("edge", "any")),
        _ => None,
    }
}

fn brute_force_document_indexes_from_records(
    nodes: &[GraphRecord],
    edges: &[GraphRecord],
) -> (
    BTreeMap<String, BTreeSet<String>>,
    BTreeMap<String, BTreeSet<String>>,
) {
    let mut node_ids_by_doc = BTreeMap::<String, BTreeSet<String>>::new();
    let mut docs_by_node = BTreeMap::<String, BTreeSet<String>>::new();
    for node in nodes {
        let mut doc_ids = graph_record_string_ids(node, "doc_ids")
            .into_iter()
            .collect::<BTreeSet<_>>();
        if let Some(doc_id) = graph_record_string_id(node, "doc_id") {
            doc_ids.insert(doc_id);
        }
        for doc_id in &doc_ids {
            node_ids_by_doc
                .entry(doc_id.clone())
                .or_default()
                .insert(node.id.clone());
        }
        docs_by_node.insert(node.id.clone(), doc_ids);
    }
    let mut edge_ids_by_doc = BTreeMap::<String, BTreeSet<String>>::new();
    for edge in edges {
        let mut doc_ids = BTreeSet::new();
        for endpoint_id in graph_record_string_ids(edge, "source_ids")
            .into_iter()
            .chain(graph_record_string_ids(edge, "target_ids"))
        {
            doc_ids.extend(docs_by_node.get(&endpoint_id).into_iter().flatten().cloned());
        }
        if let Some(doc_id) = graph_record_string_id(edge, "doc_id") {
            doc_ids.insert(doc_id);
        }
        for doc_id in doc_ids {
            edge_ids_by_doc
                .entry(doc_id)
                .or_default()
                .insert(edge.id.clone());
        }
    }
    (node_ids_by_doc, edge_ids_by_doc)
}

fn graph_record_has_document_method(
    record: &GraphRecord,
    doc_id: &str,
    insertion_method: &str,
) -> bool {
    let Some(document) = record
        .document
        .as_deref()
        .and_then(|document| serde_json::from_str::<Value>(document).ok())
    else {
        return false;
    };
    document
        .get("mentions")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|mention| mention.get("spans").and_then(Value::as_array))
        .flatten()
        .any(|span| {
            let span_doc = span
                .get("doc_id")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .or_else(|| {
                    span.get("document_page_url")
                        .and_then(Value::as_str)
                        .and_then(|url| url.split("document/").nth(1))
                        .map(|suffix| {
                            suffix
                                .chars()
                                .take_while(|ch| ch.is_ascii_alphanumeric() || *ch == '-')
                                .collect::<String>()
                        })
                        .filter(|value| !value.is_empty())
                });
            let method = span
                .get("insertion_method")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
                .or_else(|| {
                    span.get("verification")
                        .and_then(|verification| verification.get("method"))
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                })
                .unwrap_or("unknown");
            span_doc.as_deref() == Some(doc_id) && method == insertion_method
        })
}

fn graph_load_persisted_ids_from_records(
    nodes: &[GraphRecord],
    edges: &[GraphRecord],
    input: &LoadPersistedGraphRequest,
) -> (Vec<String>, Vec<String>) {
    if let Some(method) = input.insertion_method.as_deref() {
        let node_ids = nodes
            .iter()
            .filter(|record| {
                !matches!(
                    record.metadata.get("lifecycle_status").and_then(Value::as_str),
                    Some("deleted" | "tombstoned")
                )
            })
            .filter(|record| {
                input
                    .doc_ids
                    .iter()
                    .any(|doc_id| graph_record_has_document_method(record, doc_id, method))
            })
            .map(|record| record.id.clone())
            .collect::<BTreeSet<_>>();
        let edge_ids = edges
            .iter()
            .filter(|record| {
                !matches!(
                    record.metadata.get("lifecycle_status").and_then(Value::as_str),
                    Some("deleted" | "tombstoned")
                )
            })
            .filter(|record| {
                input
                    .doc_ids
                    .iter()
                    .any(|doc_id| graph_record_has_document_method(record, doc_id, method))
            })
            .map(|record| record.id.clone())
            .collect::<BTreeSet<_>>();
        return (node_ids.into_iter().collect(), edge_ids.into_iter().collect());
    }

    let mut docs_by_node = BTreeMap::<String, BTreeSet<String>>::new();
    let mut node_ids = BTreeSet::new();
    for node in nodes {
        if matches!(
            node.metadata.get("lifecycle_status").and_then(Value::as_str),
            Some("deleted" | "tombstoned")
        ) {
            continue;
        }
        let mut doc_ids = graph_record_string_ids(node, "doc_ids")
            .into_iter()
            .collect::<BTreeSet<_>>();
        if let Some(doc_id) = graph_record_string_id(node, "doc_id") {
            doc_ids.insert(doc_id);
        }
        if doc_ids.iter().any(|doc_id| input.doc_ids.contains(doc_id)) {
            node_ids.insert(node.id.clone());
        }
        docs_by_node.insert(node.id.clone(), doc_ids);
    }

    let docs_by_edge = edges
        .iter()
        .filter(|edge| {
            !matches!(
                edge.metadata.get("lifecycle_status").and_then(Value::as_str),
                Some("deleted" | "tombstoned")
            )
        })
        .map(|edge| {
            let mut doc_ids = graph_record_string_ids(edge, "doc_ids")
                .into_iter()
                .collect::<BTreeSet<_>>();
            if let Some(doc_id) = graph_record_string_id(edge, "doc_id") {
                doc_ids.insert(doc_id);
            }
            for endpoint_id in graph_record_string_ids(edge, "source_ids")
                .into_iter()
                .chain(graph_record_string_ids(edge, "target_ids"))
            {
                doc_ids.extend(docs_by_node.get(&endpoint_id).into_iter().flatten().cloned());
            }
            (edge.id.as_str(), doc_ids)
        })
        .collect::<BTreeMap<_, _>>();
    let edge_ids = docs_by_edge
        .into_iter()
        .filter(|(_, doc_ids)| doc_ids.iter().any(|doc_id| input.doc_ids.contains(doc_id)))
        .map(|(edge_id, _)| edge_id.to_owned())
        .collect::<BTreeSet<_>>();
    (node_ids.into_iter().collect(), edge_ids.into_iter().collect())
}

fn brute_force_proposal_pairs(
    doc_ids: &[String],
    node_ids_by_doc: &BTreeMap<String, BTreeSet<String>>,
    edge_ids_by_doc: &BTreeMap<String, BTreeSet<String>>,
    nodes: &BTreeMap<String, GraphRecord>,
    edges: &BTreeMap<String, GraphRecord>,
    input: &ProposeBruteForceRequest,
) -> Result<Vec<Value>, String> {
    const MAX_OUTPUT_PAIRS: usize = 50_000;
    const MAX_PAIR_EVALUATIONS: usize = 1_000_000;
    let (left_selector, right_selector) = brute_force_pair_kinds(&input.pair_kind)
        .ok_or_else(|| format!("unsupported pair_kind {:?}", input.pair_kind))?;
    let where_filter = input.where_filter.as_ref();
    let matching_ids = |records: &BTreeMap<String, GraphRecord>| -> Result<_, String> {
        let mut ids = BTreeSet::new();
        for (id, record) in records {
            let payload = json!({"metadata": record.metadata, "where": where_filter});
            if kogwistar_contracts::metadata_filter_matches_from_str(&payload.to_string())
                .map_err(|error| error.to_string())?
            {
                ids.insert(id.clone());
            }
        }
        Ok(ids)
    };
    let where_node_ids = if where_filter.is_some() {
        matching_ids(nodes)?
    } else {
        BTreeSet::new()
    };
    let where_edge_ids = if where_filter.is_some() {
        matching_ids(edges)?
    } else {
        BTreeSet::new()
    };
    let accepts_where = |id: &str, kind: &str| {
        if where_filter.is_none() {
            return true;
        }
        if kind == "node" {
            where_node_ids.is_empty() || where_node_ids.contains(id)
        } else {
            where_edge_ids.is_empty() || where_edge_ids.contains(id)
        }
    };
    let pool = |doc_id: &str, selector: &str| -> Vec<(String, &'static str)> {
        let mut result = Vec::new();
        if selector == "node" || selector == "any" {
            result.extend(
                node_ids_by_doc
                    .get(doc_id)
                    .into_iter()
                    .flatten()
                    .filter(|id| nodes.contains_key(*id))
                    .map(|id| (id.clone(), "node")),
            );
        }
        if selector == "edge" || selector == "any" {
            result.extend(
                edge_ids_by_doc
                    .get(doc_id)
                    .into_iter()
                    .flatten()
                    .filter(|id| edges.contains_key(*id))
                    .map(|id| (id.clone(), "edge")),
            );
        }
        result
    };
    let per_bucket = input.limit_per_bucket.filter(|limit| *limit > 0);
    let mut seen = BTreeSet::<((String, String), (String, String))>::new();
    let mut pairs = Vec::new();
    let mut pair_evaluations = 0_usize;
    let mut add_bucket = |left_doc: &str, right_doc: &str| -> Result<(), String> {
        let left = pool(left_doc, left_selector);
        let right = pool(right_doc, right_selector);
        let mut bucket_count = 0_usize;
        for (left_index, (left_id, left_kind)) in left.iter().enumerate() {
            for (right_index, (right_id, right_kind)) in right.iter().enumerate() {
                pair_evaluations += 1;
                if pair_evaluations > MAX_PAIR_EVALUATIONS {
                    return Err(format!(
                        "brute-force proposal exceeds the {MAX_PAIR_EVALUATIONS}-candidate evaluation limit"
                    ));
                }
                if left_id == right_id
                    || (left_doc == right_doc
                        && left_selector == right_selector
                        && right_index <= left_index)
                {
                    continue;
                }
                if per_bucket.is_some_and(|limit| bucket_count >= limit as usize) {
                    break;
                }
                bucket_count += 1;
                let key = (
                    (left_kind.to_string(), left_id.clone()),
                    (right_kind.to_string(), right_id.clone()),
                );
                let reverse = (key.1.clone(), key.0.clone());
                if seen.contains(&key) || seen.contains(&reverse) {
                    continue;
                }
                seen.insert(key);
                if accepts_where(left_id, left_kind) && accepts_where(right_id, right_kind) {
                    pairs.push(json!({
                        "left_id": left_id,
                        "left_kind": left_kind,
                        "right_id": right_id,
                        "right_kind": right_kind,
                    }));
                    if pairs.len() > MAX_OUTPUT_PAIRS {
                        return Err(format!(
                            "brute-force proposal exceeds the {MAX_OUTPUT_PAIRS}-pair response limit"
                        ));
                    }
                }
            }
        }
        Ok(())
    };

    if let Some(anchor) = input.anchor_doc_id.as_deref() {
        for doc_id in doc_ids {
            if doc_id == anchor && !input.cross_doc_only {
                add_bucket(anchor, anchor)?;
            } else if doc_id != anchor {
                add_bucket(anchor, doc_id)?;
                if !input.anchor_only && !input.cross_doc_only {
                    add_bucket(doc_id, doc_id)?;
                }
            }
        }
    } else {
        for (index, left_doc) in doc_ids.iter().enumerate() {
            if !input.cross_doc_only {
                add_bucket(left_doc, left_doc)?;
            }
            for right_doc in doc_ids.iter().skip(index + 1) {
                add_bucket(left_doc, right_doc)?;
            }
        }
    }
    Ok(pairs)
}

enum NativeEvidenceRecordError {
    Rejected,
    Unavailable,
}

include!("postgres_graph_service/proposals.rs");
include!("postgres_graph_service/conversation.rs");
include!("postgres_graph_service/graph_queries.rs");
include!("postgres_graph_service/resources_tools.rs");

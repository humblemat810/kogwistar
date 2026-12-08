fn answer_user_prompt(
    question: &str,
    evidence_pack: &Value,
) -> Result<(String, BTreeMap<String, String>), String> {
    let (evidence_text, aliases) = evidence_text_and_aliases(evidence_pack)?;
    let user_prompt = format!(
        concat!(
            "Answer the question using only the supplied evidence for factual claims. ",
            "The reasoning field must be a brief rationale summary, not private chain-of-thought. ",
            "Return the required JSON object. Each citation must reference an exact ",
            "node alias and mention/span index from the evidence.\n\nQuestion:\n",
            "{}\n\nEvidence:\n{}"
        ),
        question, evidence_text
    );
    Ok((user_prompt, aliases))
}

pub fn answer_context_snapshot_batch(
    request: &RuntimeNativeStepRequest,
    model_name: &str,
) -> Result<GraphMutationBatchV2, String> {
    let state = &request.state;
    let string_field = |field: &'static str| {
        state
            .get(field)
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| format!("native answer snapshot requires {field}"))
    };
    let conversation_id = string_field("conversation_id")?;
    if conversation_id != request.conversation_id {
        return Err("native answer snapshot conversation does not match admitted run".to_owned());
    }
    let run_id = state
        .get("run_id")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(&request.run_id);
    let question = string_field("question")?;
    let system_prompt = string_field("system_prompt")?;
    let evidence_pack = state
        .get("_rt")
        .and_then(Value::as_object)
        .and_then(|runtime| runtime.get("evidence_pack"))
        .ok_or_else(|| "native answer snapshot requires materialized evidence".to_owned())?;
    let (messages, _) = answer_prompt_messages(system_prompt, question, evidence_pack)?;
    let used_node_ids = state
        .get("used_node_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| "native answer snapshot requires selected evidence IDs".to_owned())?
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| "native answer snapshot evidence IDs must be strings".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let conversation_context_node_ids = state
        .get("conversation_context_node_ids")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|value| {
            value
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| "native answer context node IDs must be strings".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut dependency_node_ids = Vec::new();
    let mut seen_dependency_node_ids = BTreeSet::new();
    for node_id in conversation_context_node_ids
        .iter()
        .chain(used_node_ids.iter())
    {
        if seen_dependency_node_ids.insert(node_id.as_str()) {
            dependency_node_ids.push(node_id);
        }
    }
    let run_step_seq = state
        .get("run_step_seq")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| u64::try_from(request.step_seq).unwrap_or_default());
    let attempt_seq = state
        .get("attempt_seq")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let tail_turn_index = state
        .get("prev_turn_meta_summary")
        .and_then(|summary| summary.get("tail_turn_index"))
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let evidence_pack_digest = state
        .get("evidence_pack_digest")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let evidence_pack_hash = evidence_pack_digest
        .get("evidence_pack_hash")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let conversation_context_messages = state
        .get("conversation_context_messages")
        .cloned()
        .unwrap_or_else(|| json!([]));
    let conversation_context_node_ids = json!(conversation_context_node_ids);
    let llm_input_payload = json!({"system_prompt": system_prompt, "question": question});
    let extra_hash_payload = json!({
        "question": question,
        "used_node_ids": used_node_ids,
        "evidence_pack_hash": evidence_pack_hash
    });
    let rendered_payload = json!({
        "messages": messages,
        "conversation_context_messages": conversation_context_messages,
        "conversation_context_node_ids": conversation_context_node_ids,
        "llm_input_payload": llm_input_payload,
        "evidence_pack_digest": evidence_pack_digest,
        "extra_hash_payload": extra_hash_payload
    });
    let rendered_context_hash = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&rendered_payload).map_err(|_| {
            "native answer snapshot could not serialize rendered context".to_owned()
        })?)
    );
    let char_count = messages
        .iter()
        .filter_map(|message| message.get("content").and_then(Value::as_str))
        .map(|content| content.chars().count())
        .sum::<usize>();
    let budget_tokens = state
        .get("context_budget_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let snapshot_id = stable_id(
        "conversation.context_snapshot",
        &[
            conversation_id.to_owned(),
            run_id.to_owned(),
            "generate_answer_with_citations".to_owned(),
            run_step_seq.to_string(),
            attempt_seq.to_string(),
        ],
    )
    .to_string();
    let prompt_messages = serde_json::to_string(&messages)
        .map_err(|_| "native answer snapshot could not serialize prompt messages".to_owned())?;
    let conversation_context_messages = serde_json::to_string(&conversation_context_messages)
        .map_err(|_| {
            "native answer snapshot could not serialize conversation context".to_owned()
        })?;
    let conversation_context_node_ids = serde_json::to_string(&conversation_context_node_ids)
        .map_err(|_| {
            "native answer snapshot could not serialize conversation context IDs".to_owned()
        })?;
    let llm_input_payload = serde_json::to_string(&llm_input_payload)
        .map_err(|_| "native answer snapshot could not serialize provider input".to_owned())?;
    let evidence_pack_digest = serde_json::to_string(&evidence_pack_digest)
        .map_err(|_| "native answer snapshot could not serialize evidence digest".to_owned())?;
    let properties = json!({
        "entity_type": "context_snapshot",
        "prompt_messages": prompt_messages,
        "conversation_context_messages": conversation_context_messages,
        "conversation_context_node_ids": conversation_context_node_ids,
        "llm_input_payload": llm_input_payload,
        "evidence_pack_digest": evidence_pack_digest
    });
    let metadata = json!({
        "entity_type": "context_snapshot",
        "level_from_root": 0,
        "in_conversation_chain": false,
        "in_ui_chain": false,
        "run_id": run_id,
        "run_step_seq": run_step_seq,
        "attempt_seq": attempt_seq,
        "stage": "generate_answer_with_citations",
        "model_name": model_name,
        "budget_tokens": budget_tokens,
        "tail_turn_index": tail_turn_index,
        "used_node_ids": used_node_ids,
        "rendered_context_hash": rendered_context_hash,
        "cost.char_count": char_count,
        "cost.token_count": Value::Null
    });
    let scope = state
        .get("_rt_graph_scope")
        .filter(|value| value.is_object())
        .ok_or_else(|| "native answer snapshot trusted graph scope is missing".to_owned())?;
    let graph_scope = json!({
        "storage_namespace": scope.get("storage_namespace").cloned().unwrap_or(Value::Null),
        "workspace": scope.get("workspace").cloned().unwrap_or(Value::Null),
        "graph_space": scope.get("graph_space").cloned().unwrap_or(Value::Null)
    });
    let span = crate::native_answer_persist::span_payload();
    let node_payload = json!({
        "id": snapshot_id,
        "label": "Context Snapshot",
        "type": "entity",
        "summary": "",
        "domain_id": null,
        "canonical_entity_id": null,
        "properties": properties,
        "mentions": [{"spans": [span], "multimodal_spans": []}],
        "embedding": null,
        "doc_id": format!("conv:{conversation_id}"),
        "metadata": metadata,
        "level_from_root": 0,
        "role": "system",
        "turn_index": null,
        "conversation_id": conversation_id,
        "user_id": null
    });
    let node_id = snapshot_id.as_str();
    let node_document = crate::native_answer_persist::model_document_fields(
        &node_payload,
        &["embedding", "metadata"],
    );
    let mut node_metadata = metadata.as_object().cloned().unwrap_or_default();
    node_metadata.insert("_class_name".to_owned(), json!("ConversationNode"));
    let (node_mutation, _) = crate::native_memory_pin::graph_mutation(
        request,
        &graph_scope,
        node_id,
        format!("native-context-snapshot|{run_id}|{run_step_seq}|{attempt_seq}|node"),
        "node",
        "conversation_node",
        node_payload,
        node_document,
        node_metadata,
    )
    .map_err(|_| "native answer snapshot node mutation is invalid".to_owned())?;
    let mut mutations = vec![node_mutation];
    for (ordinal, target_id) in dependency_node_ids.iter().enumerate() {
        let ordinal_text = ordinal.to_string();
        let edge_id = stable_id(
            "conversation.edge",
            &[
                format!("conv:{conversation_id}"),
                "depends_on".to_owned(),
                snapshot_id.clone(),
                target_id.to_string(),
                ordinal_text.clone(),
            ],
        )
        .to_string();
        let edge_payload = json!({
            "id": edge_id,
            "source_ids": [snapshot_id],
                "target_ids": [target_id],
            "relation": "depends_on",
            "label": format!("depends_on:{snapshot_id}->{target_id}"),
            "type": "relationship",
            "summary": format!("Context snapshot {snapshot_id} depends on node {target_id}"),
            "doc_id": format!("conv:{conversation_id}"),
            "mentions": [{"spans": [crate::native_answer_persist::span_payload()], "multimodal_spans": []}],
            "domain_id": null,
            "canonical_entity_id": null,
            "properties": {"entity_type": "conversation_edge", "ordinal": ordinal},
            "embedding": null,
            "metadata": {
                "entity_type": "conversation_edge",
                "ordinal": ordinal,
                "run_id": run_id,
                "run_step_seq": run_step_seq,
                "attempt_seq": attempt_seq,
                "tail_turn_index": tail_turn_index
            },
            "source_edge_ids": [],
            "target_edge_ids": []
        });
        let edge_id = edge_id.as_str();
        let edge_document = crate::native_answer_persist::model_document_fields(&edge_payload, &[]);
        let mut edge_metadata = edge_payload["metadata"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        edge_metadata.insert("_class_name".to_owned(), json!("ConversationEdge"));
        let (edge_mutation, _) = crate::native_memory_pin::graph_mutation(
            request,
            &graph_scope,
            edge_id,
            format!("native-context-snapshot|{run_id}|{run_step_seq}|{attempt_seq}|edge|{ordinal}"),
            "edge",
            "conversation_edge",
            edge_payload,
            edge_document,
            edge_metadata,
        )
        .map_err(|_| "native answer snapshot dependency mutation is invalid".to_owned())?;
        mutations.push(edge_mutation);
    }
    let batch = GraphMutationBatchV2 {
        contract_version: 2,
        atomic: true,
        mutations,
        index_jobs: Vec::new(),
        default_acl: GraphDefaultAclIntentV1 {
            truth_graph: "conversation".to_owned(),
        },
    };
    batch
        .validate()
        .map_err(|_| "native answer snapshot graph batch is invalid".to_owned())?;
    Ok(batch)
}

pub fn selection_context_snapshot_batch(
    request: &RuntimeNativeStepRequest,
) -> Result<GraphMutationBatchV2, String> {
    let state = &request.state;
    let required_string = |field: &'static str| {
        state
            .get(field)
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
            .ok_or_else(|| format!("native selection snapshot requires {field}"))
    };
    let conversation_id = required_string("conversation_id")?;
    if conversation_id != request.conversation_id {
        return Err(
            "native selection snapshot conversation does not match admitted run".to_owned(),
        );
    }
    let run_id = state
        .get("run_id")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .unwrap_or(&request.run_id);
    if run_id != request.run_id {
        return Err("native selection snapshot run does not match admitted run".to_owned());
    }
    let question = required_string("question")?;
    let system_prompt = required_string("system_prompt")?;
    let candidate_ids = state
        .get("candidates")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|candidate| candidate.get("id"))
        .filter(|id| !id.is_null())
        .map(|id| {
            id.as_str()
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| "native selection candidate IDs must be strings".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let context_node_ids = state
        .get("conversation_context_node_ids")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|id| {
            id.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "native selection context node IDs must be strings".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let context_messages = state
        .get("conversation_context_messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let messages = context_messages
        .iter()
        .map(|message| {
            json!({
                "role": message.get("role").and_then(Value::as_str).unwrap_or_default(),
                "content": message.get("content").and_then(Value::as_str).unwrap_or_default()
            })
        })
        .collect::<Vec<_>>();
    let llm_input_payload = json!({
        "system_prompt": system_prompt,
        "question": question,
        "candidate_ids": candidate_ids
    });
    let extra_hash_payload = json!({
        "question": question,
        "candidate_ids": candidate_ids
    });
    let evidence_pack_digest = json!({});
    let rendered_payload = json!({
        "messages": messages,
        "llm_input_payload": llm_input_payload,
        "evidence_pack_digest": evidence_pack_digest,
        "extra_hash_payload": extra_hash_payload
    });
    let rendered_context_hash = format!(
        "{:x}",
        Sha256::digest(serde_json::to_vec(&rendered_payload).map_err(|_| {
            "native selection snapshot could not serialize rendered context".to_owned()
        })?)
    );
    let char_count = messages
        .iter()
        .filter_map(|message| message.get("content").and_then(Value::as_str))
        .map(str::chars)
        .map(Iterator::count)
        .sum::<usize>();
    let run_step_seq = state
        .get("run_step_seq")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| u64::try_from(request.step_seq).unwrap_or_default());
    let attempt_seq = state
        .get("attempt_seq")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let tail_turn_index = state
        .get("prev_turn_meta_summary")
        .and_then(|summary| summary.get("tail_turn_index"))
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let budget_tokens = state
        .get("context_budget_tokens")
        .and_then(Value::as_u64)
        .unwrap_or_default();
    let snapshot_id = stable_id(
        "conversation.context_snapshot",
        &[
            conversation_id.to_owned(),
            run_id.to_owned(),
            "select_used_evidence".to_owned(),
            run_step_seq.to_string(),
            attempt_seq.to_string(),
        ],
    )
    .to_string();
    let properties = json!({
        "entity_type": "context_snapshot",
        "prompt_messages": serde_json::to_string(&messages)
            .map_err(|_| "native selection snapshot could not serialize messages".to_owned())?,
        "conversation_context_messages": serde_json::to_string(&context_messages)
            .map_err(|_| "native selection snapshot could not serialize context messages".to_owned())?,
        "conversation_context_node_ids": serde_json::to_string(&context_node_ids)
            .map_err(|_| "native selection snapshot could not serialize context IDs".to_owned())?,
        "llm_input_payload": serde_json::to_string(&llm_input_payload)
            .map_err(|_| "native selection snapshot could not serialize input payload".to_owned())?,
        "evidence_pack_digest": "{}"
    });
    let metadata = json!({
        "entity_type": "context_snapshot",
        "level_from_root": 0,
        "in_conversation_chain": false,
        "in_ui_chain": false,
        "run_id": run_id,
        "run_step_seq": run_step_seq,
        "attempt_seq": attempt_seq,
        "stage": "select_used_evidence",
        "model_name": "",
        "budget_tokens": budget_tokens,
        "tail_turn_index": tail_turn_index,
        "used_node_ids": context_node_ids,
        "rendered_context_hash": rendered_context_hash,
        "cost.char_count": char_count,
        "cost.token_count": state.get("context_tokens_used").cloned().unwrap_or(Value::Null)
    });
    let trusted_scope = state
        .get("_rt_graph_scope")
        .filter(|value| value.is_object())
        .ok_or_else(|| "native selection snapshot trusted graph scope is missing".to_owned())?;
    let graph_scope = json!({
        "storage_namespace": trusted_scope.get("storage_namespace").cloned().unwrap_or(Value::Null),
        "workspace": trusted_scope.get("workspace").cloned().unwrap_or(Value::Null),
        "graph_space": trusted_scope.get("graph_space").cloned().unwrap_or(Value::Null)
    });
    let node_payload = json!({
        "id": snapshot_id,
        "label": "Context Snapshot",
        "type": "entity",
        "summary": "",
        "domain_id": null,
        "canonical_entity_id": null,
        "properties": properties,
        "mentions": [{"spans": [crate::native_answer_persist::span_payload()], "multimodal_spans": []}],
        "embedding": null,
        "doc_id": format!("conv:{conversation_id}"),
        "metadata": metadata,
        "level_from_root": 0,
        "role": "system",
        "turn_index": null,
        "conversation_id": conversation_id,
        "user_id": null
    });
    let mut node_metadata = metadata.as_object().cloned().unwrap_or_default();
    node_metadata.insert("_class_name".to_owned(), json!("ConversationNode"));
    let (node_mutation, _) = crate::native_memory_pin::graph_mutation(
        request,
        &graph_scope,
        snapshot_id.as_str(),
        format!("native-context-snapshot|{run_id}|{run_step_seq}|{attempt_seq}|node"),
        "node",
        "conversation_node",
        node_payload.clone(),
        crate::native_answer_persist::model_document_fields(
            &node_payload,
            &["embedding", "metadata"],
        ),
        node_metadata,
    )
    .map_err(|_| "native selection snapshot node mutation is invalid".to_owned())?;
    let mut mutations = vec![node_mutation];
    for (ordinal, target_id) in context_node_ids.iter().enumerate() {
        let edge_id = stable_id(
            "conversation.edge",
            &[
                format!("conv:{conversation_id}"),
                "depends_on".to_owned(),
                snapshot_id.clone(),
                target_id.clone(),
                ordinal.to_string(),
            ],
        )
        .to_string();
        let edge_payload = json!({
            "id": edge_id,
            "source_ids": [snapshot_id],
            "target_ids": [target_id],
            "relation": "depends_on",
            "label": format!("depends_on:{snapshot_id}->{target_id}"),
            "type": "relationship",
            "summary": format!("Context snapshot {snapshot_id} depends on node {target_id}"),
            "doc_id": format!("conv:{conversation_id}"),
            "mentions": [{"spans": [crate::native_answer_persist::span_payload()], "multimodal_spans": []}],
            "domain_id": null,
            "canonical_entity_id": null,
            "properties": {"entity_type": "conversation_edge", "ordinal": ordinal},
            "embedding": null,
            "metadata": {
                "entity_type": "conversation_edge",
                "ordinal": ordinal,
                "run_id": run_id,
                "run_step_seq": run_step_seq,
                "attempt_seq": attempt_seq,
                "tail_turn_index": tail_turn_index
            },
            "source_edge_ids": [],
            "target_edge_ids": []
        });
        let mut edge_metadata = edge_payload["metadata"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        edge_metadata.insert("_class_name".to_owned(), json!("ConversationEdge"));
        let (mutation, _) = crate::native_memory_pin::graph_mutation(
            request,
            &graph_scope,
            &edge_id,
            format!("native-context-snapshot|{run_id}|{run_step_seq}|{attempt_seq}|edge|{ordinal}"),
            "edge",
            "conversation_edge",
            edge_payload.clone(),
            crate::native_answer_persist::model_document_fields(&edge_payload, &[]),
            edge_metadata,
        )
        .map_err(|_| "native selection snapshot dependency mutation is invalid".to_owned())?;
        mutations.push(mutation);
    }
    let batch = GraphMutationBatchV2 {
        contract_version: 2,
        atomic: true,
        mutations,
        index_jobs: Vec::new(),
        default_acl: GraphDefaultAclIntentV1 {
            truth_graph: "conversation".to_owned(),
        },
    };
    batch
        .validate()
        .map_err(|_| "native selection snapshot graph batch is invalid".to_owned())?;
    Ok(batch)
}

pub fn selection_snapshot_is_enabled(request: &RuntimeNativeStepRequest) -> bool {
    matches!(
        request.state.get("evidence_selector"),
        None | Some(Value::Null)
    ) || request
        .state
        .get("evidence_selector")
        .and_then(Value::as_str)
        .is_some_and(|selector| selector.is_empty() || selector.eq_ignore_ascii_case("llm"))
}

fn restore_answer_aliases(
    mut answer: AnswerWithCitations,
    aliases: &BTreeMap<String, String>,
    used_node_ids: &[String],
) -> Result<Value, String> {
    let allowed_nodes: BTreeSet<&str> = used_node_ids.iter().map(String::as_str).collect();
    for claim in &mut answer.claims {
        for citation in &mut claim.citations {
            let canonical_id = aliases
                .get(&citation.source_node_id)
                .ok_or_else(|| "answer citation used an unknown node alias".to_owned())?;
            if !allowed_nodes.contains(canonical_id.as_str()) {
                return Err(
                    "answer citation references a node outside selected evidence".to_owned(),
                );
            }
            citation.source_node_id = canonical_id.clone();
        }
    }
    serde_json::to_value(answer).map_err(|_| "could not encode structured answer".to_owned())
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct AnswerWithCitations {
    text: String,
    reasoning: String,
    #[serde(default)]
    claims: Vec<ClaimWithCitations>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct ClaimWithCitations {
    claim: String,
    #[serde(default)]
    citations: Vec<SpanRef>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
struct SpanRef {
    source_node_id: String,
    mention_index: usize,
    span_index: usize,
}

#[derive(Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Deserialize)]
struct ChatMessage {
    content: Option<String>,
}

fn answer_schema() -> Value {
    json!({
        "type": "object",
        "additionalProperties": false,
        "required": ["text", "reasoning", "claims"],
        "properties": {
            "text": {"type": "string"},
            "reasoning": {"type": "string"},
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": false,
                    "required": ["claim", "citations"],
                    "properties": {
                        "claim": {"type": "string"},
                        "citations": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "additionalProperties": false,
                                "required": ["source_node_id", "mention_index", "span_index"],
                                "properties": {
                                    "source_node_id": {"type": "string"},
                                    "mention_index": {"type": "integer", "minimum": 0},
                                    "span_index": {"type": "integer", "minimum": 0}
                                }
                            }
                        }
                    }
                }
            }
        }
    })
}

fn evidence_text_and_aliases(
    evidence_pack: &Value,
) -> Result<(String, BTreeMap<String, String>), String> {
    let nodes = evidence_pack
        .get("nodes")
        .and_then(Value::as_array)
        .ok_or_else(|| "evidence pack must contain nodes".to_owned())?;
    let edges = evidence_pack
        .get("edges")
        .and_then(Value::as_array)
        .ok_or_else(|| "evidence pack must contain edges".to_owned())?;
    let mut node_ids = nodes
        .iter()
        .filter_map(|node| node.get("node_id").and_then(Value::as_str))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    node_ids.sort();
    node_ids.dedup();
    let aliases = node_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (format!("N{}", index + 1), id.clone()))
        .collect::<BTreeMap<_, _>>();
    let id_to_alias = aliases
        .iter()
        .map(|(alias, id)| (id.as_str(), alias.as_str()))
        .collect::<BTreeMap<_, _>>();
    let mut edge_ids = edges
        .iter()
        .filter_map(|edge| edge.get("id").and_then(Value::as_str))
        .map(str::to_owned)
        .collect::<Vec<_>>();
    edge_ids.sort();
    edge_ids.dedup();
    let edge_aliases = edge_ids
        .iter()
        .enumerate()
        .map(|(index, id)| (id.as_str(), format!("E{}", index + 1)))
        .collect::<BTreeMap<_, _>>();

    let mut lines = Vec::new();
    for node in nodes {
        let id = node
            .get("node_id")
            .and_then(Value::as_str)
            .ok_or_else(|| "evidence node is missing node_id".to_owned())?;
        let alias = id_to_alias
            .get(id)
            .ok_or_else(|| "evidence node could not be aliased".to_owned())?;
        let label = node
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or_default();
        lines.push(format!("NODE {alias} | {label}"));
        if let Some(mentions) = node.get("mentions").and_then(Value::as_array) {
            for (mention_index, mention) in mentions.iter().enumerate() {
                if let Some(spans) = mention.get("spans").and_then(Value::as_array) {
                    for (span_index, span) in spans.iter().enumerate() {
                        let excerpt = span
                            .get("excerpt")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .replace('\n', " ");
                        if !excerpt.trim().is_empty() {
                            let excerpt: String = excerpt.chars().take(240).collect();
                            lines.push(format!("  M{mention_index} S{span_index}: {excerpt}"));
                        }
                    }
                }
            }
        }
    }
    for edge in edges {
        let id = edge
            .get("id")
            .and_then(Value::as_str)
            .ok_or_else(|| "evidence edge is missing id".to_owned())?;
        let relation = edge
            .get("relation")
            .and_then(Value::as_str)
            .unwrap_or("related");
        let summary = edge
            .get("summary")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .replace('\n', " ");
        let summary: String = summary.chars().take(240).collect();
        let alias = edge_aliases
            .get(id)
            .ok_or_else(|| "evidence edge could not be aliased".to_owned())?;
        lines.push(format!("EDGE {alias} | {relation}: {summary}"));
    }
    Ok((lines.join("\n"), aliases))
}

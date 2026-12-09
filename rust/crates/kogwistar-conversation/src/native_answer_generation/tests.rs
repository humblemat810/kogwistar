#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_snapshot_is_a_stable_conversation_graph_batch() {
        let mut request = RuntimeNativeStepRequest {
            executor_target: kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_owned(),
            operation: "aa_select_used_evidence".to_owned(),
            op_version: "v1".to_owned(),
            run_id: "run-selection".to_owned(),
            workflow_id: "agentic_answering.v2".to_owned(),
            node_id: "select".to_owned(),
            conversation_id: "conv-selection".to_owned(),
            turn_node_id: None,
            token_id: "token-selection".to_owned(),
            parent_token_id: None,
            step_seq: 3,
            state: serde_json::from_value(json!({
                "run_id": "run-selection",
                "conversation_id": "conv-selection",
                "run_step_seq": 8,
                "attempt_seq": 2,
                "question": "Which graph has the vector index?",
                "system_prompt": "Select relevant evidence",
                "context_budget_tokens": 640,
                "context_tokens_used": 27,
                "prev_turn_meta_summary": {"tail_turn_index": 4},
                "candidates": [
                    {"id": "candidate-canonical-a"},
                    {"id": "candidate-canonical-b"}
                ],
                "conversation_context_messages": [
                    {"role": "user", "content": "Earlier question", "node_id": "turn-1"}
                ],
                "conversation_context_node_ids": ["turn-1", "memory-2", "turn-1"],
                "_rt_graph_scope": {
                    "storage_namespace": "private-ns",
                    "workspace": "workspace-a",
                    "graph_space": "conversation"
                }
            }))
            .unwrap(),
            runtime_routes: Vec::new(),
            ephemeral_context: Default::default(),
        };
        let first = selection_context_snapshot_batch(&request).unwrap();
        let second = selection_context_snapshot_batch(&request).unwrap();
        assert!(first.validate().is_ok());
        assert_eq!(first, second);
        assert_eq!(first.mutations.len(), 4);

        let snapshot = &first.mutations[0].payload;
        assert_eq!(snapshot["metadata"]["entity_type"], "context_snapshot");
        assert_eq!(snapshot["metadata"]["stage"], "select_used_evidence");
        assert_eq!(snapshot["metadata"]["run_step_seq"], 8);
        assert_eq!(snapshot["metadata"]["attempt_seq"], 2);
        assert_eq!(
            snapshot["metadata"]["used_node_ids"],
            json!(["turn-1", "memory-2", "turn-1"])
        );
        let llm_input: Value = serde_json::from_str(
            snapshot["properties"]["llm_input_payload"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            llm_input["candidate_ids"],
            json!(["candidate-canonical-a", "candidate-canonical-b"])
        );
        assert_eq!(first.mutations[1].payload["target_ids"], json!(["turn-1"]));
        assert_eq!(
            first.mutations[2].payload["target_ids"],
            json!(["memory-2"])
        );
        assert_eq!(first.mutations[3].payload["target_ids"], json!(["turn-1"]));
        assert_eq!(first.default_acl.truth_graph, "conversation");

        request
            .state
            .insert("evidence_selector".to_owned(), json!("bm25"));
        assert!(!selection_snapshot_is_enabled(&request));
        request
            .state
            .insert("evidence_selector".to_owned(), json!("LLM"));
        assert!(selection_snapshot_is_enabled(&request));

        request
            .state
            .insert("run_id".to_owned(), json!("different-run"));
        assert!(
            selection_context_snapshot_batch(&request)
                .unwrap_err()
                .contains("run does not match admitted run")
        );
    }

    #[test]
    fn aliases_are_deterministic_and_keep_canonical_ids_out_of_evidence_text() {
        let pack = json!({
            "nodes": [
                {"node_id": "node-z-secret", "label": "Z", "mentions": []},
                {"node_id": "node-a-secret", "label": "A", "mentions": []}
            ],
            "edges": []
        });
        let (first, aliases) = evidence_text_and_aliases(&pack).unwrap();
        let (second, _) = evidence_text_and_aliases(&pack).unwrap();
        assert_eq!(first, second);
        assert!(first.contains("NODE N1 | A"));
        assert!(first.contains("NODE N2 | Z"));
        assert!(!first.contains("node-a-secret"));
        assert_eq!(aliases.get("N1").map(String::as_str), Some("node-a-secret"));
    }

    #[test]
    fn provider_answer_restores_known_alias_and_rejects_unknown_alias() {
        let answer: AnswerWithCitations = serde_json::from_value(json!({
            "text": "Answer",
            "reasoning": "Evidence supports this.",
            "claims": [{"claim": "fact", "citations": [{
                "source_node_id": "N1", "mention_index": 0, "span_index": 0
            }]}]
        }))
        .unwrap();
        let aliases = BTreeMap::from([("N1".to_owned(), "canonical-node".to_owned())]);
        let allowed = vec!["canonical-node".to_owned()];
        let restored = restore_answer_aliases(answer.clone(), &aliases, &allowed).unwrap();
        assert_eq!(
            restored["claims"][0]["citations"][0]["source_node_id"],
            "canonical-node"
        );
        let mut unknown = answer;
        unknown.claims[0].citations[0].source_node_id = "N99".to_owned();
        assert!(restore_answer_aliases(unknown, &aliases, &allowed).is_err());
        let compatible: AnswerWithCitations = serde_json::from_value(json!({
            "text": "x",
            "reasoning": "y",
            "extra": true,
            "claims": [{
                "claim": "fact",
                "claim_extra": "ignored",
                "citations": [{
                    "source_node_id": "canonical-node",
                    "mention_index": 0,
                    "span_index": 0,
                    "citation_extra": "ignored"
                }]
            }]
        }))
        .unwrap();
        assert_eq!(compatible.claims[0].claim, "fact");
        assert_eq!(
            compatible.claims[0].citations[0].source_node_id,
            "canonical-node"
        );
    }

    #[test]
    fn answer_provider_extra_fields_match_python_golden_contract() {
        let fixture: Value = serde_json::from_str(include_str!(
            "../../../../../contracts/golden/answer-provider-extra-fields-v1.json"
        ))
        .unwrap();
        assert_eq!(fixture["contract_version"], 1);

        let answer: AnswerWithCitations = serde_json::from_value(fixture["input"].clone()).unwrap();
        assert_eq!(serde_json::to_value(answer).unwrap(), fixture["expected"]);
    }

    #[test]
    fn configuration_rejects_non_http_endpoint_and_blank_model() {
        assert!(OpenAiCompatibleChatConfig::new("file:///tmp/x", "model", None).is_err());
        assert!(OpenAiCompatibleChatConfig::new("http://localhost:1", " ", None).is_err());
    }

    #[test]
    fn native_answer_snapshot_records_the_exact_aliased_provider_messages() {
        let evidence = json!({
            "nodes": [{
                "node_id": "canonical-node-secret",
                "label": "Label",
                "mentions": [{"spans": [{"excerpt": "Verified evidence text"}]}]
            }],
            "edges": []
        });
        let (messages, _) =
            answer_prompt_messages("system instructions", "question", &evidence).unwrap();
        let request = RuntimeNativeStepRequest {
            executor_target: kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_owned(),
            operation: "aa_generate_answer_with_citations".to_owned(),
            op_version: "v1".to_owned(),
            run_id: "run-snapshot".to_owned(),
            workflow_id: "agentic_answering.v2".to_owned(),
            node_id: "answer".to_owned(),
            conversation_id: "conv-snapshot".to_owned(),
            turn_node_id: None,
            token_id: "token-snapshot".to_owned(),
            parent_token_id: None,
            step_seq: 6,
            state: serde_json::from_value(json!({
                "run_id": "run-snapshot",
                "conversation_id": "conv-snapshot",
                "run_step_seq": 12,
                "attempt_seq": 2,
                "question": "question",
                "system_prompt": "system instructions",
                "used_node_ids": ["canonical-node-secret"],
                "conversation_context_messages": [
                    {"role":"system","content":"context system","source":"system","node_id":null},
                    {"role":"user","content":"prior turn","source":"history_turn","node_id":"prior-turn"}
                ],
                "conversation_context_node_ids": ["prior-turn", "canonical-node-secret"],
                "evidence_pack_digest": {
                    "node_ids": ["canonical-node-secret"],
                    "edge_ids": [],
                    "evidence_pack_hash": "fixture-evidence-hash"
                },
                "_rt_graph_scope": {
                    "storage_namespace": "alpha",
                    "workspace": "workspace-a",
                    "graph_space": "space-a"
                },
                "_rt": {"evidence_pack": evidence}
            }))
            .unwrap(),
            runtime_routes: Vec::new(),
            ephemeral_context: Default::default(),
        };
        let batch = answer_context_snapshot_batch(&request, "fixture-model").unwrap();
        assert!(batch.validate().is_ok());
        assert_eq!(batch.mutations.len(), 3);
        let snapshot = &batch.mutations[0].payload;
        let properties = &snapshot["properties"];
        let saved_messages: Value =
            serde_json::from_str(properties["prompt_messages"].as_str().unwrap()).unwrap();
        assert_eq!(saved_messages, json!(messages));
        let saved_conversation_context: Value = serde_json::from_str(
            properties["conversation_context_messages"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(saved_conversation_context[1]["node_id"], "prior-turn");
        assert_eq!(
            serde_json::from_str::<Value>(
                properties["conversation_context_node_ids"]
                    .as_str()
                    .unwrap()
            )
            .unwrap(),
            json!(["prior-turn", "canonical-node-secret"])
        );
        assert!(
            saved_messages[1]["content"]
                .as_str()
                .unwrap()
                .contains("NODE N1 | Label")
        );
        assert!(
            !saved_messages[1]["content"]
                .as_str()
                .unwrap()
                .contains("canonical-node-secret")
        );
        assert_eq!(batch.mutations[1].payload["relation"], "depends_on");
        assert_eq!(
            batch.mutations[1].payload["target_ids"],
            json!(["prior-turn"])
        );
        assert_eq!(batch.mutations[2].payload["relation"], "depends_on");
        assert_eq!(
            batch.mutations[2].payload["target_ids"],
            json!(["canonical-node-secret"])
        );
        assert_eq!(batch.default_acl.truth_graph, "conversation");
    }

    #[tokio::test]
    #[cfg(feature = "native-provider")]
    async fn provider_uses_json_schema_and_restores_aliases_from_local_http_fixture() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 4096];
            let header_end = loop {
                let count = stream.read(&mut buffer).await.unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&buffer[..count]);
                if let Some(index) = request.windows(4).position(|window| window == b"\r\n\r\n") {
                    break index + 4;
                }
            };
            let headers = String::from_utf8_lossy(&request[..header_end]).to_ascii_lowercase();
            assert!(headers.contains("authorization: bearer fixture-key"));
            let content_length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap();
            while request.len() < header_end + content_length {
                let count = stream.read(&mut buffer).await.unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&buffer[..count]);
            }
            let body: Value =
                serde_json::from_slice(&request[header_end..header_end + content_length]).unwrap();
            assert_eq!(body["response_format"]["type"], "json_schema");
            let prompt = body["messages"][1]["content"].as_str().unwrap();
            assert!(prompt.contains("NODE N1 | Label"));
            assert!(!prompt.contains("canonical-node-secret"));
            let answer = json!({
                "text": "Answer",
                "reasoning": "The span supports it.",
                "claims": [{"claim": "Fact", "citations": [{
                    "source_node_id": "N1", "mention_index": 0, "span_index": 0
                }]}]
            });
            let response = json!({
                "choices": [{"message": {"content": answer.to_string()}}]
            })
            .to_string();
            let wire = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                response.len(),
                response
            );
            stream.write_all(wire.as_bytes()).await.unwrap();
        });
        let provider = OpenAiCompatibleChatConfig::new(
            format!("http://{address}/v1/chat/completions"),
            "fixture-model",
            Some("fixture-key".to_owned()),
        )
        .unwrap();
        let result = provider
            .answer(
                "system",
                "question",
                &json!({
                    "nodes": [{"node_id": "canonical-node-secret", "label": "Label", "mentions": [{"spans": [{"excerpt": "Evidence"}]}]}],
                    "edges": []
                }),
                &["canonical-node-secret".to_owned()],
            )
            .await
            .unwrap();
        assert_eq!(
            result["claims"][0]["citations"][0]["source_node_id"],
            "canonical-node-secret"
        );
        server.await.unwrap();
    }

    #[tokio::test]
    #[cfg(feature = "native-provider")]
    async fn streaming_provider_normalizes_sse_into_the_existing_answer_contract() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 4096];
            let header_end = loop {
                let count = stream.read(&mut buffer).await.unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&buffer[..count]);
                if let Some(index) = request.windows(4).position(|window| window == b"\r\n\r\n") {
                    break index + 4;
                }
            };
            let headers = String::from_utf8_lossy(&request[..header_end]).to_ascii_lowercase();
            let content_length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap();
            while request.len() < header_end + content_length {
                let count = stream.read(&mut buffer).await.unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&buffer[..count]);
            }
            let body: Value =
                serde_json::from_slice(&request[header_end..header_end + content_length]).unwrap();
            assert_eq!(body["stream"], true);
            assert_eq!(body["model"], "fixture-model");
            assert_eq!(body["messages"][0]["role"], "system");
            assert_eq!(body["messages"][0]["content"], "system");
            assert_eq!(body["messages"][1]["role"], "user");
            assert!(
                body["messages"][1]["content"]
                    .as_str()
                    .is_some_and(|input| input.contains("question"))
            );
            assert_eq!(
                body["response_format"]["json_schema"]["name"],
                "AnswerWithCitations"
            );
            assert_eq!(
                body["response_format"]["json_schema"]["schema"]["required"],
                json!(["text", "reasoning", "claims"])
            );
            let answer =
                json!({"text":"streamed answer","reasoning":"brief rationale","claims":[]})
                    .to_string();
            let chunks = [
                json!({"id":"resp-stream","choices":[{"delta":{"content":answer},"finish_reason":null}]}).to_string(),
                json!({"id":"resp-stream","choices":[{"delta":{},"finish_reason":"stop"}]}).to_string(),
            ];
            let mut body = String::new();
            for chunk in chunks {
                body.push_str(&format!("data: {chunk}\r\n\r\n"));
            }
            body.push_str("data: [DONE]\r\n\r\n");
            let wire = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            for chunk in wire.as_bytes().chunks(11) {
                stream.write_all(chunk).await.unwrap();
            }
        });
        let provider = OpenAiCompatibleChatConfig::new(
            format!("http://{address}/v1/chat/completions"),
            "fixture-model",
            None,
        )
        .unwrap()
        .with_streaming(true);
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_by_sink = std::sync::Arc::clone(&observed);
        let result = provider
            .answer_with_event_sink(
                "system",
                "question",
                &json!({"nodes": [], "edges": []}),
                &[],
                move |event| {
                    let observed = std::sync::Arc::clone(&observed_by_sink);
                    async move {
                        if let Some(summary) = semantic_event_trace_summary(&event) {
                            observed.lock().unwrap().push(summary);
                        }
                        Ok(())
                    }
                },
            )
            .await
            .unwrap();
        assert_eq!(result.0["text"], "streamed answer");
        {
            let observed = observed.lock().unwrap();
            assert!(observed.iter().any(|event| {
                event["kind"] == "field_completed" && event["details"]["field_name"] == "text"
            }));
            assert!(
                observed
                    .iter()
                    .any(|event| event["kind"] == "response_completed")
            );
            let encoded = serde_json::to_string(&*observed).unwrap();
            assert!(!encoded.contains("streamed answer"));
            assert!(!encoded.contains("brief rationale"));
            assert!(!encoded.contains("text_delta"));
        }
        server.await.unwrap();
    }

    #[tokio::test]
    #[cfg(feature = "native-provider")]
    async fn streaming_provider_accepts_shared_generic_request_and_emits_typed_events() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut buffer = [0_u8; 4096];
            let header_end = loop {
                let count = stream.read(&mut buffer).await.unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&buffer[..count]);
                if let Some(index) = request.windows(4).position(|window| window == b"\r\n\r\n") {
                    break index + 4;
                }
            };
            let headers = String::from_utf8_lossy(&request[..header_end]).to_ascii_lowercase();
            let content_length = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length: "))
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap();
            while request.len() < header_end + content_length {
                let count = stream.read(&mut buffer).await.unwrap();
                assert_ne!(count, 0);
                request.extend_from_slice(&buffer[..count]);
            }
            let body: Value =
                serde_json::from_slice(&request[header_end..header_end + content_length]).unwrap();
            assert_eq!(body["model"], "fixture-model");
            assert_eq!(body["stream"], true);
            assert_eq!(body["messages"][0]["content"], "instructions");
            assert_eq!(body["messages"][1]["content"], "input text");
            assert_eq!(
                body["response_format"]["json_schema"]["schema"]["required"],
                json!(["answer"])
            );
            assert_eq!(body["tools"][0]["function"]["name"], "lookup");

            let chunks = [
                json!({"id":"generic-response","choices":[{"delta":{"content":"{\"answer\":\"ready\"}"},"finish_reason":null}]}).to_string(),
                json!({"id":"generic-response","choices":[{"delta":{},"finish_reason":"stop"}]}).to_string(),
            ];
            let mut body = String::new();
            for chunk in chunks {
                body.push_str(&format!("data: {chunk}\r\n\r\n"));
            }
            body.push_str("data: [DONE]\r\n\r\n");
            let wire = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            for chunk in wire.as_bytes().chunks(13) {
                stream.write_all(chunk).await.unwrap();
            }
        });
        let provider = OpenAiCompatibleChatConfig::new(
            format!("http://{address}/v1/chat/completions"),
            "fixture-model",
            None,
        )
        .unwrap()
        .with_streaming(true);
        let request = ProviderRequestV1 {
            contract_version: PROVIDER_REQUEST_CONTRACT_VERSION.to_owned(),
            model: "fixture-model".to_owned(),
            instructions: "instructions".to_owned(),
            input: "input text".to_owned(),
            response_schema: Some(BTreeMap::from([
                ("type".to_owned(), json!("object")),
                ("required".to_owned(), json!(["answer"])),
            ])),
            tools: vec![BTreeMap::from([(
                "function".to_owned(),
                json!({"name":"lookup","parameters":{"type":"object"}}),
            )])],
            previous_response_id: None,
            max_output_tokens: Some(serde_json::Number::from(128)),
        };
        let mut observed = Vec::new();
        let events = provider
            .stream_request_events(&request, |event| {
                observed.push(event);
                async { Ok(()) }
            })
            .await
            .unwrap();
        assert_eq!(events, observed);
        assert!(events.iter().any(|event| matches!(
            event,
            ProviderEventV1::FieldCompleted { field_name, value, .. }
                if field_name == "answer" && value == &json!("ready")
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            ProviderEventV1::ResponseCompleted { structured_output: Some(output), .. }
                if output.get("answer") == Some(&json!("ready"))
        )));
        server.await.unwrap();
    }

    #[tokio::test]
    #[cfg(feature = "native-provider")]
    async fn generic_streaming_provider_rejects_unpinned_model_and_non_streaming_mode() {
        let provider = OpenAiCompatibleChatConfig::new(
            "http://127.0.0.1:1/v1/chat/completions",
            "configured-model",
            None,
        )
        .unwrap();
        let request = ProviderRequestV1 {
            contract_version: PROVIDER_REQUEST_CONTRACT_VERSION.to_owned(),
            model: "other-model".to_owned(),
            instructions: String::new(),
            input: "input".to_owned(),
            response_schema: None,
            tools: Vec::new(),
            previous_response_id: None,
            max_output_tokens: None,
        };
        assert!(
            provider
                .stream_request_events(&request, |_| async { Ok(()) })
                .await
                .unwrap_err()
                .contains("streaming mode")
        );
        assert!(
            provider
                .with_streaming(true)
                .stream_request_events(&request, |_| async { Ok(()) })
                .await
                .unwrap_err()
                .contains("does not match configured model")
        );
    }

    #[tokio::test]
    #[cfg(feature = "native-provider")]
    async fn streaming_provider_rejects_length_terminated_structured_output_and_retries() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for attempt in 0..3 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let mut buffer = [0_u8; 4096];
                let header_end = loop {
                    let count = stream.read(&mut buffer).await.unwrap();
                    assert_ne!(count, 0);
                    request.extend_from_slice(&buffer[..count]);
                    if let Some(index) = request.windows(4).position(|window| window == b"\r\n\r\n")
                    {
                        break index + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&request[..header_end]).to_ascii_lowercase();
                let content_length = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap();
                while request.len() < header_end + content_length {
                    let count = stream.read(&mut buffer).await.unwrap();
                    assert_ne!(count, 0);
                    request.extend_from_slice(&buffer[..count]);
                }
                let request_body: Value =
                    serde_json::from_slice(&request[header_end..header_end + content_length])
                        .unwrap();
                assert_eq!(request_body["stream"], true);

                let answer = json!({
                    "text":"must not be accepted",
                    "reasoning":"truncated rationale",
                    "claims":[]
                })
                .to_string();
                let frame = format!(
                    "data: {}\r\n\r\n",
                    json!({
                        "id":format!("resp-truncated-{attempt}"),
                        "choices":[{
                            "delta":{"content":answer},
                            "finish_reason":"length"
                        }]
                    })
                );
                let wire = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    frame.len(),
                    frame
                );
                stream.write_all(wire.as_bytes()).await.unwrap();
            }
        });
        let provider = OpenAiCompatibleChatConfig::new(
            format!("http://{address}/v1/chat/completions"),
            "fixture-model",
            None,
        )
        .unwrap()
        .with_streaming(true);
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_by_sink = std::sync::Arc::clone(&observed);
        let result = provider
            .answer_with_event_sink(
                "system",
                "question",
                &json!({"nodes": [], "edges": []}),
                &[],
                move |event| {
                    let observed = std::sync::Arc::clone(&observed_by_sink);
                    async move {
                        if let Some(summary) = semantic_event_trace_summary(&event) {
                            observed.lock().unwrap().push(summary);
                        }
                        Ok(())
                    }
                },
            )
            .await;
        assert!(
            result.is_err(),
            "length-terminated structured JSON is not a successful answer"
        );
        {
            let observed = observed.lock().unwrap();
            let failures = observed
                .iter()
                .filter(|event| event["kind"] == "response_failed")
                .collect::<Vec<_>>();
            assert_eq!(failures.len(), 3, "each bounded retry reports its failure");
            assert!(
                failures
                    .iter()
                    .all(|event| { event["details"]["error_code"] == "provider_output_truncated" })
            );
            assert!(
                observed
                    .iter()
                    .all(|event| event["kind"] != "response_completed")
            );
            let serialized = serde_json::to_string(&*observed).unwrap();
            assert!(!serialized.contains("must not be accepted"));
            assert!(!serialized.contains("truncated rationale"));
        }
        server.await.unwrap();
    }

    #[tokio::test]
    #[cfg(feature = "native-provider")]
    async fn streaming_provider_records_transport_failure_after_truncated_body() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for attempt in 0..1 {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let mut buffer = [0_u8; 4096];
                let header_end = loop {
                    let count = stream.read(&mut buffer).await.unwrap();
                    assert_ne!(count, 0);
                    request.extend_from_slice(&buffer[..count]);
                    if let Some(index) = request.windows(4).position(|window| window == b"\r\n\r\n")
                    {
                        break index + 4;
                    }
                };
                let headers = String::from_utf8_lossy(&request[..header_end]).to_ascii_lowercase();
                let content_length = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap();
                while request.len() < header_end + content_length {
                    let count = stream.read(&mut buffer).await.unwrap();
                    assert_ne!(count, 0);
                    request.extend_from_slice(&buffer[..count]);
                }

                let answer = json!({
                    "text":"transient answer must not persist",
                    "reasoning":"transient rationale",
                    "claims":[]
                })
                .to_string();
                let frame = format!(
                    "data: {}\r\n\r\n",
                    json!({
                        "id":format!("resp-transport-{attempt}"),
                        "choices":[{"delta":{"content":answer},"finish_reason":null}]
                    })
                );
                let declared_length = frame.len() + 128;
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {declared_length}\r\nconnection: close\r\n\r\n"
                );
                stream.write_all(head.as_bytes()).await.unwrap();
                stream.write_all(frame.as_bytes()).await.unwrap();
                stream.shutdown().await.unwrap();
            }
        });
        let provider = OpenAiCompatibleChatConfig::new(
            format!("http://{address}/v1/chat/completions"),
            "fixture-model",
            None,
        )
        .unwrap()
        .with_streaming(true);
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_by_sink = std::sync::Arc::clone(&observed);
        let result = provider
            .answer_with_event_sink(
                "system",
                "question",
                &json!({"nodes": [], "edges": []}),
                &[],
                move |event| {
                    let observed = std::sync::Arc::clone(&observed_by_sink);
                    async move {
                        if let Some(summary) = semantic_event_trace_summary(&event) {
                            observed.lock().unwrap().push(summary);
                        }
                        Ok(())
                    }
                },
            )
            .await;
        assert!(
            result.is_err(),
            "a truncated HTTP body is not a valid answer"
        );
        {
            let observed = observed.lock().unwrap();
            let failures = observed
                .iter()
                .filter(|event| event["kind"] == "response_failed")
                .collect::<Vec<_>>();
            assert_eq!(
                failures.len(),
                1,
                "the failed provider call is reported once"
            );
            assert!(failures.iter().all(|event| {
                event["details"]["error_code"] == "provider_stream_transport_error"
            }));
            assert!(
                observed
                    .iter()
                    .all(|event| event["kind"] != "response_completed")
            );
            let serialized = serde_json::to_string(&*observed).unwrap();
            assert!(!serialized.contains("transient answer must not persist"));
            assert!(!serialized.contains("transient rationale"));
        }
        server.await.unwrap();
    }

    #[test]
    fn provider_trace_summaries_exclude_text_and_arguments() {
        let events = vec![
            serde_json::from_value(json!({
                "kind": "text_delta",
                "delta": "private answer text"
            }))
            .unwrap(),
            serde_json::from_value(json!({
                "kind": "tool_call_completed",
                "call_id": "call-1",
                "name": "search",
                "arguments": {"query": "private query"}
            }))
            .unwrap(),
        ];
        let summaries = semantic_event_trace_summaries(&events);
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0]["kind"], "tool_call_completed");
        assert_eq!(summaries[0]["details"]["name"], "search");
        let serialized = serde_json::to_string(&summaries).unwrap();
        assert!(!serialized.contains("private"));
        assert!(!serialized.contains("arguments"));
    }

    #[test]
    fn native_answer_operation_rejects_citations_outside_selected_evidence() {
        let mut registry = NativeOperationRegistry::default();
        register(&mut registry).unwrap();
        let mut request = RuntimeNativeStepRequest {
            executor_target: kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_owned(),
            operation: "aa_generate_answer_with_citations".to_owned(),
            op_version: "v1".to_owned(),
            run_id: "run-1".to_owned(),
            workflow_id: "agentic_answering.v2".to_owned(),
            node_id: "answer".to_owned(),
            conversation_id: "conv-1".to_owned(),
            turn_node_id: None,
            token_id: "token-1".to_owned(),
            parent_token_id: None,
            step_seq: 1,
            state: serde_json::from_value(json!({
                "used_node_ids": ["allowed-node"],
                "_rt": {"evidence_pack": {"nodes": [{"node_id": "allowed-node"}]}}
            }))
            .unwrap(),
            runtime_routes: Vec::new(),
            ephemeral_context: serde_json::from_value(json!({
                "provider_model": "fixture-model",
                "provider_answer": {
                    "text": "Answer", "reasoning": "Reasoning", "claims": [{
                        "claim": "Fact", "citations": [{
                            "source_node_id": "other-node", "mention_index": 0, "span_index": 0
                        }]
                    }]
                }
            }))
            .unwrap(),
        };
        assert!(kogwistar_runtime::execute_native_step_with_registry(&request, &registry).is_err());
        request.ephemeral_context.insert(
            "provider_answer".to_owned(),
            json!({
                "text": "Answer", "reasoning": "Reasoning", "claims": [{
                    "claim": "Fact", "citations": [{
                        "source_node_id": "allowed-node", "mention_index": 0, "span_index": 0
                    }]
                }]
            }),
        );
        let success =
            kogwistar_runtime::execute_native_step_with_registry(&request, &registry).unwrap();
        assert_eq!(
            success.result.unwrap()["final_state"]["answer"]["text"],
            "Answer"
        );
    }

    #[test]
    fn native_citation_repair_revalidates_repaired_span_coordinates() {
        let mut registry = NativeOperationRegistry::default();
        register(&mut registry).unwrap();
        let mut request = RuntimeNativeStepRequest {
            executor_target: kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_owned(),
            operation: "aa_validate_or_repair_citations".to_owned(),
            op_version: "v1".to_owned(),
            run_id: "run-1".to_owned(),
            workflow_id: "agentic_answering.v2".to_owned(),
            node_id: "repair".to_owned(),
            conversation_id: "conv-1".to_owned(),
            turn_node_id: None,
            token_id: "token-1".to_owned(),
            parent_token_id: None,
            step_seq: 1,
            state: serde_json::from_value(json!({
                "used_node_ids": ["allowed-node"],
                "answer": {
                    "text": "Answer", "reasoning": "", "claims": [{
                        "claim": "Fact", "citations": [{
                            "source_node_id": "allowed-node", "mention_index": 8, "span_index": 0
                        }]
                    }]
                },
                "_rt": {"evidence_pack": {"nodes": [{
                    "node_id": "allowed-node",
                    "mentions": [{"spans": [{"excerpt": "Grounded"}]}]
                }]}}
            }))
            .unwrap(),
            runtime_routes: Vec::new(),
            ephemeral_context: serde_json::from_value(json!({
                "repaired_answer": {
                    "text": "Answer", "reasoning": "", "claims": [{
                        "claim": "Fact", "citations": [{
                            "source_node_id": "allowed-node", "mention_index": 4, "span_index": 0
                        }]
                    }]
                }
            }))
            .unwrap(),
        };
        let rejected =
            kogwistar_runtime::execute_native_step_with_registry(&request, &registry).unwrap();
        let rejected_answer = &rejected.result.unwrap()["final_state"]["answer"];
        assert_eq!(rejected_answer["text"], "Answer");
        assert_eq!(rejected_answer["claims"][0]["citations"], json!([]));
        assert!(
            rejected_answer["reasoning"]
                .as_str()
                .unwrap()
                .contains("citation_repair_failed")
        );

        request.ephemeral_context.insert(
            "repaired_answer".to_owned(),
            json!({
                "text": "Answer", "reasoning": "", "claims": [{
                    "claim": "Fact", "citations": [{
                        "source_node_id": "allowed-node", "mention_index": 0, "span_index": 0
                    }]
                }]
            }),
        );
        let accepted =
            kogwistar_runtime::execute_native_step_with_registry(&request, &registry).unwrap();
        assert_eq!(
            accepted.result.unwrap()["final_state"]["answer"]["claims"][0]["citations"][0]["source_node_id"],
            "allowed-node"
        );
    }
}

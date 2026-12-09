#[cfg(test)]
mod provider_event_trace_tests {
    use super::*;

    #[test]
    fn native_worker_result_carries_content_free_provider_event_trace() {
        let mut request = kogwistar_runtime::RuntimeNativeStepRequest {
            executor_target: kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_owned(),
            operation: "noop".to_owned(),
            op_version: "v1".to_owned(),
            run_id: "run-event-trace".to_owned(),
            workflow_id: "workflow-event-trace".to_owned(),
            node_id: "answer".to_owned(),
            conversation_id: "conversation-event-trace".to_owned(),
            turn_node_id: Some("turn-1".to_owned()),
            token_id: "token-1".to_owned(),
            parent_token_id: None,
            step_seq: 3,
            state: Map::new(),
            runtime_routes: Vec::new(),
            ephemeral_context: Map::new(),
        };
        request.ephemeral_context.insert(
            "_provider_event_trace_summaries".to_owned(),
            json!([{
                "kind": "response_completed",
                "response_id": "resp-1",
                "provider_event_id": "resp-1:2",
                "provider_sequence": 2,
                "details": {"input_tokens": 8, "output_tokens": 13}
            }]),
        );
        let result = native_result_from_request(
            RecordedWorkerHandoff {
                message_id: "lane-1".to_owned(),
                claimed_by: "rust-native-worker".to_owned(),
                run_id: "run-event-trace".to_owned(),
                step_id: "answer".to_owned(),
                correlation_id: "run-event-trace".to_owned(),
            },
            request,
            &kogwistar_runtime::NativeOperationRegistry::default(),
        )
        .unwrap();
        let effect = result.effect.unwrap();
        let provider_trace = effect
            .trace_events
            .iter()
            .find(|trace| trace["event"] == "provider.semantic_event.observed")
            .unwrap();
        assert_eq!(provider_trace["run_id"], "run-event-trace");
        assert_eq!(
            provider_trace["executor_target"],
            kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET
        );
        assert_eq!(
            provider_trace["provider_id"],
            "openai_compatible_chat_completions"
        );
        assert_eq!(provider_trace["step_seq"], 3);
        assert_eq!(
            provider_trace["provider_event"]["kind"],
            "response_completed"
        );
    }

    #[test]
    fn native_effect_acknowledgement_reaches_authoritative_worker_result() {
        let mut fixture: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../contracts/golden/agent-durable-provider-event-v1.json"
        )))
        .unwrap();
        let event = fixture["envelope"].take();
        let event_id = event["event_id"].as_str().unwrap().to_owned();
        let claim = json!({
            "message_id": format!("msg:{event_id}"),
            "claimed_by": "event-worker#attempt-1",
            "event_id": event_id,
        });
        let mut request = kogwistar_runtime::RuntimeNativeStepRequest {
            executor_target: kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET.to_owned(),
            operation: "agent.event.receive".to_owned(),
            op_version: "v1".to_owned(),
            run_id: "run-fixture-001".to_owned(),
            workflow_id: "workflow".to_owned(),
            node_id: "receive-event".to_owned(),
            conversation_id: "conversation-fixture-001".to_owned(),
            turn_node_id: None,
            token_id: "token".to_owned(),
            parent_token_id: None,
            step_seq: 4,
            state: Map::new(),
            runtime_routes: Vec::new(),
            ephemeral_context: Map::new(),
        };
        request
            .ephemeral_context
            .insert("authorized_provider_event".to_owned(), event.clone());
        request
            .ephemeral_context
            .insert("authorized_provider_event_claim".to_owned(), claim.clone());
        let registry = kogwistar_runtime::NativeOperationRegistry::default();
        let received =
            kogwistar_runtime::execute_native_step_with_registry(&request, &registry).unwrap();
        request.operation = "agent.event.ack".to_owned();
        request.node_id = "ack-event".to_owned();
        request.state = kogwistar_contracts::apply_state_update_pairs(
            Value::Object(Map::new()),
            received.state_update.iter().map(|update| match update {
                kogwistar_runtime::RecordedStateUpdate::Pair((mode, payload)) => {
                    (mode.as_str(), payload)
                }
                kogwistar_runtime::RecordedStateUpdate::Object { mode, payload } => {
                    (mode.as_str(), payload)
                }
            }),
        )
        .unwrap()
        .as_object()
        .unwrap()
        .clone();
        request.ephemeral_context.clear();
        let result = native_result_from_request(
            RecordedWorkerHandoff {
                message_id: "worker-lane".to_owned(),
                claimed_by: "rust-native-worker#attempt-1".to_owned(),
                run_id: "run-fixture-001".to_owned(),
                step_id: "ack-event".to_owned(),
                correlation_id: "run-fixture-001".to_owned(),
            },
            request,
            &registry,
        )
        .unwrap();

        assert_eq!(
            result.effect.unwrap().provider_event_acknowledgements,
            vec![kogwistar_runtime::ProviderEventAcknowledgementV1 {
                message_id: format!("msg:{event_id}"),
                claimed_by: "event-worker#attempt-1".to_owned(),
                event_id,
            }]
        );
    }
}

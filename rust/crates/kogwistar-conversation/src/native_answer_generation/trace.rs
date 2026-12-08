fn semantic_event_trace_summaries(events: &[ProviderEventV1]) -> Vec<Value> {
    events
        .iter()
        .filter_map(semantic_event_trace_summary)
        .collect()
}

pub fn semantic_event_trace_summary(event: &ProviderEventV1) -> Option<Value> {
    let (kind, response_id, event_id, sequence, details) = match event {
        ProviderEventV1::ResponseStarted {
            response_id,
            provider_event_id,
            provider_sequence,
            ..
        } => (
            "response_started",
            response_id,
            provider_event_id,
            provider_sequence,
            None,
        ),
        ProviderEventV1::FieldCompleted {
            response_id,
            provider_event_id,
            provider_sequence,
            field_name,
            ..
        } => (
            "field_completed",
            response_id,
            provider_event_id,
            provider_sequence,
            Some(json!({"field_name": field_name})),
        ),
        ProviderEventV1::ReasoningSummary {
            response_id,
            provider_event_id,
            provider_sequence,
            ..
        } => (
            "reasoning_summary",
            response_id,
            provider_event_id,
            provider_sequence,
            None,
        ),
        ProviderEventV1::ToolCallCompleted {
            response_id,
            provider_event_id,
            provider_sequence,
            call_id,
            name,
            ..
        } => (
            "tool_call_completed",
            response_id,
            provider_event_id,
            provider_sequence,
            Some(json!({"call_id": call_id, "name": name})),
        ),
        ProviderEventV1::ResponseCompleted {
            response_id,
            provider_event_id,
            provider_sequence,
            input_tokens,
            output_tokens,
            has_tool_calls,
            ..
        } => (
            "response_completed",
            response_id,
            provider_event_id,
            provider_sequence,
            Some(
                json!({"input_tokens": input_tokens, "output_tokens": output_tokens, "has_tool_calls": has_tool_calls}),
            ),
        ),
        ProviderEventV1::ResponseFailed {
            response_id,
            provider_event_id,
            provider_sequence,
            error_code,
            retryable,
            ..
        } => (
            "response_failed",
            response_id,
            provider_event_id,
            provider_sequence,
            Some(json!({"error_code": error_code, "retryable": retryable})),
        ),
        ProviderEventV1::TextDelta { .. } => return None,
    };
    let truncate = |value: &Option<String>| {
        value
            .as_deref()
            .map(|text| text.chars().take(256).collect::<String>())
    };
    Some(json!({
        "kind": kind,
        "response_id": truncate(response_id),
        "provider_event_id": truncate(event_id),
        "provider_sequence": sequence,
        "details": details,
    }))
}

fn answer_prompt_messages(
    system_prompt: &str,
    question: &str,
    evidence_pack: &Value,
) -> Result<(Vec<Value>, BTreeMap<String, String>), String> {
    let (user_prompt, aliases) = answer_user_prompt(question, evidence_pack)?;
    Ok((
        vec![
            json!({"role": "system", "content": system_prompt}),
            json!({"role": "user", "content": user_prompt}),
        ],
        aliases,
    ))
}

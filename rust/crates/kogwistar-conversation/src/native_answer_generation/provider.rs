// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-conversation/src/native_answer_generation.rs; python=kogwistar/conversation/agentic_answering.py
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

#[cfg(feature = "native-provider")]
use std::future::Future;

use kogwistar_contracts::{GraphDefaultAclIntentV1, GraphMutationBatchV2, stable_id};
use kogwistar_contracts::{PROVIDER_REQUEST_CONTRACT_VERSION, ProviderEventV1, ProviderRequestV1};
use kogwistar_runtime::{
    NativeOperationOutput, NativeOperationRegistrationError, NativeOperationRegistry,
    RecordedStateUpdate, RuntimeNativeExecutionError, RuntimeNativeStepRequest,
};
#[cfg(feature = "native-provider")]
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MAX_REQUEST_BYTES: usize = 256 * 1024;
const MAX_RESPONSE_BYTES: usize = 1024 * 1024;

#[derive(Clone)]
pub struct OpenAiCompatibleChatConfig {
    endpoint: String,
    model: String,
    api_key: Option<String>,
    timeout: Duration,
    streaming: bool,
}

impl OpenAiCompatibleChatConfig {
    pub fn model(&self) -> &str {
        &self.model
    }
}

fn chat_completion_payload(
    request: &ProviderRequestV1,
    schema_name: &str,
    streaming: bool,
) -> Result<Value, String> {
    request
        .validate()
        .map_err(|_| "provider request does not match the v1 contract".to_owned())?;
    if request.previous_response_id.is_some() {
        return Err(
            "Chat Completions requires history in messages, not previous_response_id".to_owned(),
        );
    }

    let mut messages = Vec::with_capacity(2);
    if !request.instructions.is_empty() {
        messages.push(json!({"role": "system", "content": request.instructions}));
    }
    messages.push(json!({"role": "user", "content": request.input}));

    let mut payload = json!({
        "model": request.model,
        "messages": messages,
        "stream": streaming
    });
    if let Some(max_output_tokens) = &request.max_output_tokens {
        payload["max_completion_tokens"] = Value::Number(max_output_tokens.clone());
    }
    if let Some(response_schema) = &request.response_schema {
        payload["response_format"] = json!({
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "strict": true,
                "schema": response_schema
            }
        });
    }
    if !request.tools.is_empty() {
        payload["tools"] = Value::Array(
            request
                .tools
                .iter()
                .map(|tool| Value::Object(tool.clone().into_iter().collect()))
                .collect(),
        );
    }
    Ok(payload)
}

pub(crate) fn register(
    registry: &mut NativeOperationRegistry,
) -> Result<(), NativeOperationRegistrationError> {
    registry.register(
        "aa_generate_answer_with_citations",
        "v1",
        execute_generate_answer,
    )?;
    registry.register(
        "aa_validate_or_repair_citations",
        "v1",
        execute_validate_or_repair_citations,
    )
}

pub fn answer_needs_citation_repair(
    request: &RuntimeNativeStepRequest,
) -> Result<bool, RuntimeNativeExecutionError> {
    let evidence_pack = request
        .state
        .get("_rt")
        .and_then(Value::as_object)
        .and_then(|runtime| runtime.get("evidence_pack"))
        .ok_or(RuntimeNativeExecutionError::InvalidState {
            field: "_rt.evidence_pack",
            reason: "materialized evidence pack is required",
        })?;
    let used_node_ids = selected_node_ids(request)?;
    let answer: AnswerWithCitations =
        serde_json::from_value(request.state.get("answer").cloned().ok_or(
            RuntimeNativeExecutionError::InvalidState {
                field: "answer",
                reason: "generated answer is required",
            },
        )?)
        .map_err(|_| RuntimeNativeExecutionError::InvalidState {
            field: "answer",
            reason: "answer does not match the structured answer contract",
        })?;
    Ok(!answer_citations_are_valid(
        &answer,
        evidence_pack,
        &used_node_ids,
    ))
}

fn execute_validate_or_repair_citations(
    request: &RuntimeNativeStepRequest,
) -> Result<NativeOperationOutput, RuntimeNativeExecutionError> {
    let needs_repair = answer_needs_citation_repair(request)?;
    let original: AnswerWithCitations =
        serde_json::from_value(request.state.get("answer").cloned().ok_or(
            RuntimeNativeExecutionError::InvalidState {
                field: "answer",
                reason: "generated answer is required",
            },
        )?)
        .map_err(|_| RuntimeNativeExecutionError::InvalidState {
            field: "answer",
            reason: "answer does not match the structured answer contract",
        })?;
    let repaired = if needs_repair {
        request
            .ephemeral_context
            .get("repaired_answer")
            .cloned()
            .and_then(|value| serde_json::from_value::<AnswerWithCitations>(value).ok())
    } else {
        None
    };
    let evidence_pack = request
        .state
        .get("_rt")
        .and_then(Value::as_object)
        .and_then(|runtime| runtime.get("evidence_pack"))
        .ok_or(RuntimeNativeExecutionError::InvalidState {
            field: "_rt.evidence_pack",
            reason: "materialized evidence pack is required",
        })?;
    let selected = selected_node_ids(request)?;
    let repaired_is_valid = repaired
        .as_ref()
        .is_some_and(|answer| answer_citations_are_valid(answer, evidence_pack, &selected));
    let answer = if let Some(repaired) = repaired.filter(|_| repaired_is_valid) {
        serde_json::to_value(repaired)
    } else if needs_repair {
        let mut stripped = original;
        for claim in &mut stripped.claims {
            claim.citations.clear();
        }
        stripped.reasoning.push_str(" | citation_repair_failed");
        serde_json::to_value(stripped)
    } else {
        serde_json::to_value(original)
    }
    .map_err(|_| RuntimeNativeExecutionError::InvalidState {
        field: "answer",
        reason: "answer could not be serialized",
    })?;
    let mut runtime = request
        .state
        .get("_rt")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if needs_repair
        && let Some(model) = request
            .ephemeral_context
            .get("provider_model")
            .and_then(Value::as_str)
    {
        runtime.insert(
            "answer_repair_provider".to_owned(),
            json!({"protocol": "openai_compatible_chat_completions", "model": model}),
        );
    }
    let mut op_log = request
        .state
        .get("op_log")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    op_log.push(json!("aa_validate_or_repair_citations"));
    let update = serde_json::Map::from_iter([
        ("answer".to_owned(), answer.clone()),
        ("_rt".to_owned(), Value::Object(runtime)),
    ]);
    let auxiliary = serde_json::Map::from_iter([(
        "op_log".to_owned(),
        json!("aa_validate_or_repair_citations"),
    )]);
    let mut final_state = request.state.clone();
    final_state.extend(update.clone());
    final_state.insert("op_log".to_owned(), Value::Array(op_log));
    Ok(NativeOperationOutput {
        state_update: vec![
            RecordedStateUpdate::Pair(("u".to_owned(), update)),
            RecordedStateUpdate::Pair(("a".to_owned(), auxiliary)),
        ],
        result: Some(json!({
            "workflow_status": "succeeded",
            "final_state": final_state,
            "conversation_node_id": null
        })),
    })
}

fn selected_node_ids(
    request: &RuntimeNativeStepRequest,
) -> Result<BTreeSet<String>, RuntimeNativeExecutionError> {
    request
        .state
        .get("used_node_ids")
        .and_then(Value::as_array)
        .ok_or(RuntimeNativeExecutionError::InvalidState {
            field: "used_node_ids",
            reason: "selected evidence IDs are required",
        })?
        .iter()
        .map(|id| {
            id.as_str()
                .map(str::to_owned)
                .ok_or(RuntimeNativeExecutionError::InvalidState {
                    field: "used_node_ids",
                    reason: "selected evidence IDs must be strings",
                })
        })
        .collect()
}

fn answer_citations_are_valid(
    answer: &AnswerWithCitations,
    evidence_pack: &Value,
    used_node_ids: &BTreeSet<String>,
) -> bool {
    for claim in &answer.claims {
        for citation in &claim.citations {
            if !used_node_ids.contains(&citation.source_node_id) {
                return false;
            }
            let Some(node) = evidence_pack
                .get("nodes")
                .and_then(Value::as_array)
                .and_then(|nodes| {
                    nodes.iter().find(|node| {
                        node.get("node_id").and_then(Value::as_str)
                            == Some(citation.source_node_id.as_str())
                    })
                })
            else {
                return false;
            };
            let Some(span) = node
                .get("mentions")
                .and_then(Value::as_array)
                .and_then(|mentions| mentions.get(citation.mention_index))
                .and_then(|mention| mention.get("spans"))
                .and_then(Value::as_array)
                .and_then(|spans| spans.get(citation.span_index))
            else {
                return false;
            };
            if span
                .get("excerpt")
                .and_then(Value::as_str)
                .is_none_or(|excerpt| excerpt.trim().is_empty())
            {
                return false;
            }
        }
    }
    true
}

fn execute_generate_answer(
    request: &RuntimeNativeStepRequest,
) -> Result<NativeOperationOutput, RuntimeNativeExecutionError> {
    let evidence_pack = request
        .state
        .get("_rt")
        .and_then(Value::as_object)
        .and_then(|runtime| runtime.get("evidence_pack"))
        .and_then(Value::as_object)
        .ok_or(RuntimeNativeExecutionError::InvalidState {
            field: "_rt.evidence_pack",
            reason: "materialized evidence pack is required",
        })?;
    let selected = request
        .state
        .get("used_node_ids")
        .and_then(Value::as_array)
        .ok_or(RuntimeNativeExecutionError::InvalidState {
            field: "used_node_ids",
            reason: "selected evidence IDs are required",
        })?;
    let selected = selected
        .iter()
        .map(|id| {
            id.as_str()
                .ok_or(RuntimeNativeExecutionError::InvalidState {
                    field: "used_node_ids",
                    reason: "selected evidence IDs must be strings",
                })
        })
        .collect::<Result<BTreeSet<_>, _>>()?;
    let nodes = evidence_pack.get("nodes").and_then(Value::as_array).ok_or(
        RuntimeNativeExecutionError::InvalidState {
            field: "_rt.evidence_pack.nodes",
            reason: "materialized evidence nodes are required",
        },
    )?;
    let available = nodes
        .iter()
        .filter_map(|node| node.get("node_id").and_then(Value::as_str))
        .collect::<BTreeSet<_>>();
    let answer: AnswerWithCitations = serde_json::from_value(
        request
            .ephemeral_context
            .get("provider_answer")
            .cloned()
            .ok_or(RuntimeNativeExecutionError::InvalidState {
                field: "provider_answer",
                reason: "Rust-hosted structured provider output is required",
            })?,
    )
    .map_err(|_| RuntimeNativeExecutionError::InvalidState {
        field: "provider_answer",
        reason: "structured answer does not match the answer contract",
    })?;
    for claim in &answer.claims {
        for citation in &claim.citations {
            if !selected.contains(citation.source_node_id.as_str())
                || !available.contains(citation.source_node_id.as_str())
            {
                return Err(RuntimeNativeExecutionError::InvalidState {
                    field: "provider_answer.claims.citations.source_node_id",
                    reason: "citation must refer to a selected evidence node",
                });
            }
        }
    }
    let answer =
        serde_json::to_value(&answer).map_err(|_| RuntimeNativeExecutionError::InvalidState {
            field: "provider_answer",
            reason: "structured answer could not be serialized",
        })?;
    let provider_model = request
        .ephemeral_context
        .get("provider_model")
        .and_then(Value::as_str)
        .filter(|model| !model.trim().is_empty())
        .ok_or(RuntimeNativeExecutionError::InvalidState {
            field: "provider_model",
            reason: "configured provider model metadata is required",
        })?;
    let mut op_log = request
        .state
        .get("op_log")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    op_log.push(json!("aa_generate_answer_with_citations"));
    let mut runtime = request
        .state
        .get("_rt")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    runtime.insert(
        "answer_provider".to_owned(),
        json!({"protocol": "openai_compatible_chat_completions", "model": provider_model}),
    );
    let update = serde_json::Map::from_iter([
        ("answer".to_owned(), answer.clone()),
        ("_rt".to_owned(), Value::Object(runtime)),
    ]);
    let auxiliary = serde_json::Map::from_iter([(
        "op_log".to_owned(),
        json!("aa_generate_answer_with_citations"),
    )]);
    let mut final_state = request.state.clone();
    final_state.extend(update.clone());
    final_state.insert("op_log".to_owned(), Value::Array(op_log));
    Ok(NativeOperationOutput {
        state_update: vec![
            RecordedStateUpdate::Pair(("u".to_owned(), update)),
            RecordedStateUpdate::Pair(("a".to_owned(), auxiliary)),
        ],
        result: Some(json!({
            "workflow_status": "succeeded",
            "final_state": final_state,
            "conversation_node_id": null
        })),
    })
}

impl OpenAiCompatibleChatConfig {
    pub fn new(
        endpoint: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
    ) -> Result<Self, String> {
        let endpoint = endpoint.into();
        let model = model.into();
        let parsed = url::Url::parse(&endpoint).map_err(|_| "chat endpoint is invalid")?;
        if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
            return Err("chat endpoint must be an absolute HTTP(S) URL".to_owned());
        }
        if model.trim().is_empty() || model.len() > 256 {
            return Err("chat model must contain 1 to 256 characters".to_owned());
        }
        if api_key.as_ref().is_some_and(|key| key.len() > 8192) {
            return Err("chat API key exceeds the configured limit".to_owned());
        }
        Ok(Self {
            endpoint,
            model,
            api_key,
            timeout: Duration::from_secs(90),
            streaming: false,
        })
    }

    pub fn with_streaming(mut self, enabled: bool) -> Self {
        self.streaming = enabled;
        self
    }

    #[cfg(feature = "native-provider")]
    pub async fn stream_request_events<F, Fut>(
        &self,
        provider_request: &ProviderRequestV1,
        event_sink: F,
    ) -> Result<Vec<ProviderEventV1>, String>
    where
        F: FnMut(ProviderEventV1) -> Fut,
        Fut: Future<Output = Result<(), String>>,
    {
        self.stream_request_events_named(provider_request, "AgentEvent", event_sink)
            .await
    }

    #[cfg(feature = "native-provider")]
    async fn stream_request_events_named<F, Fut>(
        &self,
        provider_request: &ProviderRequestV1,
        schema_name: &str,
        mut event_sink: F,
    ) -> Result<Vec<ProviderEventV1>, String>
    where
        F: FnMut(ProviderEventV1) -> Fut,
        Fut: Future<Output = Result<(), String>>,
    {
        if !self.streaming {
            return Err("provider event requests require streaming mode".to_owned());
        }
        if provider_request.model != self.model {
            return Err("provider request model does not match configured model".to_owned());
        }
        let request_body = chat_completion_payload(provider_request, schema_name, true)
            .map_err(|_| "could not build provider event request".to_owned())?;
        let request_bytes = serde_json::to_vec(&request_body)
            .map_err(|_| "could not encode provider event request".to_owned())?;
        if request_bytes.len() > MAX_REQUEST_BYTES {
            return Err("provider event request exceeds the configured size limit".to_owned());
        }
        let client = reqwest::Client::builder()
            .timeout(self.timeout)
            .build()
            .map_err(|_| "could not initialize provider event client".to_owned())?;
        let mut request = client
            .post(&self.endpoint)
            .header(CONTENT_TYPE, "application/json")
            .body(request_bytes);
        if let Some(api_key) = &self.api_key {
            request = request.header(AUTHORIZATION, format!("Bearer {api_key}"));
        }
        let response = request
            .send()
            .await
            .map_err(|_| "provider event request failed".to_owned())?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("provider event request returned HTTP {status}"));
        }
        if response
            .content_length()
            .is_some_and(|length| length > MAX_RESPONSE_BYTES as u64)
        {
            return Err("provider event response exceeds the configured size limit".to_owned());
        }

        let mut response = response;
        let mut parser = crate::native_event_stream::ChatCompletionEventStream::default();
        let mut events = Vec::new();
        loop {
            let chunk = match response.chunk().await {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(_) => {
                    let failed = parser.abort(
                        "provider_stream_transport_error",
                        "provider response stream ended unexpectedly",
                    );
                    for event in &failed {
                        event_sink(event.clone()).await?;
                    }
                    events.extend(failed);
                    return Err("could not read provider event stream".to_owned());
                }
            };
            let parsed = parser
                .push(&chunk)
                .map_err(|_| "could not normalize provider event stream".to_owned())?;
            for event in &parsed {
                event_sink(event.clone()).await?;
            }
            events.extend(parsed);
        }
        let parsed = parser
            .finish()
            .map_err(|_| "could not finish provider event stream".to_owned())?;
        for event in &parsed {
            event_sink(event.clone()).await?;
        }
        events.extend(parsed);
        Ok(events)
    }

    /// PYTHON_PARITY_NOTE_V1: rust=rust/crates/kogwistar-conversation/src/native_answer_generation.rs#answer; python=kogwistar/conversation/agentic_answering.py#AgenticAnsweringAgent.answer
    #[cfg(test)]
    #[cfg(feature = "native-provider")]
    pub async fn answer(
        &self,
        system_prompt: &str,
        question: &str,
        evidence_pack: &Value,
        used_node_ids: &[String],
    ) -> Result<Value, String> {
        self.answer_with_events(system_prompt, question, evidence_pack, used_node_ids)
            .await
            .map(|(answer, _)| answer)
    }

    #[cfg(test)]
    #[cfg(feature = "native-provider")]
    pub async fn answer_with_events(
        &self,
        system_prompt: &str,
        question: &str,
        evidence_pack: &Value,
        used_node_ids: &[String],
    ) -> Result<(Value, Vec<Value>), String> {
        self.answer_with_event_sink(
            system_prompt,
            question,
            evidence_pack,
            used_node_ids,
            |_| async { Ok(()) },
        )
        .await
    }

    #[cfg(feature = "native-provider")]
    pub async fn answer_with_event_sink<F, Fut>(
        &self,
        system_prompt: &str,
        question: &str,
        evidence_pack: &Value,
        used_node_ids: &[String],
        mut event_sink: F,
    ) -> Result<(Value, Vec<Value>), String>
    where
        F: FnMut(ProviderEventV1) -> Fut,
        Fut: Future<Output = Result<(), String>>,
    {
        let (user_prompt, aliases) = answer_user_prompt(question, evidence_pack)?;
        for _ in 0..3 {
            if let Some((answer, events)) = self
                .complete_answer_observed(system_prompt, &user_prompt, &mut event_sink)
                .await?
            {
                let answer = restore_answer_aliases(answer, &aliases, used_node_ids)?;
                return Ok((answer, semantic_event_trace_summaries(&events)));
            }
        }
        Err(
            "structured chat provider did not return a valid answer object after bounded retries"
                .to_owned(),
        )
    }

    #[cfg(feature = "native-provider")]
    pub async fn repair(
        &self,
        system_prompt: &str,
        question: &str,
        evidence_pack: &Value,
        used_node_ids: &[String],
        original_answer: &Value,
    ) -> Result<Value, String> {
        let (evidence_text, aliases) = evidence_text_and_aliases(evidence_pack)?;
        let original: AnswerWithCitations = serde_json::from_value(original_answer.clone())
            .map_err(|_| "answer to repair does not match the answer contract".to_owned())?;
        let user_prompt = format!(
            concat!(
                "Repair the answer's citations using only the supplied evidence. Preserve its ",
                "answer text and claims where possible. The reasoning field must be a brief ",
                "rationale summary, not private chain-of-thought. Every citation must use a node ",
                "alias and exact mention/span index from the evidence.\n\nQuestion:\n{}",
                "\n\nEvidence:\n{}\n\nAnswer to repair:\n{}"
            ),
            question, evidence_text, original.text
        );
        let selected = used_node_ids.iter().cloned().collect::<BTreeSet<_>>();
        for _ in 0..3 {
            if let Some(repaired) = self.complete_answer(system_prompt, &user_prompt).await? {
                let Ok(restored) = restore_answer_aliases(repaired, &aliases, used_node_ids) else {
                    continue;
                };
                let Ok(restored) = serde_json::from_value::<AnswerWithCitations>(restored) else {
                    continue;
                };
                if answer_citations_are_valid(&restored, evidence_pack, &selected) {
                    return serde_json::to_value(restored)
                        .map_err(|_| "could not encode repaired answer".to_owned());
                }
            }
        }
        let mut stripped = original;
        for claim in &mut stripped.claims {
            claim.citations.clear();
        }
        stripped.reasoning.push_str(" | citation_repair_failed");
        serde_json::to_value(stripped)
            .map_err(|_| "could not encode answer after failed citation repair".to_owned())
    }

    #[cfg(feature = "native-provider")]
    async fn complete_answer(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<Option<AnswerWithCitations>, String> {
        self.complete_answer_with_events(system_prompt, user_prompt)
            .await
            .map(|result| result.map(|(answer, _)| answer))
    }

    #[cfg(feature = "native-provider")]
    async fn complete_answer_with_events(
        &self,
        system_prompt: &str,
        user_prompt: &str,
    ) -> Result<Option<(AnswerWithCitations, Vec<ProviderEventV1>)>, String> {
        self.complete_answer_observed(system_prompt, user_prompt, &mut |_| async { Ok(()) })
            .await
    }

    #[cfg(feature = "native-provider")]
    async fn complete_answer_observed<F, Fut>(
        &self,
        system_prompt: &str,
        user_prompt: &str,
        event_sink: &mut F,
    ) -> Result<Option<(AnswerWithCitations, Vec<ProviderEventV1>)>, String>
    where
        F: FnMut(ProviderEventV1) -> Fut,
        Fut: Future<Output = Result<(), String>>,
    {
        let response_schema = answer_schema()
            .as_object()
            .cloned()
            .ok_or_else(|| "structured answer schema must be an object".to_owned())?
            .into_iter()
            .collect();
        let provider_request = ProviderRequestV1 {
            contract_version: PROVIDER_REQUEST_CONTRACT_VERSION.to_owned(),
            model: self.model.clone(),
            instructions: system_prompt.to_owned(),
            input: user_prompt.to_owned(),
            response_schema: Some(response_schema),
            tools: Vec::new(),
            previous_response_id: None,
            max_output_tokens: None,
        };
        if self.streaming {
            let events = self
                .stream_request_events_named(&provider_request, "AnswerWithCitations", |event| {
                    event_sink(event)
                })
                .await?;
            let Some(structured_output) = events.iter().find_map(|event| match event {
                ProviderEventV1::ResponseCompleted {
                    structured_output: Some(value),
                    ..
                } => Some(Value::Object(value.clone().into_iter().collect())),
                _ => None,
            }) else {
                return Ok(None);
            };
            return Ok(serde_json::from_value(structured_output)
                .ok()
                .map(|answer| (answer, events)));
        }
        let request_body = chat_completion_payload(&provider_request, "AnswerWithCitations", false)
            .map_err(|_| "could not build structured chat provider request".to_owned())?;
        let request_bytes = serde_json::to_vec(&request_body)
            .map_err(|_| "could not encode structured chat request".to_owned())?;
        if request_bytes.len() > MAX_REQUEST_BYTES {
            return Err("structured chat request exceeds the configured size limit".to_owned());
        }
        let client = reqwest::Client::builder()
            .timeout(self.timeout)
            .build()
            .map_err(|_| "could not initialize structured chat client".to_owned())?;
        let mut request = client
            .post(&self.endpoint)
            .header(CONTENT_TYPE, "application/json")
            .body(request_bytes);
        if let Some(api_key) = &self.api_key {
            request = request.header(AUTHORIZATION, format!("Bearer {api_key}"));
        }
        let response = request
            .send()
            .await
            .map_err(|_| "structured chat provider request failed".to_owned())?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("structured chat provider returned HTTP {status}"));
        }
        if response
            .content_length()
            .is_some_and(|length| length > MAX_RESPONSE_BYTES as u64)
        {
            return Err(
                "structured chat provider response exceeds the configured size limit".to_owned(),
            );
        }
        let mut response = response;
        let mut response_bytes = Vec::new();
        loop {
            let chunk = response
                .chunk()
                .await
                .map_err(|_| "could not read structured chat provider response".to_owned())?;
            let Some(chunk) = chunk else { break };
            if response_bytes.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
                return Err(
                    "structured chat provider response exceeds the configured size limit"
                        .to_owned(),
                );
            }
            response_bytes.extend_from_slice(&chunk);
        }
        let Ok(response) = serde_json::from_slice::<ChatCompletionResponse>(&response_bytes) else {
            return Ok(None);
        };
        let Some(content) = response
            .choices
            .into_iter()
            .next()
            .and_then(|choice| choice.message.content)
        else {
            return Ok(None);
        };
        Ok(serde_json::from_str(&content)
            .ok()
            .map(|answer| (answer, Vec::new())))
    }
}

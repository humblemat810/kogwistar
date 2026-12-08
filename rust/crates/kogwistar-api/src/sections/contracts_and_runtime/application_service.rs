pub trait ApplicationService: Send + Sync + 'static {
    /// Execute one Rust-targeted message through typed backend operations.
    /// Services without an inline runtime leave work for the external worker.
    fn execute_inline_native_work_once(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
        Box::pin(async { Ok(false) })
    }

    /// Run one bounded embedding/projection batch when this service owns an
    /// explicitly configured inline worker. Other services leave it disabled.
    fn execute_inline_embedding_work_once(
        &self,
        _limit: usize,
        _lease_seconds: i64,
    ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
        Box::pin(async { Ok(false) })
    }

    /// Reconcile one eventual graph projection namespace. Services without
    /// that projection reject an explicitly scheduled reconciliation.
    fn reconcile_eventual_projection_once(
        &self,
        _namespace: String,
        _page_size: usize,
    ) -> Pin<Box<dyn Future<Output = Result<usize, String>> + Send + '_>> {
        Box::pin(async { Err("eventual projection reconciliation is unsupported".to_owned()) })
    }

    fn graph_authority_capability(&self) -> GraphAuthorityCapability {
        GraphAuthorityCapability::Unsupported
    }

    fn document_authority_capability(&self) -> DocumentAuthorityCapability {
        DocumentAuthorityCapability::Unsupported
    }

    /// Advertise only operations this concrete authority can execute.
    ///
    /// Keeping discovery on the application service prevents an unavailable or
    /// partially wired backend from claiming the static catalog's operations.
    fn supports_mcp_tool(&self, _surface: &str, _name: &str) -> bool {
        false
    }

    /// Check the authenticated actor's workflow ACL at public request ingress.
    /// Internal runtime effects do not call this transport policy hook.
    fn workflow_run_submit_allowed(
        &self,
        _workflow_id: String,
        _user_id: Option<String>,
    ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
        Box::pin(async { Ok(true) })
    }

    /// Check configured workflow ACL for an authenticated REST actor.
    /// Services without an ACL store preserve the unconfigured-server behavior.
    fn workflow_access_allowed(
        &self,
        _workflow_id: String,
        _user_id: String,
        _required_role: String,
    ) -> Pin<Box<dyn Future<Output = Result<bool, String>> + Send + '_>> {
        Box::pin(async { Ok(true) })
    }

    fn supports_mcp_tool_for_principal(
        &self,
        surface: &str,
        name: &str,
        _principal: &Value,
    ) -> bool {
        self.supports_mcp_tool(surface, name)
    }

    /// Report which frozen HTTP operations this concrete service can execute.
    ///
    /// Transport registration is deliberately not used as evidence: the
    /// default service is unavailable, and partially wired services must not
    /// claim the capabilities of the complete route catalog.
    fn supports_http_operation(&self, _method: &str, _path: &str) -> bool {
        false
    }

    fn implemented_http_operations(&self) -> usize {
        FROZEN_OPENAPI_ROUTES
            .iter()
            .filter(|(method, path)| self.supports_http_operation(method, path))
            .count()
    }

    fn execute(
        &self,
        request: ApiEffectRequest,
    ) -> Pin<Box<dyn Future<Output = ApiEffectResponse> + Send + '_>>;
}

async fn run_one_inline_native_worker_iteration(
    application: &dyn ApplicationService,
) -> Result<bool, String> {
    application.execute_inline_native_work_once().await
}

async fn run_inline_native_worker(application: Arc<dyn ApplicationService>) {
    let mut interval = tokio::time::interval(std::time::Duration::from_millis(50));
    loop {
        interval.tick().await;
        loop {
            match run_one_inline_native_worker_iteration(application.as_ref()).await {
                Ok(false) => break,
                Ok(true) => continue,
                Err(error) => {
                    eprintln!("inline Rust runtime worker failed: {error}");
                    tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                    break;
                }
            }
        }
    }
}

async fn reconcile_projection_if_due(
    application: &dyn ApplicationService,
    interval: std::time::Duration,
    namespace: &str,
    next_reconcile: &mut tokio::time::Instant,
) {
    if interval.is_zero() || tokio::time::Instant::now() < *next_reconcile {
        return;
    }
    *next_reconcile = tokio::time::Instant::now() + interval;
    match application
        .reconcile_eventual_projection_once(namespace.to_owned(), 100)
        .await
    {
        Ok(reconciled) => {
            eprintln!("inline Rust projection reconciliation completed: {reconciled} changes");
        }
        Err(error) => {
            eprintln!("inline Rust projection reconciliation failed: {error}");
        }
    }
}

async fn run_inline_embedding_worker(
    application: Arc<dyn ApplicationService>,
    mut shutdown: tokio::sync::oneshot::Receiver<()>,
    poll_embeddings: bool,
    reconcile_interval: std::time::Duration,
    reconcile_namespace: String,
) {
    const BATCH_LIMIT: usize = 32;
    const LEASE_SECONDS: i64 = 60;
    let mut interval = tokio::time::interval(std::time::Duration::from_millis(500));
    let mut next_reconcile = tokio::time::Instant::now();
    loop {
        tokio::select! {
            _ = &mut shutdown => return,
            _ = interval.tick() => {}
        }
        loop {
            reconcile_projection_if_due(
                application.as_ref(),
                reconcile_interval,
                &reconcile_namespace,
                &mut next_reconcile,
            )
            .await;
            if !poll_embeddings {
                break;
            }
            match application
                .execute_inline_embedding_work_once(BATCH_LIMIT, LEASE_SECONDS)
                .await
            {
                Ok(true) => continue,
                Ok(false) => break,
                Err(error) => {
                    eprintln!("inline Rust embedding worker failed: {error}");
                    tokio::select! {
                        _ = &mut shutdown => return,
                        _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => break,
                    }
                }
            }
        }
    }
}

async fn supervise_inline_embedding_worker(
    application: Arc<dyn ApplicationService>,
    mut shutdown: tokio::sync::oneshot::Receiver<()>,
    poll_embeddings: bool,
    reconcile_interval: std::time::Duration,
    reconcile_namespace: String,
) {
    loop {
        let (worker_shutdown, worker_shutdown_rx) = tokio::sync::oneshot::channel();
        let worker_application = Arc::clone(&application);
        let mut worker = tokio::spawn(run_inline_embedding_worker(
            worker_application,
            worker_shutdown_rx,
            poll_embeddings,
            reconcile_interval,
            reconcile_namespace.clone(),
        ));
        tokio::select! {
            result = &mut worker => {
                match result {
                    Ok(()) => eprintln!("inline Rust embedding worker exited unexpectedly"),
                    Err(error) => eprintln!("inline Rust embedding worker task failed: {error}"),
                }
            }
            _ = &mut shutdown => {
                let _ = worker_shutdown.send(());
                let _ = worker.await;
                return;
            }
        }
        tokio::select! {
            _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => {}
            _ = &mut shutdown => return,
        }
    }
}

async fn supervise_inline_native_worker(
    application: Arc<dyn ApplicationService>,
    mut shutdown: tokio::sync::oneshot::Receiver<()>,
) {
    loop {
        let worker_application = Arc::clone(&application);
        let mut worker = tokio::spawn(run_inline_native_worker(worker_application));
        tokio::select! {
            result = &mut worker => {
                match result {
                    Ok(()) => eprintln!("inline Rust runtime worker exited unexpectedly"),
                    Err(error) => eprintln!("inline Rust runtime worker task failed: {error}"),
                }
            }
            _ = &mut shutdown => {
                worker.abort();
                let _ = worker.await;
                return;
            }
        }
        tokio::select! {
            _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => {}
            _ = &mut shutdown => return,
        }
    }
}

fn native_result_for_claimed_work(
    work: RuntimeClaimedWork,
    registry: &kogwistar_runtime::NativeOperationRegistry,
) -> Result<RuntimeWorkerResultRequest, String> {
    let (handoff, native_request) = native_request_for_claimed_work(&work)?;
    native_result_from_request(handoff, native_request, registry)
}

fn native_request_for_claimed_work(
    work: &RuntimeClaimedWork,
) -> Result<
    (
        RecordedWorkerHandoff,
        kogwistar_runtime::RuntimeNativeStepRequest,
    ),
    String,
> {
    let handoff = RecordedWorkerHandoff {
        message_id: work.message_id.clone(),
        claimed_by: work.claimed_by.clone(),
        run_id: work.run_id.clone(),
        step_id: work
            .step_id
            .clone()
            .ok_or_else(|| "claimed native work is missing step_id".to_owned())?,
        correlation_id: work
            .correlation_id
            .clone()
            .ok_or_else(|| "claimed native work is missing correlation_id".to_owned())?,
    };
    let mut native_request = native_step_request_from_payload(&handoff, work.payload.clone())?;
    native_request.ephemeral_context.insert(
        "_trace_attempt".to_owned(),
        Value::from(work.attempt_number),
    );
    Ok((handoff, native_request))
}

fn native_result_from_request(
    handoff: RecordedWorkerHandoff,
    native_request: kogwistar_runtime::RuntimeNativeStepRequest,
    registry: &kogwistar_runtime::NativeOperationRegistry,
) -> Result<RuntimeWorkerResultRequest, String> {
    let mut effect =
        kogwistar_runtime::execute_native_step_with_registry(&native_request, registry)
            .map_err(|error| format!("native execution rejected: {error}"))?;
    if let Some(provider_result) = native_request
        .ephemeral_context
        .get("provider_event_request_result")
    {
        let result = effect.result.get_or_insert_with(|| json!({}));
        if let Some(fields) = result.as_object_mut() {
            fields.insert(
                "provider_event_request_result".to_owned(),
                provider_result.clone(),
            );
        } else {
            let operation_result = result.clone();
            *result = json!({
                "operation_result": operation_result,
                "provider_event_request_result": provider_result,
            });
        }
    }
    if let Some(events) = native_request
        .ephemeral_context
        .get("_provider_event_trace_summaries")
        .and_then(Value::as_array)
    {
        const MAX_PROVIDER_EVENT_TRACES: usize = 256;
        for (index, summary) in events.iter().take(MAX_PROVIDER_EVENT_TRACES).enumerate() {
            let mut trace = json!({
                "schema_version": 1,
                "event": "provider.semantic_event.observed",
                "executor_target": kogwistar_runtime::RUST_NATIVE_EXECUTOR_TARGET,
                "provider_id": "openai_compatible_chat_completions",
                "provider_model": native_request
                    .ephemeral_context
                    .get("provider_model")
                    .and_then(Value::as_str),
                "run_id": native_request.run_id,
                "workflow_id": native_request.workflow_id,
                "conversation_id": native_request.conversation_id,
                "turn_node_id": native_request.turn_node_id,
                "node_id": native_request.node_id,
                "token_id": native_request.token_id,
                "step_seq": native_request.step_seq,
                "event_index": index,
                "provider_event": summary,
            });
            if let Some(fields) = trace.as_object_mut() {
                fields.extend(kogwistar_runtime::native_trace_context_fields(
                    &native_request,
                ));
            }
            attach_rust_native_seam_attestation(&mut trace);
            effect.trace_events.push(trace);
        }
        if events.len() > MAX_PROVIDER_EVENT_TRACES {
            let mut trace = json!({
                "schema_version": 1,
                "event": "provider.semantic_event.trace_truncated",
                "run_id": native_request.run_id,
                "node_id": native_request.node_id,
                "step_seq": native_request.step_seq,
                "omitted_count": events.len() - MAX_PROVIDER_EVENT_TRACES,
            });
            if let Some(fields) = trace.as_object_mut() {
                fields.extend(kogwistar_runtime::native_trace_context_fields(
                    &native_request,
                ));
            }
            attach_rust_native_seam_attestation(&mut trace);
            effect.trace_events.push(trace);
        }
    }
    Ok(RuntimeWorkerResultRequest {
        handoff,
        transition: None,
        effect: Some(effect),
    })
}

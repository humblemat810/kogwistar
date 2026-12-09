pub const FROZEN_OPENAPI_JSON: &str = include_str!(concat!(env!("OUT_DIR"), "/openapi.json"));
pub const FROZEN_MCP_TOOLS_JSON: &str = include_str!(concat!(env!("OUT_DIR"), "/mcp-tools.json"));
const CYTOSCAPE_TEMPLATE: &str = include_str!(concat!(env!("OUT_DIR"), "/cytoscape.html"));
const D3_TEMPLATE: &str = include_str!(concat!(env!("OUT_DIR"), "/d3.html"));
const GO_TEMPLATE: &str = include_str!(concat!(env!("OUT_DIR"), "/go.html"));

const INTERNAL_RUNTIME_CLAIM_ROUTE: &str = "/internal/runtime/claim";
const INTERNAL_RUNTIME_RESULTS_ROUTE: &str = "/internal/runtime/results";
const MAX_RUNTIME_WORKER_RESULT_BYTES: usize = 2 * 1024 * 1024;
const INTERNAL_RUNTIME_NATIVE_EXECUTE_ROUTE: &str = "/internal/runtime/native/execute";
const INTERNAL_GRAPH_MUTATIONS_ROUTE: &str = "/internal/graph/mutations";
const INTERNAL_GRAPH_LOAD_PERSISTED_ROUTE: &str = "/internal/graph/load-persisted";
const INTERNAL_GRAPH_PROPOSE_BRUTE_FORCE_ROUTE: &str = "/internal/graph/propose-bruteforce";
const INTERNAL_CONVERSATION_TRANSCRIPT_ROUTE: &str = "/internal/conversation/transcript";
const INTERNAL_CONVERSATION_CONTEXT_SNAPSHOT_ROUTE: &str =
    "/internal/conversation/context-snapshot";
const INTERNAL_GRAPH_NEIGHBORS_ROUTE: &str = "/internal/graph/neighbors";
const INTERNAL_GRAPH_VECTOR_QUERY_ROUTE: &str = "/internal/graph/vector-query";
const INTERNAL_GRAPH_PROPOSE_VECTOR_ROUTE: &str = "/internal/graph/propose-vector";
const INTERNAL_GRAPH_FIND_EDGES_ROUTE: &str = "/internal/graph/find-edges";
const INTERNAL_GRAPH_SHORTEST_PATH_ROUTE: &str = "/internal/graph/shortest-path";
const INTERNAL_GRAPH_K_HOP_ROUTE: &str = "/internal/graph/k-hop";
const INTERNAL_GRAPH_VIZ_D3_ROUTE: &str = "/internal/graph/viz-d3";
const INTERNAL_GRAPH_VIZ_CYTOSCAPE_ROUTE: &str = "/internal/graph/viz-cytoscape";

const INTERNAL_APPLICATION_EFFECT_ROUTES: &[&str] = &[
    INTERNAL_RUNTIME_CLAIM_ROUTE,
    INTERNAL_RUNTIME_RESULTS_ROUTE,
    INTERNAL_RUNTIME_NATIVE_EXECUTE_ROUTE,
    INTERNAL_DOCUMENT_PROJECTION_ROUTE,
    INTERNAL_GRAPH_MUTATIONS_ROUTE,
    INTERNAL_GRAPH_LOAD_PERSISTED_ROUTE,
    INTERNAL_GRAPH_PROPOSE_BRUTE_FORCE_ROUTE,
    INTERNAL_CONVERSATION_TRANSCRIPT_ROUTE,
    INTERNAL_CONVERSATION_CONTEXT_SNAPSHOT_ROUTE,
    INTERNAL_GRAPH_NEIGHBORS_ROUTE,
    INTERNAL_GRAPH_VECTOR_QUERY_ROUTE,
    INTERNAL_GRAPH_PROPOSE_VECTOR_ROUTE,
    INTERNAL_GRAPH_FIND_EDGES_ROUTE,
    INTERNAL_GRAPH_SHORTEST_PATH_ROUTE,
    INTERNAL_GRAPH_K_HOP_ROUTE,
    INTERNAL_GRAPH_VIZ_D3_ROUTE,
    INTERNAL_GRAPH_VIZ_CYTOSCAPE_ROUTE,
];

fn rust_native_attested(mut value: Value) -> Value {
    attach_rust_native_seam_attestation(&mut value);
    value
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HealthSnapshot {
    pub backend: String,
    pub persist_directory: String,
    pub conversation_persist_directory: String,
    pub workflow_persist_directory: String,
    pub wisdom_persist_directory: String,
    #[serde(default)]
    pub pg_schema_base: Option<String>,
}

pub fn health_response(snapshot: &HealthSnapshot) -> Value {
    json!({
        "ok": true,
        "backend": snapshot.backend,
        "persist_directory": snapshot.persist_directory,
        "conversation_persist_directory": snapshot.conversation_persist_directory,
        "workflow_persist_directory": snapshot.workflow_persist_directory,
        "wisdom_persist_directory": snapshot.wisdom_persist_directory,
        "pg_schema_base": snapshot.pg_schema_base,
    })
}

pub fn health_response_from_str(payload_json: &str) -> Result<String, serde_json::Error> {
    let snapshot: HealthSnapshot = serde_json::from_str(payload_json)?;
    serde_json::to_string(&health_response(&snapshot))
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ApiAuthRequest {
    #[serde(default)]
    pub roles: Vec<String>,
    #[serde(default)]
    pub required_roles: Vec<String>,
}

pub fn authorize(request: &ApiAuthRequest) -> bool {
    request.required_roles.is_empty()
        || request
            .required_roles
            .iter()
            .any(|required| request.roles.iter().any(|role| role_allows(role, required)))
}

fn role_allows(role: &str, required: &str) -> bool {
    match (role, required) {
        ("rw", "ro" | "rw") | ("ro", "ro") => true,
        _ => role == required,
    }
}

pub fn authorize_from_str(payload_json: &str) -> Result<String, serde_json::Error> {
    let request: ApiAuthRequest = serde_json::from_str(payload_json)?;
    serde_json::to_string(&json!({"allowed": authorize(&request)}))
}

pub fn sse_frame(event: &str, data: &Value, id: Option<&str>) -> String {
    let mut frame = String::new();
    if let Some(id) = id {
        frame.push_str("id: ");
        frame.push_str(id);
        frame.push('\n');
    }
    frame.push_str("event: ");
    frame.push_str(event);
    frame.push('\n');
    frame.push_str("data: ");
    frame.push_str(&serde_json::to_string(data).expect("JSON value always serializes"));
    frame.push_str("\n\n");
    frame
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SseFrameRequest {
    pub event: String,
    pub data: Value,
    #[serde(default)]
    pub id: Option<String>,
}

pub fn sse_frame_from_str(payload_json: &str) -> Result<String, serde_json::Error> {
    let request: SseFrameRequest = serde_json::from_str(payload_json)?;
    Ok(sse_frame(
        &request.event,
        &request.data,
        request.id.as_deref(),
    ))
}

pub fn mcp_result(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

/// Return whether the Rust application currently owns a frozen MCP operation.
///
/// The shared catalog describes the complete product surface, including
/// Python-owned operations. A Rust server must not advertise those operations
/// until it has an equivalent handler and authority path.
fn rust_mcp_tool_supported(surface: &str, name: &str) -> bool {
    match surface {
        "workflow" => matches!(
            name,
            "workflow.budget_history"
                | "workflow.budget_snapshot"
                | "workflow.blocked_runs"
                | "workflow.capabilities_snapshot"
                | "workflow.capability_approve"
                | "workflow.capability_revoke"
                | "workflow.dead_letter_replay"
                | "workflow.dead_letters"
                | "workflow.design_edge_delete"
                | "workflow.design_edge_upsert"
                | "workflow.design_history"
                | "workflow.design_node_delete"
                | "workflow.design_node_upsert"
                | "workflow.design_redo"
                | "workflow.design_undo"
                | "workflow.message_orphans_repair"
                | "workflow.operator_dashboard"
                | "workflow.operator_inbox"
                | "workflow.process_table"
                | "workflow.process_timeline"
                | "workflow.run_cancel"
                | "workflow.run_checkpoint_get"
                | "workflow.run_events"
                | "workflow.run_evidence"
                | "workflow.run_lineage"
                | "workflow.run_replay"
                | "workflow.run_resume"
                | "workflow.run_resume_contract"
                | "workflow.run_status"
                | "workflow.run_steps"
                | "workflow.run_submit"
                | "workflow.scheduler_timeline"
                | "workflow.service_declare"
                | "workflow.service_disable"
                | "workflow.service_enable"
                | "workflow.service_events"
                | "workflow.service_get"
                | "workflow.service_heartbeat"
                | "workflow.service_list"
                | "workflow.service_repair"
                | "workflow.service_trigger"
                | "workflow.services_repair"
                | "workflow.tool_audit"
                | "workflow.visibility_snapshot"
        ),
        "conversation" => matches!(
            name,
            "conversation.create"
                | "conversation.ask"
                | "conversation.get_transcript"
                | "conversation.run_status"
                | "conversation.cancel_run"
        ),
        "root" => matches!(
            name,
            "document_id_from_file_name"
                | "kg_load_persisted"
                | "kg_propose_bruteforce"
                | "kg_find_edges"
                | "kg_k_hop"
                | "kg_neighbors"
                | "propose_vector"
                | "kg_semantic_seed_then_expand_text"
                | "kg_shortest_path"
                | "kg_viz_cytoscape_json"
                | "kg_viz_d3_json"
                | "wisdom.kg_upsert_graph"
                | "wisdom.semantic_seed_then_expand"
        ),
        _ => false,
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct McpResultRequest {
    pub id: Value,
    pub result: Value,
}

pub fn mcp_result_from_str(payload_json: &str) -> Result<String, serde_json::Error> {
    let request: McpResultRequest = serde_json::from_str(payload_json)?;
    serde_json::to_string(&mcp_result(request.id, request.result))
}

pub fn cli_health(snapshot: &HealthSnapshot) -> String {
    format!("ok backend={}", snapshot.backend)
}

pub fn cli_health_from_str(payload_json: &str) -> Result<String, serde_json::Error> {
    let snapshot: HealthSnapshot = serde_json::from_str(payload_json)?;
    validate_server_backend(&snapshot.backend).map_err(serde_json::Error::io)?;
    Ok(cli_health(&snapshot))
}

#[derive(Clone)]
pub struct ApiState {
    pub health: HealthSnapshot,
    pub required_roles: Vec<String>,
    pub implementation: ImplementationSnapshot,
    pub auth: AuthConfig,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct AuthConfig {
    pub mode: String,
    pub algorithm: Option<String>,
    pub key: Option<String>,
    pub jwks_json: Option<String>,
    pub issuer: Option<String>,
    pub audience: Option<String>,
    pub oidc_providers_json: Option<String>,
    pub auth_db_url: Option<String>,
}

impl AuthConfig {
    pub fn from_environment() -> Self {
        Self {
            mode: std::env::var("AUTH_MODE").unwrap_or_else(|_| "oidc".to_owned()),
            algorithm: std::env::var("JWT_ALG")
                .ok()
                .or_else(|| Some("HS256".to_owned())),
            key: std::env::var("JWT_SECRET").ok(),
            jwks_json: std::env::var("JWT_JWKS_JSON").ok(),
            issuer: std::env::var("JWT_ISS").ok(),
            audience: std::env::var("JWT_AUD").ok(),
            oidc_providers_json: std::env::var("OIDC_PROVIDERS_JSON").ok(),
            auth_db_url: std::env::var("AUTH_DB_URL")
                .ok()
                .or_else(|| Some("sqlite:///auth.sqlite".to_owned())),
        }
    }

    fn configured(&self) -> bool {
        self.key.as_deref().is_some_and(|key| !key.is_empty())
            || self
                .jwks_json
                .as_deref()
                .is_some_and(|jwks| !jwks.is_empty())
    }
}

fn environment(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ServerBackend {
    Postgres,
    Sqlite,
    InMemory,
}

impl ServerBackend {
    fn from_config(value: &str) -> Result<Self, std::io::Error> {
        match value.trim().to_ascii_lowercase().as_str() {
            "pg" => Ok(Self::Postgres),
            "sqlite" => Ok(Self::Sqlite),
            "in_memory" => Ok(Self::InMemory),
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "KOGWISTAR_BACKEND must be pg, sqlite, or in_memory",
            )),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Postgres => "pg",
            Self::Sqlite => "sqlite",
            Self::InMemory => "in_memory",
        }
    }
}

pub fn validate_server_backend(value: &str) -> Result<(), std::io::Error> {
    ServerBackend::from_config(value).map(|_| ())
}

fn required_backend_setting(
    name: &'static str,
    value: Option<String>,
) -> Result<String, std::io::Error> {
    value
        .filter(|value| !value.trim().is_empty())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{name} is required for the selected KOGWISTAR_BACKEND"),
            )
        })
}

#[cfg(test)]
mod server_backend_tests {
    use super::{ServerBackend, required_backend_setting};

    #[test]
    fn server_backend_config_accepts_only_implemented_compositions() {
        assert_eq!(
            ServerBackend::from_config("pg").unwrap(),
            ServerBackend::Postgres
        );
        assert_eq!(
            ServerBackend::from_config(" SQLITE ").unwrap(),
            ServerBackend::Sqlite
        );
        assert_eq!(
            ServerBackend::from_config(" IN_MEMORY ").unwrap(),
            ServerBackend::InMemory
        );
        for unsupported in ["chroma", "postgres", "typo", ""] {
            let error = ServerBackend::from_config(unsupported)
                .expect_err("unsupported backend must fail before server startup");
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        }
        for missing in [None, Some(String::new()), Some("  \t".to_owned())] {
            assert!(required_backend_setting("KOGWISTAR_PG_DSN", missing).is_err());
        }
        assert_eq!(
            required_backend_setting("KOGWISTAR_META_SQLITE_PATH", Some("db.sqlite".to_owned()))
                .unwrap(),
            "db.sqlite"
        );
    }

    #[test]
    fn cli_health_rejects_backend_outside_server_compositions() {
        let payload = r#"{
            "backend":"chroma",
            "persist_directory":"root",
            "conversation_persist_directory":"conversation",
            "workflow_persist_directory":"workflow",
            "wisdom_persist_directory":"wisdom"
        }"#;
        let error = super::cli_health_from_str(payload)
            .expect_err("CLI health must reject a backend the Rust server cannot compose");
        assert!(
            error
                .to_string()
                .contains("KOGWISTAR_BACKEND must be pg, sqlite, or in_memory")
        );
    }
}

// PYTHON_PARITY: kogwistar/server/bootstrap.py::ServerStorageSettings.schema_for("wisdom")
fn configured_wisdom_schema(base_schema: &str, configured: Option<&str>) -> Result<String, String> {
    match configured {
        Some(schema) if schema.trim().is_empty() => {
            Err("KOGWISTAR_WISDOM_SCHEMA must not be empty".to_owned())
        }
        Some(schema) => Ok(schema.trim().to_owned()),
        None => Ok(format!("{base_schema}_wisdom")),
    }
}

fn embedding_provider_from_settings(
    provider: Option<&str>,
    model: Option<&str>,
    dimension: Option<&str>,
    endpoint: Option<&str>,
) -> Result<Option<Arc<dyn EmbeddingProvider>>, String> {
    let Some(provider) = provider.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    if !provider.eq_ignore_ascii_case("ollama") {
        return Err("KOGWISTAR_EMBEDDING_PROVIDER supports only 'ollama'".to_owned());
    }
    let model = model
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            "KOGWISTAR_EMBEDDING_MODEL is required when embedding is enabled".to_owned()
        })?;
    let dimension = dimension
        .ok_or_else(|| {
            "KOGWISTAR_EMBEDDING_DIMENSION is required when embedding is enabled".to_owned()
        })?
        .parse::<usize>()
        .map_err(|_| "KOGWISTAR_EMBEDDING_DIMENSION must be a positive integer".to_owned())?;
    if dimension == 0 {
        return Err("KOGWISTAR_EMBEDDING_DIMENSION must be a positive integer".to_owned());
    }
    let endpoint = endpoint
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("http://127.0.0.1:11434");
    let profile = kogwistar_engine::embedding::EmbeddingProfile {
        provider: provider.to_ascii_lowercase(),
        model: model.to_owned(),
        dimension,
        similarity_metric: "cosine".to_owned(),
        endpoint_fingerprint: None,
        max_sequence_length: None,
        crop_token_budget: None,
        tokenizer_fingerprint: None,
        crop_policy: None,
        embedding_kind: Some("single_vector".to_owned()),
        model_revision: None,
        preprocessing_fingerprint: None,
        max_image_patches: None,
    };
    let provider = kogwistar_engine::embedding::OllamaEmbeddingProvider::new(
        profile,
        endpoint,
        std::time::Duration::from_secs(60),
    )
    .map_err(|error| error.to_string())?;
    Ok(Some(Arc::new(provider)))
}

fn chat_completion_provider_from_environment()
-> Result<Option<crate::native_answer_generation::OpenAiCompatibleChatConfig>, String> {
    let endpoint = std::env::var("KOGWISTAR_CHAT_COMPLETIONS_ENDPOINT")
        .ok()
        .filter(|value| !value.trim().is_empty());
    let model = std::env::var("KOGWISTAR_CHAT_COMPLETIONS_MODEL")
        .ok()
        .filter(|value| !value.trim().is_empty());
    match (endpoint, model) {
        (None, None) => Ok(None),
        (Some(endpoint), Some(model)) => {
            let api_key = std::env::var("KOGWISTAR_CHAT_COMPLETIONS_API_KEY")
                .ok()
                .filter(|value| !value.is_empty());
            let streaming = std::env::var("KOGWISTAR_CHAT_COMPLETIONS_STREAMING")
                .ok()
                .filter(|value| !value.trim().is_empty())
                .map(|value| {
                    parse_inline_worker_flag(
                        "KOGWISTAR_CHAT_COMPLETIONS_STREAMING",
                        Some(&value),
                    )
                })
                .transpose()?
                .unwrap_or(false);
            crate::native_answer_generation::OpenAiCompatibleChatConfig::new(
                endpoint, model, api_key,
            )
            .map(|provider| provider.with_streaming(streaming))
            .map(Some)
        }
        _ => Err(
            "KOGWISTAR_CHAT_COMPLETIONS_ENDPOINT and KOGWISTAR_CHAT_COMPLETIONS_MODEL must be configured together"
                .to_owned(),
        ),
    }
}

fn parse_inline_worker_flag(name: &str, value: Option<&str>) -> Result<bool, String> {
    match value.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        None | Some("") | Some("0") | Some("false") | Some("no") | Some("off") => Ok(false),
        Some("1") | Some("true") | Some("yes") | Some("on") => Ok(true),
        Some(_) => Err(format!("{name} must be a boolean")),
    }
}

fn boolean_environment(name: &str) -> Result<bool, std::io::Error> {
    match std::env::var(name) {
        Ok(value) => parse_inline_worker_flag(name, Some(&value)).map_err(std::io::Error::other),
        Err(std::env::VarError::NotPresent) => Ok(false),
        Err(std::env::VarError::NotUnicode(_)) => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{name} is not valid Unicode"),
        )),
    }
}

fn parse_projection_reconcile_interval(raw: Option<&str>) -> Result<std::time::Duration, String> {
    let Some(raw) = raw else {
        return Ok(std::time::Duration::ZERO);
    };
    let seconds = raw
        .trim()
        .parse::<u64>()
        .map_err(|_| "must be a non-negative integer number of seconds".to_owned())?;
    Ok(std::time::Duration::from_secs(seconds))
}

fn parse_projection_reconcile_namespace(
    interval: std::time::Duration,
    namespace: Option<String>,
) -> Result<String, String> {
    if interval.is_zero() {
        return Ok(String::new());
    }
    let namespace = namespace.ok_or_else(|| {
        "KOGWISTAR_PROJECTION_RECONCILE_NAMESPACE is required when periodic projection reconciliation is enabled".to_owned()
    })?;
    if namespace.trim().is_empty() {
        return Err("KOGWISTAR_PROJECTION_RECONCILE_NAMESPACE must not be empty".to_owned());
    }
    Ok(namespace)
}

fn projection_reconcile_settings() -> Result<(std::time::Duration, String), std::io::Error> {
    const INTERVAL_NAME: &str = "KOGWISTAR_PROJECTION_RECONCILE_INTERVAL_S";
    let raw = match std::env::var(INTERVAL_NAME) {
        Ok(raw) => Some(raw),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{INTERVAL_NAME} is not valid Unicode"),
            ));
        }
    };
    let interval = parse_projection_reconcile_interval(raw.as_deref()).map_err(|error| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("{INTERVAL_NAME} {error}"),
        )
    })?;
    let namespace = std::env::var("KOGWISTAR_PROJECTION_RECONCILE_NAMESPACE").ok();
    let namespace =
        parse_projection_reconcile_namespace(interval, namespace).map_err(std::io::Error::other)?;
    Ok((interval, namespace))
}

/// Run the packaged Rust server using the same environment contract as the
/// standalone binary.  PyO3 calls this function so native wheels need not ship
/// a second platform-specific executable beside the extension module.
pub async fn run_server_from_environment() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let backend = ServerBackend::from_config(&environment("KOGWISTAR_BACKEND", "sqlite"))?;
    let inline_native_runtime = boolean_environment("KOGWISTAR_RUNTIME_NATIVE_INLINE")?;
    let backend_setting = match backend {
        ServerBackend::Postgres => Some(required_backend_setting(
            "KOGWISTAR_PG_DSN",
            std::env::var("KOGWISTAR_PG_DSN").ok(),
        )?),
        ServerBackend::Sqlite => Some(required_backend_setting(
            "KOGWISTAR_META_SQLITE_PATH",
            std::env::var("KOGWISTAR_META_SQLITE_PATH").ok(),
        )?),
        ServerBackend::InMemory => None,
    };
    let host = environment("KOGWISTAR_SERVER_HOST", "127.0.0.1");
    let port = environment("KOGWISTAR_SERVER_PORT", "8000");
    let listener = tokio::net::TcpListener::bind(format!("{host}:{port}")).await?;
    let required_roles = environment("KOGWISTAR_SERVER_REQUIRED_ROLES", "")
        .split(',')
        .map(str::trim)
        .filter(|role| !role.is_empty())
        .map(str::to_owned)
        .collect();
    let inline_embedding_worker = boolean_environment("KOGWISTAR_EMBEDDING_WORKER_INLINE")?;
    let (reconcile_interval, reconcile_namespace) = projection_reconcile_settings()?;
    let state = ApiState {
        health: HealthSnapshot {
            backend: backend.as_str().to_owned(),
            persist_directory: environment("KOGWISTAR_PERSIST_DIRECTORY", ".kogwistar"),
            conversation_persist_directory: environment(
                "KOGWISTAR_CONVERSATION_PERSIST_DIRECTORY",
                ".kogwistar/conversation",
            ),
            workflow_persist_directory: environment(
                "KOGWISTAR_WORKFLOW_PERSIST_DIRECTORY",
                ".kogwistar/workflow",
            ),
            wisdom_persist_directory: environment(
                "KOGWISTAR_WISDOM_PERSIST_DIRECTORY",
                ".kogwistar/wisdom",
            ),
            pg_schema_base: (backend == ServerBackend::Postgres)
                .then(|| environment("KOGWISTAR_PG_SCHEMA_BASE", "kogwistar")),
        },
        required_roles,
        implementation: ImplementationSnapshot::default(),
        auth: AuthConfig::from_environment(),
    };
    let mut embedding_worker_available = false;
    let mut projection_reconciliation_available = false;
    let application: Arc<dyn ApplicationService> = if backend == ServerBackend::Postgres {
        let dsn = backend_setting
            .clone()
            .expect("PostgreSQL backend requires its DSN");
        let schema_base = environment("KOGWISTAR_PG_SCHEMA_BASE", "kogwistar");
        let wisdom_schema = configured_wisdom_schema(
            &schema_base,
            std::env::var("KOGWISTAR_WISDOM_SCHEMA").ok().as_deref(),
        )
        .map_err(std::io::Error::other)?;
        let knowledge_schema = format!("{schema_base}_knowledge");
        let conversation_schema = format!("{schema_base}_conversation");
        let workflow_schema = format!("{schema_base}_workflow");
        let mut service = PostgresRunApplicationService::from_dsn_with_graph_schemas(
            &dsn,
            &knowledge_schema,
            &conversation_schema,
            &workflow_schema,
            &wisdom_schema,
        )
        .map_err(std::io::Error::other)?;
        let search_index_path =
            std::path::PathBuf::from(environment("KOGWISTAR_PERSIST_DIRECTORY", ".kogwistar"))
                .join("index.db");
        service = service
            .with_search_index_path(search_index_path)
            .map_err(std::io::Error::other)?;
        service = service
            .with_graph_role(environment("KOGWISTAR_GRAPH_ROLE", "knowledge"))
            .map_err(std::io::Error::other)?;
        if let Some(provider) =
            chat_completion_provider_from_environment().map_err(std::io::Error::other)?
        {
            service = service.with_chat_completion_provider(provider);
        }
        service = service
            .with_owner_auth_config(&state.auth)
            .await
            .map_err(std::io::Error::other)?;
        let embedding_provider = embedding_provider_from_settings(
            std::env::var("KOGWISTAR_EMBEDDING_PROVIDER")
                .ok()
                .as_deref(),
            std::env::var("KOGWISTAR_EMBEDDING_MODEL").ok().as_deref(),
            std::env::var("KOGWISTAR_EMBEDDING_DIMENSION")
                .ok()
                .as_deref(),
            std::env::var("KOGWISTAR_EMBEDDING_ENDPOINT")
                .ok()
                .as_deref(),
        )
        .map_err(std::io::Error::other)?;
        if let Some(provider) = embedding_provider {
            service = service.with_embedding_provider(provider);
            embedding_worker_available = true;
        }
        service
            .ensure_graph_type_schemas()
            .await
            .map_err(std::io::Error::other)?;
        Arc::new(service)
    } else if backend == ServerBackend::Sqlite {
        let path = backend_setting.expect("SQLite backend requires its database path");
        let chroma = match std::env::var("KOGWISTAR_CHROMA_ENDPOINT") {
            Ok(endpoint) if !endpoint.trim().is_empty() => {
                let metric = match environment("KOGWISTAR_CHROMA_METRIC", "cosine")
                    .trim()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "cosine" => DistanceMetric::Cosine,
                    "l2" | "squared_l2" => DistanceMetric::L2,
                    "inner_product" | "ip" => DistanceMetric::InnerProduct,
                    _ => {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "KOGWISTAR_CHROMA_METRIC must be cosine, l2, or inner_product",
                        )
                        .into());
                    }
                };
                Some(SqliteChromaGraphConfig {
                    endpoint,
                    metric,
                    node_collection: environment("KOGWISTAR_CHROMA_NODE_COLLECTION", "nodes"),
                    edge_collection: environment("KOGWISTAR_CHROMA_EDGE_COLLECTION", "edges"),
                })
            }
            _ => None,
        };
        let chroma_configured = chroma.is_some();
        projection_reconciliation_available = chroma_configured;
        let mut service = open_sqlite_application_service(path, chroma)
            .await
            .map_err(std::io::Error::other)?;
        let search_index_path =
            std::path::PathBuf::from(environment("KOGWISTAR_PERSIST_DIRECTORY", ".kogwistar"))
                .join("index.db");
        service = service
            .with_search_index_path(search_index_path)
            .map_err(std::io::Error::other)?;
        service = service
            .with_graph_role(environment("KOGWISTAR_GRAPH_ROLE", "knowledge"))
            .map_err(std::io::Error::other)?;
        service = service
            .with_owner_auth_config(&state.auth)
            .await
            .map_err(std::io::Error::other)?;
        if chroma_configured {
            if let Some(provider) =
                chat_completion_provider_from_environment().map_err(std::io::Error::other)?
            {
                service = service.with_chat_completion_provider(provider);
            }
            let embedding_provider = embedding_provider_from_settings(
                std::env::var("KOGWISTAR_EMBEDDING_PROVIDER")
                    .ok()
                    .as_deref(),
                std::env::var("KOGWISTAR_EMBEDDING_MODEL").ok().as_deref(),
                std::env::var("KOGWISTAR_EMBEDDING_DIMENSION")
                    .ok()
                    .as_deref(),
                std::env::var("KOGWISTAR_EMBEDDING_ENDPOINT")
                    .ok()
                    .as_deref(),
            )
            .map_err(std::io::Error::other)?;
            if let Some(provider) = embedding_provider {
                service = service.with_embedding_provider(provider);
                embedding_worker_available = true;
            }
        }
        Arc::new(service)
    } else {
        let mut service = InMemoryGraphApplicationService::default();
        let search_index_path =
            std::path::PathBuf::from(environment("KOGWISTAR_PERSIST_DIRECTORY", ".kogwistar"))
                .join("index.db");
        service = service
            .with_search_index_path(search_index_path)
            .map_err(std::io::Error::other)?;
        service = service
            .with_owner_auth_config(&state.auth)
            .await
            .map_err(std::io::Error::other)?;
        if let Some(provider) =
            chat_completion_provider_from_environment().map_err(std::io::Error::other)?
        {
            service = service.with_chat_completion_provider(provider);
        }
        let embedding_provider = embedding_provider_from_settings(
            std::env::var("KOGWISTAR_EMBEDDING_PROVIDER")
                .ok()
                .as_deref(),
            std::env::var("KOGWISTAR_EMBEDDING_MODEL").ok().as_deref(),
            std::env::var("KOGWISTAR_EMBEDDING_DIMENSION")
                .ok()
                .as_deref(),
            std::env::var("KOGWISTAR_EMBEDDING_ENDPOINT")
                .ok()
                .as_deref(),
        )
        .map_err(std::io::Error::other)?;
        if let Some(provider) = embedding_provider {
            service = service.with_embedding_provider(provider);
        }
        Arc::new(service)
    };
    if inline_embedding_worker && !embedding_worker_available {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "KOGWISTAR_EMBEDDING_WORKER_INLINE requires a supported graph backend and configured embedding provider (SQLite+Chroma or PostgreSQL)",
        )
        .into());
    }
    if !reconcile_interval.is_zero() && !projection_reconciliation_available {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "KOGWISTAR_PROJECTION_RECONCILE_INTERVAL_S requires the SQLite+Chroma graph projection",
        )
        .into());
    }
    let native_worker = if inline_native_runtime {
        let (shutdown, shutdown_rx) = tokio::sync::oneshot::channel();
        let application = Arc::clone(&application);
        Some((
            shutdown,
            tokio::spawn(supervise_inline_native_worker(application, shutdown_rx)),
        ))
    } else {
        None
    };
    let embedding_worker = if inline_embedding_worker || !reconcile_interval.is_zero() {
        let (shutdown, shutdown_rx) = tokio::sync::oneshot::channel();
        Some((
            shutdown,
            tokio::spawn(supervise_inline_embedding_worker(
                Arc::clone(&application),
                shutdown_rx,
                inline_embedding_worker,
                reconcile_interval,
                reconcile_namespace,
            )),
        ))
    } else {
        None
    };
    let server_result = axum::serve(listener, router_with_application(state, application))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await;
    if let Some((shutdown, native_worker)) = native_worker {
        let _ = shutdown.send(());
        let _ = native_worker.await;
    }
    if let Some((shutdown, embedding_worker)) = embedding_worker {
        let _ = shutdown.send(());
        let _ = embedding_worker.await;
    }
    server_result?;
    Ok(())
}

/// Versioned request passed from an HTTP or MCP adapter to application logic.
#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ApiEffectRequest {
    pub contract_version: u32,
    pub method: String,
    pub path_and_query: String,
    pub body: Vec<u8>,
    pub principal: Value,
}

const INTERNAL_MCP_TRANSPORT_CLAIM: &str = "_kogwistar_internal_transport";

fn mcp_workflow_status_principal(principal: &Value) -> Value {
    let mut principal = principal.clone();
    if let Some(claims) = principal.as_object_mut() {
        claims.insert(INTERNAL_MCP_TRANSPORT_CLAIM.to_owned(), json!("mcp"));
    }
    principal
}

fn is_mcp_workflow_status_read(request: &ApiEffectRequest) -> bool {
    request.method == "GET"
        && request
            .principal
            .get(INTERNAL_MCP_TRANSPORT_CLAIM)
            .and_then(Value::as_str)
            == Some("mcp")
        && request
            .path_and_query
            .split('?')
            .next()
            .is_some_and(|path| path.starts_with("/api/workflow/runs/"))
        && runtime_run_route(&request.path_and_query).is_some_and(|(_, tail)| tail.is_empty())
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ApiEffectResponse {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

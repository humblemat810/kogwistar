#![cfg(feature = "native")]

//! The production agent runtime over the PGlite transport.
//!
//! The cases run against a real PGlite server, so the runtime exercises the
//! durable event log and the graph projection, not a stub.

use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use kogwistar_agent::{AgentHarness, AgentHarnessOptions, AgentProfile, AgentWorkflowMode};
use kogwistar_agent_pglite::PgliteAgentRuntime;
use kogwistar_store_pglite::transport::tcp::PgliteTcpTransport;
use serde_json::json;
use std::sync::Arc;

/// The port this test owns.
const PORT: u16 = 18995;

/// The PGlite socket server used by this test.
struct PgliteServer {
    child: Child,
}

impl PgliteServer {
    fn start(data_dir: &Path, port: u16) -> Option<Self> {
        if !server_script().exists() || !server_dependencies().exists() {
            return None;
        }
        let child = Command::new("node")
            .arg(server_script())
            .current_dir(script_directory())
            .env("PGLITE_DATA_DIR", data_dir)
            .env("PGLITE_PORT", port.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        let server = Self { child };
        server.wait_until_ready(port);
        Some(server)
    }

    fn wait_until_ready(&self, port: u16) {
        let deadline = Instant::now() + Duration::from_secs(90);
        while Instant::now() < deadline {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    fn stop(mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn repository_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(3)
        .expect("repository root")
        .to_path_buf()
}

fn script_directory() -> PathBuf {
    repository_root().join("scripts").join("pglite")
}

fn server_script() -> PathBuf {
    script_directory().join("server.mjs")
}

fn server_dependencies() -> PathBuf {
    script_directory().join("node_modules")
}

fn temporary_data_dir(label: &str) -> PathBuf {
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_nanos())
        .unwrap_or_default();
    let path = std::env::temp_dir().join(format!("agent-pglite-runtime-{label}-{unique}"));
    std::fs::create_dir_all(&path).expect("temporary data directory");
    path
}

/// Build a profile that requests the given capabilities.
fn profile(capabilities: &[&str]) -> AgentProfile {
    AgentProfile {
        agent_id: "audit-agent".to_owned(),
        workflow_id: Some("wf-graph-contract".to_owned()),
        workflow_mode: AgentWorkflowMode::Normal,
        model_profile: "audit-profile".to_owned(),
        requested_tool_capabilities: capabilities.iter().map(|item| (*item).to_owned()).collect(),
        context_policy: serde_json::Map::new(),
        budget_policy: serde_json::Map::new(),
        skill_providers: Vec::new(),
        plugin_ids: Vec::new(),
        hook_ids: Vec::new(),
        whisper: Default::default(),
        acl_required: true,
    }
}

/// Build the harness options for the given caller capabilities.
fn options(caller_capabilities: &[&str]) -> AgentHarnessOptions {
    AgentHarnessOptions {
        known_workflows: Some(["wf-graph-contract".to_owned()].into_iter().collect()),
        known_providers: None,
        known_model_profiles: Some(["audit-profile".to_owned()].into_iter().collect()),
        known_hooks: None,
        caller_capabilities: caller_capabilities
            .iter()
            .map(|item| (*item).to_owned())
            .collect(),
        revoked_capabilities: Vec::new(),
        principal_id: Some("audit-principal".to_owned()),
        tenant_id: None,
        project_id: None,
        security_scope: None,
    }
}

/// The runtime over one transport.
fn runtime(transport: PgliteTcpTransport) -> Arc<PgliteAgentRuntime<PgliteTcpTransport>> {
    Arc::new(PgliteAgentRuntime::new("agent_runtime", transport))
}

/// The database the cases run against.
///
/// CI already starts a PGlite server and exports `PGLITE_DSN`. When the
/// variable is not set, the test starts its own server.
struct Target {
    server: Option<PgliteServer>,
    transport: PgliteTcpTransport,
}

impl Target {
    /// Open the target, starting a server when the environment does not
    /// provide one.
    async fn open(label: &str) -> Result<Self, Box<dyn std::error::Error>> {
        if let Ok(dsn) = std::env::var("PGLITE_DSN") {
            return Ok(Self {
                server: None,
                transport: PgliteTcpTransport::connect(&dsn).await?,
            });
        }
        let data_dir = temporary_data_dir(label);
        let Some(server) = PgliteServer::start(&data_dir, PORT) else {
            return Err(
                "the PGlite server is not available; install the scripts/pglite node dependencies or set PGLITE_DSN"
                    .into(),
            );
        };
        let dsn =
            format!("host=127.0.0.1 port={PORT} user=postgres password=postgres dbname=postgres");
        let transport = PgliteTcpTransport::connect(&dsn).await?;
        Ok(Self {
            server: Some(server),
            transport,
        })
    }
}

/// The runtime runs a workflow, commits events and returns the authority.
async fn the_runtime_runs_a_workflow_and_commits_events(
    transport: PgliteTcpTransport,
) -> Result<(), String> {
    let harness = AgentHarness::new(
        profile(&["graph.read"]),
        runtime(transport),
        options(&["graph.read", "workflow.run.write"]),
    )
    .map_err(|error| error.to_string())?;

    let result = harness
        .run(serde_json::Map::new(), "audit-conversation", None, None)
        .await
        .map_err(|error| error.to_string())?;
    assert_eq!(
        result["node_ids"],
        json!(["start", "finish"]),
        "the runtime must execute every design node"
    );
    assert_eq!(result["edge_ids"], json!(["start-finish"]));
    assert!(
        result["event_seq"].as_i64().unwrap_or_default() >= 3,
        "the runtime must append an event for every node and edge: {result}"
    );
    assert_eq!(
        result["authority"]["effective_capabilities"],
        json!(["graph.read"]),
        "the authority context must survive the runtime"
    );
    assert_eq!(
        result["authority"]["principal_id"],
        json!("audit-principal")
    );
    assert_eq!(result["executed_by"], json!("rust-pglite-agent-runtime"));

    Ok(())
}

/// The harness attenuates the child capabilities and rejects an expansion.
async fn the_harness_attenuates_the_child_capabilities(
    transport: PgliteTcpTransport,
) -> Result<(), String> {
    let harness = AgentHarness::new(
        profile(&["graph.read"]),
        runtime(transport.clone()),
        options(&["graph.read", "workflow.run.write"]),
    )
    .map_err(|error| error.to_string())?;
    assert_eq!(
        harness.effective_capabilities(),
        ["graph.read".to_owned()],
        "the child must only receive the capabilities it asked for"
    );

    let expansion = AgentHarness::new(
        profile(&["service.manage"]),
        runtime(transport),
        options(&["graph.read"]),
    );
    assert!(
        expansion.is_err(),
        "a child must not receive a capability the caller does not hold"
    );

    Ok(())
}

/// The runtime resumes from the latest checkpoint.
async fn the_runtime_resumes_from_a_checkpoint(
    transport: PgliteTcpTransport,
) -> Result<(), String> {
    let harness = AgentHarness::new(
        profile(&["graph.read"]),
        runtime(transport),
        options(&["graph.read"]),
    )
    .map_err(|error| error.to_string())?;

    harness
        .run(serde_json::Map::new(), "resume-conversation", None, None)
        .await
        .map_err(|error| error.to_string())?;
    let resumed = harness
        .resume_from_latest_checkpoint(None)
        .await
        .map_err(|error| error.to_string())?;
    assert_eq!(resumed["resumed"], json!(true));
    assert!(
        resumed["event_seq"].as_i64().unwrap_or_default() >= 3,
        "the checkpoint must report the durable event sequence: {resumed}"
    );

    Ok(())
}

/// The agent runtime matrix.
///
/// The cases run in one test and in order: every case owns the same PGlite
/// server, and several WebAssembly Postgres instances at the same time
/// exhaust the runner.
#[tokio::test(flavor = "multi_thread")]
async fn the_agent_runtime_matrix() -> Result<(), Box<dyn std::error::Error>> {
    let target = Target::open("matrix").await?;

    let mut failures = Vec::new();
    match the_runtime_runs_a_workflow_and_commits_events(target.transport.clone()).await {
        Ok(()) => println!("PASS  the_runtime_runs_a_workflow_and_commits_events"),
        Err(reason) => {
            println!("FAIL  the_runtime_runs_a_workflow_and_commits_events -> {reason}");
            failures.push("the_runtime_runs_a_workflow_and_commits_events");
        }
    }
    match the_harness_attenuates_the_child_capabilities(target.transport.clone()).await {
        Ok(()) => println!("PASS  the_harness_attenuates_the_child_capabilities"),
        Err(reason) => {
            println!("FAIL  the_harness_attenuates_the_child_capabilities -> {reason}");
            failures.push("the_harness_attenuates_the_child_capabilities");
        }
    }
    match the_runtime_resumes_from_a_checkpoint(target.transport.clone()).await {
        Ok(()) => println!("PASS  the_runtime_resumes_from_a_checkpoint"),
        Err(reason) => {
            println!("FAIL  the_runtime_resumes_from_a_checkpoint -> {reason}");
            failures.push("the_runtime_resumes_from_a_checkpoint");
        }
    }

    if let Some(server) = target.server {
        server.stop();
    }
    assert!(
        failures.is_empty(),
        "{} agent runtime case(s) failed: {}",
        failures.len(),
        failures.join(", ")
    );
    Ok(())
}

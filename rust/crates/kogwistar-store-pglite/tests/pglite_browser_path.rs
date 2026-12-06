#![cfg(feature = "native")]

//! The PGlite store path that the browser actually takes.
//!
//! The in-page browser PGlite has no pgvector extension, so the store has to
//! work against a pgvector-free database. The PGlite socket server installs
//! pgvector at startup, so this test drops the extension to reproduce the
//! browser condition natively.
//!
//! It also covers the scoped delete: a projection record that carries its own
//! workspace and graph-space scope must still be deletable.

use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use kogwistar_store::{
    GraphEntityKind, GraphProjectionWriteStore, GraphReadStore, GraphRecord, GraphWriteStore,
    MetadataFilter, NodeIndexStore, VectorQuery,
};
use kogwistar_store_pglite::store::PgliteStore;
use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::transport::tcp::PgliteTcpTransport;
use serde_json::{Map, Value};

/// The port this test owns. The cases run in one test because several
/// WebAssembly Postgres instances at the same time exhaust the runner.
const PORT: u16 = 18996;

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
    let path = std::env::temp_dir().join(format!("pglite-browser-path-{label}-{unique}"));
    std::fs::create_dir_all(&path).expect("temporary data directory");
    path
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

/// Build a projection record with the given metadata.
fn record(id: &str, metadata: Map<String, Value>) -> GraphRecord {
    GraphRecord {
        id: id.to_owned(),
        document: Some("{}".to_owned()),
        metadata,
        embedding: Some(vec![1.0, 0.0, 0.0]),
    }
}

/// Read one projection row back through the shared SQL contract.
async fn read_embedding<T: PgliteTransport>(store: &PgliteStore<T>, id: &str) -> Option<String> {
    use kogwistar_store::GraphProjectionRead;
    let read = GraphProjectionRead {
        scope: kogwistar_store::GraphScope {
            namespace: "browser-path".to_owned(),
            workspace_id: None,
            graph_space: None,
        },
        table: "gke_nodes".to_owned(),
        ids: Some(vec![id.to_owned()]),
        metadata: MetadataFilter::default(),
        limit: 10,
    };
    let statement =
        kogwistar_store_pglite::graph_projection_records_statement(&store.tables().schema, &read)
            .ok()?;
    let rows = store.transport().query(&statement).await.ok()?;
    rows.first()
        .and_then(|row| row.get("embedding"))
        .and_then(Value::as_str)
        .map(str::to_owned)
}

/// Drop the pgvector extension so the database matches the browser PGlite.
async fn drop_pgvector<T: PgliteTransport>(store: &PgliteStore<T>) {
    store
        .transport()
        .exec("DROP EXTENSION IF EXISTS vector CASCADE")
        .await
        .expect("drop the pgvector extension");
    let extensions = store
        .transport()
        .query(&kogwistar_store_pglite::Statement {
            sql: "SELECT extname FROM pg_extension WHERE extname = 'vector'".to_owned(),
            params: Vec::new(),
        })
        .await
        .expect("read the extension list");
    assert!(
        extensions.is_empty(),
        "the vector extension must be gone for this test to be meaningful"
    );
}

/// The trait upsert must work on a database without the pgvector extension.
async fn the_trait_upsert_writes_without_the_pgvector_extension(
    store: &PgliteStore<PgliteTcpTransport>,
) -> Result<(), String> {
    store
        .upsert_graph_projection_record(
            "browser-path",
            "node",
            record(
                "no-pgvector-node",
                Map::from_iter([(
                    "namespace".to_owned(),
                    Value::String("browser-path".to_owned()),
                )]),
            ),
        )
        .await
        .map_err(|error| {
            format!("the trait upsert must not require the pgvector extension: {error}")
        })
}

/// The stored embedding bytes must not change when the cast is removed.
async fn the_trait_upsert_stores_the_vector_literal_text(
    store: &PgliteStore<PgliteTcpTransport>,
) -> Result<(), String> {
    let stored = read_embedding(store, "no-pgvector-node")
        .await
        .ok_or_else(|| "the projection row is missing".to_owned())?;
    if stored != "[1,0,0]" {
        return Err(format!(
            "the stored embedding bytes must not change, got {stored}"
        ));
    }
    Ok(())
}

/// A record carrying its own workspace and graph-space scope must be deletable.
async fn a_scoped_projection_record_can_be_deleted(
    store: &PgliteStore<PgliteTcpTransport>,
) -> Result<(), String> {
    let mut metadata = Map::from_iter([
        (
            "namespace".to_owned(),
            Value::String("browser-path".to_owned()),
        ),
        (
            "workspace_id".to_owned(),
            Value::String("audit-workspace".to_owned()),
        ),
        (
            "graph_space".to_owned(),
            Value::String("audit-space".to_owned()),
        ),
    ]);
    store
        .upsert_graph_projection_record(
            "browser-path",
            "node",
            record("scoped-node", metadata.clone()),
        )
        .await
        .map_err(|error| format!("the scoped upsert: {error}"))?;

    metadata.insert(
        "lifecycle_status".to_owned(),
        Value::String("tombstoned".to_owned()),
    );
    store
        .upsert_graph_projection_record("browser-path", "node", record("scoped-node", metadata))
        .await
        .map_err(|error| format!("the tombstoned upsert: {error}"))?;

    let deleted = store
        .delete_graph_projection_record("browser-path", "node", "scoped-node")
        .await
        .map_err(|error| format!("the scoped delete: {error}"))?;
    if !deleted {
        return Err("a tombstoned record with its own scope must be deletable".to_owned());
    }
    Ok(())
}

/// A record that is not tombstoned must not be deleted.
async fn deleting_a_live_projection_record_does_nothing(
    store: &PgliteStore<PgliteTcpTransport>,
) -> Result<(), String> {
    store
        .upsert_graph_projection_record(
            "browser-path",
            "node",
            record(
                "live-node",
                Map::from_iter([(
                    "namespace".to_owned(),
                    Value::String("browser-path".to_owned()),
                )]),
            ),
        )
        .await
        .map_err(|error| format!("the live upsert: {error}"))?;

    let deleted = store
        .delete_graph_projection_record("browser-path", "node", "live-node")
        .await
        .map_err(|error| format!("the live delete: {error}"))?;
    if deleted {
        return Err("a live record must not be deleted".to_owned());
    }
    if read_embedding(store, "live-node").await.is_none() {
        return Err("the live record must still be visible".to_owned());
    }
    Ok(())
}

/// The namespace-only path keeps working.
async fn a_namespace_only_projection_record_can_be_deleted(
    store: &PgliteStore<PgliteTcpTransport>,
) -> Result<(), String> {
    store
        .upsert_graph_projection_record(
            "browser-path",
            "node",
            record(
                "namespace-only-node",
                Map::from_iter([(
                    "namespace".to_owned(),
                    Value::String("browser-path".to_owned()),
                )]),
            ),
        )
        .await
        .map_err(|error| format!("the namespace-only upsert: {error}"))?;

    let mut metadata = Map::from_iter([(
        "namespace".to_owned(),
        Value::String("browser-path".to_owned()),
    )]);
    metadata.insert(
        "lifecycle_status".to_owned(),
        Value::String("tombstoned".to_owned()),
    );
    store
        .upsert_graph_projection_record(
            "browser-path",
            "node",
            record("namespace-only-node", metadata),
        )
        .await
        .map_err(|error| format!("the tombstoned upsert: {error}"))?;

    let deleted = store
        .delete_graph_projection_record("browser-path", "node", "namespace-only-node")
        .await
        .map_err(|error| format!("the namespace-only delete: {error}"))?;
    if !deleted {
        return Err("the namespace-only delete must keep working".to_owned());
    }
    if read_embedding(store, "namespace-only-node").await.is_some() {
        return Err("the deleted record must be gone".to_owned());
    }
    Ok(())
}

/// A canonical write can create and physically delete node and edge records.
async fn canonical_graph_writes_are_kind_aware(
    store: &PgliteStore<PgliteTcpTransport>,
) -> Result<(), String> {
    let node = record(
        "canonical-node",
        Map::from_iter([("kind".to_owned(), Value::String("node".to_owned()))]),
    );
    let edge = record(
        "canonical-edge",
        Map::from_iter([("kind".to_owned(), Value::String("edge".to_owned()))]),
    );

    GraphWriteStore::upsert_graph_record_of_kind(store, "canonical", GraphEntityKind::Node, node)
        .await
        .map_err(|error| format!("canonical node upsert: {error}"))?;
    GraphWriteStore::upsert_graph_record_of_kind(store, "canonical", GraphEntityKind::Edge, edge)
        .await
        .map_err(|error| format!("canonical edge upsert: {error}"))?;

    let nodes = GraphReadStore::graph_records_of_kind(
        store,
        "canonical",
        GraphEntityKind::Node,
        &MetadataFilter::default(),
    )
    .await
    .map_err(|error| format!("canonical node read: {error}"))?;
    if nodes.len() != 1 || nodes[0].id != "canonical-node" {
        return Err("the canonical node write was not scoped by kind".to_owned());
    }

    let deleted = GraphWriteStore::delete_graph_record_of_kind(
        store,
        "canonical",
        GraphEntityKind::Node,
        "canonical-node",
    )
    .await
    .map_err(|error| format!("canonical node delete: {error}"))?;
    if !deleted {
        return Err("the canonical node delete did not delete the live row".to_owned());
    }
    let edges = GraphReadStore::graph_records_of_kind(
        store,
        "canonical",
        GraphEntityKind::Edge,
        &MetadataFilter::default(),
    )
    .await
    .map_err(|error| format!("canonical edge read: {error}"))?;
    if edges.len() != 1 || edges[0].id != "canonical-edge" {
        return Err("the canonical node delete crossed entity kinds".to_owned());
    }
    Ok(())
}

/// The backend-native node index is a scoped projection with its own IDs.
async fn node_index_round_trip_is_scoped(
    store: &PgliteStore<PgliteTcpTransport>,
) -> Result<(), String> {
    let mut first = record(
        "index-first",
        Map::from_iter([("kind".to_owned(), Value::String("alpha".to_owned()))]),
    );
    first.embedding = Some(vec![1.0, 0.0, 0.0]);
    let mut second = record(
        "index-second",
        Map::from_iter([("kind".to_owned(), Value::String("beta".to_owned()))]),
    );
    second.embedding = Some(vec![0.0, 1.0, 0.0]);

    NodeIndexStore::upsert_node_index(store, "search-index", vec![first, second])
        .await
        .map_err(|error| format!("node index upsert: {error}"))?;

    let records = NodeIndexStore::get_node_index(
        store,
        "search-index",
        &["index-first".to_owned(), "index-second".to_owned()],
    )
    .await
    .map_err(|error| format!("node index get: {error}"))?;
    if records.len() != 2 {
        return Err(format!(
            "expected two indexed records, got {}",
            records.len()
        ));
    }

    let matches = NodeIndexStore::query_node_index(
        store,
        "search-index",
        &VectorQuery {
            embedding: vec![1.0, 0.0, 0.0],
            limit: 1,
            metadata: Default::default(),
            metric: Default::default(),
        },
    )
    .await
    .map_err(|error| format!("node index query: {error}"))?;
    if matches.len() != 1 || matches[0].record.id != "index-first" {
        return Err("the node index query did not apply namespace and limit".to_owned());
    }
    Ok(())
}

/// The browser path matrix.
#[tokio::test(flavor = "multi_thread")]
async fn the_pglite_browser_path_matrix() {
    let target = Target::open("matrix").await.expect("the pglite target");
    let store = PgliteStore::new("browser_path", target.transport).expect("the pglite store");
    store.ensure_schema(3).await.expect("the graph schema");

    drop_pgvector(&store).await;

    let mut failures = Vec::new();
    run_case(
        "the_trait_upsert_writes_without_the_pgvector_extension",
        the_trait_upsert_writes_without_the_pgvector_extension(&store),
        &mut failures,
    )
    .await;
    run_case(
        "the_trait_upsert_stores_the_vector_literal_text",
        the_trait_upsert_stores_the_vector_literal_text(&store),
        &mut failures,
    )
    .await;
    run_case(
        "a_scoped_projection_record_can_be_deleted",
        a_scoped_projection_record_can_be_deleted(&store),
        &mut failures,
    )
    .await;
    run_case(
        "deleting_a_live_projection_record_does_nothing",
        deleting_a_live_projection_record_does_nothing(&store),
        &mut failures,
    )
    .await;
    run_case(
        "a_namespace_only_projection_record_can_be_deleted",
        a_namespace_only_projection_record_can_be_deleted(&store),
        &mut failures,
    )
    .await;
    run_case(
        "canonical_graph_writes_are_kind_aware",
        canonical_graph_writes_are_kind_aware(&store),
        &mut failures,
    )
    .await;
    run_case(
        "node_index_round_trip_is_scoped",
        node_index_round_trip_is_scoped(&store),
        &mut failures,
    )
    .await;

    if let Some(server) = target.server {
        server.stop();
    }
    assert!(
        failures.is_empty(),
        "{} browser path case(s) failed: {}",
        failures.len(),
        failures.join(", ")
    );
}

/// Run one case and record its outcome without aborting the matrix.
async fn run_case(
    name: &str,
    outcome: impl std::future::Future<Output = Result<(), String>> + Send,
    failures: &mut Vec<String>,
) {
    match outcome.await {
        Ok(()) => println!("PASS  {name}"),
        Err(reason) => {
            println!("FAIL  {name} -> {reason}");
            failures.push(name.to_owned());
        }
    }
}

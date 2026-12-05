#![cfg(feature = "native")]

//! Native durability and atomicity matrix for the PGlite backend.
//!
//! The matrix separates the two layers that are often confused:
//!
//!   * PostgreSQL transaction atomicity is a server side guarantee. It holds
//!     for the socket transport and for the browser transport, because both
//!     talk to a real Postgres.
//!   * Browser storage durability is a different guarantee. It depends on the
//!     PGlite write ahead log, the flush behaviour of the browser storage and
//!     the moment the database process is terminated.
//!
//! Every case runs against a real PGlite server with a persistent data
//! directory, so the reload and the abrupt termination cases can restart the
//! database and observe what survived.

use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use kogwistar_store::{
    EventReadStore, EventWriteStore, GraphProjectionRead, GraphProjectionWriteStore, GraphRecord,
    GraphScope, MetadataFilter, NewEntityEvent,
};
use kogwistar_store_pglite::store::PgliteStore;
use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::transport::tcp::PgliteTcpTransport;
use kogwistar_store_pglite::{graph_projection_records_statement, graph_record_from_row};
use serde_json::{Map, Value};

/// One port per case, because the cases run concurrently and every case
/// owns its own PGlite server.
const COMMIT_PORT: u16 = 18992;
const ROLLBACK_PORT: u16 = 18993;
const RELOAD_PORT: u16 = 18994;
const ABRUPT_PORT: u16 = 18995;

/// The PGlite socket server used by the matrix.
struct PgliteServer {
    child: Child,
    port: u16,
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
        let server = Self { child, port };
        server.wait_until_ready(port);
        Some(server)
    }

    fn wait_until_ready(&self, port: u16) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if TcpStream::connect(("127.0.0.1", port)).is_ok() {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    fn stop(mut self) {
        let port = self.port;
        let _ = self.child.kill();
        let _ = self.child.wait();
        wait_until_port_free(port);
    }

    fn terminate(self) {
        // The same as `stop`, but named for the abrupt termination case.
        self.stop();
    }
}

/// Wait until the port is free again, so a restart does not race the dying
/// process.
fn wait_until_port_free(port: u16) {
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_err() {
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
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
    let path = std::env::temp_dir().join(format!("pglite-durability-{label}-{unique}"));
    std::fs::create_dir_all(&path).expect("temporary data directory");
    path
}

fn dsn(port: u16) -> String {
    format!("host=127.0.0.1 port={port} user=postgres password=postgres dbname=postgres")
}

async fn store(port: u16) -> PgliteStore<PgliteTcpTransport> {
    // A server that is still recovering from an abrupt termination accepts a
    // TCP connection before it can answer a query, so the readiness check is a
    // real statement rather than a socket probe.
    for attempt in 0..120 {
        match PgliteTcpTransport::connect(&dsn(port)).await {
            Ok(transport) => {
                let store = PgliteStore::new("pglite_durability", transport).expect("store");
                match store.ensure_schema(3).await {
                    Ok(()) => return store,
                    Err(error) => {
                        if attempt < 3 {
                            eprintln!("attempt {attempt}: schema is not ready: {error}");
                        }
                    }
                }
            }
            Err(error) => {
                if attempt < 3 {
                    eprintln!("attempt {attempt}: connect failed: {error}");
                }
            }
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    panic!("the PGlite server did not become ready on port {port}");
}

fn scope() -> GraphScope {
    GraphScope {
        namespace: "durability".to_owned(),
        workspace_id: Some("durability".to_owned()),
        graph_space: Some("curated_kg".to_owned()),
    }
}

fn record(id: &str, embedding: Option<Vec<f32>>) -> GraphRecord {
    let mut metadata = Map::new();
    metadata.insert(
        "namespace".to_owned(),
        Value::String("durability".to_owned()),
    );
    metadata.insert(
        "workspace_id".to_owned(),
        Value::String("durability".to_owned()),
    );
    metadata.insert(
        "graph_space".to_owned(),
        Value::String("curated_kg".to_owned()),
    );
    GraphRecord {
        id: id.to_owned(),
        document: Some("{}".to_owned()),
        metadata,
        embedding,
    }
}

fn event(event_id: &str, entity_id: &str) -> NewEntityEvent {
    NewEntityEvent {
        event_id: event_id.to_owned(),
        entity_kind: "node".to_owned(),
        entity_id: entity_id.to_owned(),
        op: "ADD".to_owned(),
        payload: serde_json::json!({"label": entity_id}),
    }
}

async fn read_record(store: &PgliteStore<PgliteTcpTransport>, id: &str) -> Option<GraphRecord> {
    let read = GraphProjectionRead {
        scope: scope(),
        table: "gke_nodes".to_owned(),
        ids: Some(vec![id.to_owned()]),
        metadata: MetadataFilter::default(),
        limit: 10,
    };
    let statement =
        graph_projection_records_statement(&store.tables().schema, &read).expect("statement");
    let rows = store
        .transport()
        .query(&statement)
        .await
        .expect("read")
        .iter()
        .map(graph_record_from_row)
        .collect::<Result<Vec<_>, _>>()
        .expect("records");
    rows.into_iter().next()
}

async fn a_committed_group_writes_the_node_the_event_and_the_embedding() {
    let Some(server) = PgliteServer::start(&temporary_data_dir("commit"), COMMIT_PORT) else {
        eprintln!("environment-blocked: the PGlite server dependencies are not installed");
        return;
    };
    let store = store(COMMIT_PORT).await;

    store
        .in_transaction(|store| {
            Box::pin(async move {
                store
                    .upsert_graph_projection_record(
                        "durability",
                        "node",
                        record("node-atomic", Some(vec![1.0, 0.0, 0.0])),
                    )
                    .await?;
                store
                    .append_entity_event("durability", event("event-atomic", "node-atomic"))
                    .await?;
                Ok(())
            })
        })
        .await
        .expect("the group commits");

    let stored = read_record(&store, "node-atomic").await;
    assert!(stored.is_some(), "the node is visible after the commit");
    assert_eq!(
        stored.expect("node").embedding,
        Some(vec![1.0, 0.0, 0.0]),
        "the embedding is part of the committed group"
    );
    assert_eq!(
        store.latest_event_seq("durability").await.expect("seq"),
        1,
        "the event is part of the committed group"
    );

    server.stop();
}

async fn a_rolled_back_group_leaves_no_partial_write() {
    let Some(server) = PgliteServer::start(&temporary_data_dir("rollback"), ROLLBACK_PORT) else {
        eprintln!("environment-blocked: the PGlite server dependencies are not installed");
        return;
    };
    let store = store(ROLLBACK_PORT).await;

    let outcome = store
        .in_transaction(|store| {
            Box::pin(async move {
                store
                    .upsert_graph_projection_record(
                        "durability",
                        "node",
                        record("node-rolled-back", Some(vec![0.0, 1.0, 0.0])),
                    )
                    .await?;
                store
                    .append_entity_event(
                        "durability",
                        event("event-rolled-back", "node-rolled-back"),
                    )
                    .await?;
                Err::<(), _>(kogwistar_store::StoreError::Backend {
                    backend: "durability".to_owned(),
                    message: "the group fails on purpose".to_owned(),
                })
            })
        })
        .await;
    assert!(outcome.is_err(), "the group fails");

    assert!(
        read_record(&store, "node-rolled-back").await.is_none(),
        "the rolled back node is not visible"
    );
    assert_eq!(
        store.latest_event_seq("durability").await.expect("seq"),
        0,
        "the rolled back event did not advance the sequence"
    );

    server.stop();
}

async fn a_reload_keeps_the_committed_group() {
    let data_dir = temporary_data_dir("reload");
    let Some(server) = PgliteServer::start(&data_dir, RELOAD_PORT) else {
        eprintln!("environment-blocked: the PGlite server dependencies are not installed");
        return;
    };
    {
        let store = store(RELOAD_PORT).await;
        store
            .in_transaction(|store| {
                Box::pin(async move {
                    store
                        .upsert_graph_projection_record(
                            "durability",
                            "node",
                            record("node-reload", Some(vec![0.0, 0.0, 1.0])),
                        )
                        .await?;
                    store
                        .append_entity_event("durability", event("event-reload", "node-reload"))
                        .await?;
                    Ok(())
                })
            })
            .await
            .expect("the group commits");
    }
    server.stop();

    // Restart the database over the same data directory.
    let Some(server) = PgliteServer::start(&data_dir, ABRUPT_PORT) else {
        eprintln!("environment-blocked: the PGlite server dependencies are not installed");
        return;
    };
    let store = store(ABRUPT_PORT).await;
    let stored = read_record(&store, "node-reload").await;
    assert!(stored.is_some(), "the node survived the reload");
    assert_eq!(stored.expect("node").embedding, Some(vec![0.0, 0.0, 1.0]));
    assert_eq!(store.latest_event_seq("durability").await.expect("seq"), 1);
    server.stop();
}

async fn an_abrupt_termination_keeps_the_committed_group() {
    let data_dir = temporary_data_dir("abrupt");
    let Some(server) = PgliteServer::start(&data_dir, RELOAD_PORT) else {
        eprintln!("environment-blocked: the PGlite server dependencies are not installed");
        return;
    };
    {
        let store = store(RELOAD_PORT).await;
        store
            .in_transaction(|store| {
                Box::pin(async move {
                    store
                        .upsert_graph_projection_record(
                            "durability",
                            "node",
                            record("node-abrupt", Some(vec![1.0, 1.0, 0.0])),
                        )
                        .await?;
                    store
                        .append_entity_event("durability", event("event-abrupt", "node-abrupt"))
                        .await?;
                    Ok(())
                })
            })
            .await
            .expect("the group commits");
    }
    // The database process dies without a clean shutdown.
    server.terminate();

    let Some(server) = PgliteServer::start(&data_dir, ABRUPT_PORT) else {
        eprintln!("environment-blocked: the PGlite server dependencies are not installed");
        return;
    };
    let store = store(ABRUPT_PORT).await;
    let stored = read_record(&store, "node-abrupt").await;
    assert!(
        stored.is_some(),
        "the committed node survived the abrupt termination"
    );
    assert_eq!(store.latest_event_seq("durability").await.expect("seq"), 1);
    server.stop();
}

/// The durability matrix.
///
/// The cases run in one test and in order: every case owns a PGlite server,
/// and several WebAssembly Postgres instances at the same time exhaust the
/// runner, so the matrix is deliberately sequential.
#[tokio::test]
async fn the_durability_matrix() {
    a_committed_group_writes_the_node_the_event_and_the_embedding().await;
    a_rolled_back_group_leaves_no_partial_write().await;
    a_reload_keeps_the_committed_group().await;
    an_abrupt_termination_keeps_the_committed_group().await;
}

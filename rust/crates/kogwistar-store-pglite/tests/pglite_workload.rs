#![cfg(feature = "native")]

//! Native integration test for the default workflow graph workload.
//!
//! This loads the real kogwistar workflow design graph fixture into a PGlite
//! database over the Postgres wire protocol, reads it back, and checks the
//! graph is internally consistent. The browser runs the same workload through
//! the wasm-bindgen transport, so the two paths assert the same behaviour.
//!
//! It needs a PGlite socket server:
//!
//! ```text
//! cd scripts/pglite && npm install && node server.mjs
//! PGLITE_DSN="host=127.0.0.1 port=5432 user=postgres password=postgres dbname=postgres" \
//!   cargo test -p kogwistar-store-pglite --features native --test pglite_workload
//! ```

use kogwistar_store_pglite::transport::PgliteTransport;
use kogwistar_store_pglite::transport::tcp::PgliteTcpTransport;
use kogwistar_store_pglite::workload::run_workflow_graph_workload;

#[tokio::test]
async fn default_workflow_graph_round_trips_and_is_consistent()
-> Result<(), Box<dyn std::error::Error>> {
    let Ok(dsn) = std::env::var("PGLITE_DSN") else {
        eprintln!("environment-blocked: PGLITE_DSN is not set; this case did not run");
        return Ok(());
    };
    let transport = PgliteTcpTransport::connect(&dsn).await?;
    transport
        .exec("DROP SCHEMA IF EXISTS pglite_workload CASCADE")
        .await?;
    let report = run_workflow_graph_workload(&transport, "pglite_workload").await?;

    assert_eq!(report.workflow_id, "wf-graph-contract");
    assert_eq!(report.nodes_loaded, 2);
    assert_eq!(report.edges_loaded, 1);
    assert_eq!(
        report.node_ids,
        vec!["finish".to_owned(), "start".to_owned()]
    );
    assert_eq!(report.edge_id, "start-finish");
    assert_eq!(report.edge_source_ids, vec!["start".to_owned()]);
    assert_eq!(report.edge_target_ids, vec!["finish".to_owned()]);
    assert_eq!(report.edge_relation, "wf_next");
    assert!(
        report.endpoints_resolve,
        "edge endpoints must resolve to loaded nodes"
    );
    assert!(
        !report.edge_is_hyperedge,
        "a two-endpoint edge is not a hyperedge"
    );
    assert!(
        report.edge_evidence_accepted,
        "the edge must be groundable as evidence"
    );
    assert!(
        report.missing_evidence_rejected,
        "unknown evidence must be rejected"
    );
    assert!(
        report.consistent,
        "the workflow graph must round trip consistently"
    );
    Ok(())
}

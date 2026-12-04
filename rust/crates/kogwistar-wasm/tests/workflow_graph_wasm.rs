#![allow(deprecated)]
//! WASM-bindgen integration tests for the kogwistar core WASM crate over PGlite.
//!
//! These tests run in a browser via `wasm-bindgen-test-runner`. They exercise
//! the shared kogwistar store and workload against an in-page PGlite instance,
//! proving the same graph operations produce the same results in WASM as in
//! the native Postgres path.

use kogwistar_wasm::{
    bind_database, database_bound, module_marker, run_workflow_graph_workload, server_version,
};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;
use wasm_bindgen_test::*;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_dedicated_worker);

/// Expose a mock PGlite instance to JavaScript for test binding.
///
/// The browser test harness must define a global `mockPglite` object with
/// `query` and `exec` methods before these tests run.
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = mockPglite)]
    static MOCK_PGLITE: js_sys::Object;
}

#[wasm_bindgen_test]
fn module_marker_returns_crate_name() {
    let marker = module_marker();
    assert_eq!(marker, "kogwistar-wasm");
}

#[wasm_bindgen_test]
fn database_bound_starts_false() {
    assert!(!database_bound());
}

#[wasm_bindgen_test]
async fn bind_database_and_workflow_graph_workload() {
    // Bind the mock PGlite instance exposed by the test harness.
    assert!(bind_database(JsValue::from(MOCK_PGLITE.clone())).is_ok());
    assert!(database_bound());

    // Run the default workflow graph workload against the bound PGlite.
    let result = run_workflow_graph_workload("pglite_poc".to_owned())
        .await
        .expect("workflow graph workload should succeed");

    // The result should be a serialized WorkflowGraphSummary object.
    let summary: js_sys::Object = result
        .dyn_into()
        .expect("workload result should be a JS object");

    // Verify the consistent flag is true (graph is internally consistent).
    let consistent = js_sys::Reflect::get(&summary, &"consistent".into())
        .expect("summary should have consistent field")
        .as_bool()
        .expect("consistent should be a boolean");
    assert!(consistent, "workflow graph should be consistent");

    // Verify executed_by is "rust-wasm".
    let executed_by = js_sys::Reflect::get(&summary, &"executed_by".into())
        .expect("summary should have executed_by field")
        .as_string()
        .expect("executed_by should be a string");
    assert_eq!(executed_by, "rust-wasm");

    // Verify nodes and edges were loaded.
    let nodes_loaded = js_sys::Reflect::get(&summary, &"nodes_loaded".into())
        .expect("summary should have nodes_loaded field")
        .as_f64()
        .expect("nodes_loaded should be a number");
    assert!(nodes_loaded > 0.0, "should load at least one node");

    let edges_loaded = js_sys::Reflect::get(&summary, &"edges_loaded".into())
        .expect("summary should have edges_loaded field")
        .as_f64()
        .expect("edges_loaded should be a number");
    assert!(edges_loaded > 0.0, "should load at least one edge");

    // Verify endpoints resolve and evidence checks pass.
    let endpoints_resolve = js_sys::Reflect::get(&summary, &"endpoints_resolve".into())
        .expect("summary should have endpoints_resolve field")
        .as_bool()
        .expect("endpoints_resolve should be a boolean");
    assert!(
        endpoints_resolve,
        "edge endpoints should resolve to loaded nodes"
    );

    let edge_evidence_accepted = js_sys::Reflect::get(&summary, &"edge_evidence_accepted".into())
        .expect("summary should have edge_evidence_accepted field")
        .as_bool()
        .expect("edge_evidence_accepted should be a boolean");
    assert!(
        edge_evidence_accepted,
        "proposal citing visible edge evidence should be accepted"
    );

    let missing_evidence_rejected =
        js_sys::Reflect::get(&summary, &"missing_evidence_rejected".into())
            .expect("summary should have missing_evidence_rejected field")
            .as_bool()
            .expect("missing_evidence_rejected should be a boolean");
    assert!(
        missing_evidence_rejected,
        "proposal citing missing edge evidence should be rejected"
    );
}

#[wasm_bindgen_test]
async fn server_version_returns_version_string() {
    // Requires database_bound to be true from previous test.
    assert!(
        database_bound(),
        "database must be bound for server_version"
    );

    let version = server_version()
        .await
        .expect("server_version should succeed");
    assert!(!version.is_empty(), "server version should not be empty");
}

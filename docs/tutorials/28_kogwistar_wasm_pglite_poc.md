# WASM PGlite Proof of Concept - kogwistar-wasm (core layer)

End-to-end core kogwistar store over PGlite in WebAssembly: browser binds an in-page PGlite instance, Rust drives the store (graph projections, vector queries, entity events) compiled to WebAssembly. This is the **core layer** of the WASM application layering; `kogwistar-llm-wiki-wasm` (application layer) builds MCP + LLM on top.

## Scope

This tutorial covers the `kogwistar-wasm` crate under `kogwistar/rust/crates/kogwistar-wasm/`. It is a core kogwistar crate that:

- binds an in-page PGlite instance via wasm-bindgen,
- runs the shared kogwistar workflow graph workload against it,
- runs a graph projection round trip (write node with embedding, read back, pgvector cosine query),
- exposes the core store contract to JavaScript.

The JavaScript on the page only creates the PGlite instance and hands it to this module. A separate application-layer crate, `kogwistar-llm-wiki-wasm` (in the `kogwistar-llm-wiki` repo), adds an in-memory MCP gateway and browser `fetch` LLM calls on top of the same shared store contract.

## Prerequisites

- Rust toolchain 1.91+ with `wasm32-unknown-unknown` target installed:
  `rustup target add wasm32-unknown-unknown`
- A modern browser (Chrome/Firefox/Edge) with JavaScript enabled.
- A local HTTP server to serve the crate output (browsers block `fetch` and wasm instantiation from `file://`).

## Build

From `kogwistar/rust/`:

    cargo build --target wasm32-unknown-unknown -p kogwistar-wasm

Output lands in `kogwistar/rust/target/wasm32-unknown-unknown/debug/`:

- `kogwistar_wasm.wasm` — raw compiled WebAssembly module

Generate the JS glue and split wasm with the wasm-bindgen CLI (install once:
cargo install wasm-bindgen-cli --version ^0.2):

    wasm-bindgen kogwistar/rust/target/wasm32-unknown-unknown/debug/kogwistar_wasm.wasm --out-dir kogwistar/rust/target/wasm32-unknown-unknown/debug --target web

Output lands in `kogwistar/rust/target/wasm32-unknown-unknown/debug/`:

- `kogwistar_wasm.js` — wasm-bindgen glue
- `kogwistar_wasm_bg.wasm` — compiled WebAssembly module (split by wasm-bindgen)

## CI gates

Run the same checks CI runs on the workspace:

    cargo fmt --all -- --check
    cargo clippy --target wasm32-unknown-unknown -p kogwistar-wasm --all-targets -- -D warnings
    cargo build --target wasm32-unknown-unknown -p kogwistar-wasm

`cargo test --workspace` also runs in CI but the `wasm_bindgen_test` integration tests cannot execute on a headless Windows runner; they require a browser via `wasm-bindgen-test-runner` (see "Running the wasm-bindgen tests").

## JS API reference

All functions are async unless noted. Call them on the module instance returned by wasm-bindgen init.

| Function | Signature | Purpose |
|---|---|---|
| `bind_database` | `(database: JsValue) -> Result<(), JsValue>` | Bind the in-page PGlite instance object. Sync. |
| `database_bound` | `() -> bool` | Report whether a PGlite database is bound. Sync. |
| `module_marker` | `() -> String` | Return the crate name `kogwistar-wasm`. Sync. |
| `server_version` | `() -> Promise<Result<String, JsValue>>` | Ask the bound PGlite for its server version (`SELECT version()`). |
| `run_workflow_graph_workload` | `(schema: String) -> Promise<Result<JsValue, JsValue>>` | Load the default workflow graph, read it back, and check graph consistency. Returns a `WorkflowGraphSummary`. |
| `run_graph_demo` | `(schema: String) -> Promise<Result<JsValue, JsValue>>` | Write a node projection with embedding, read it back, run pgvector cosine query. Returns a `GraphDemoSummary`. |

### WorkflowGraphSummary fields

Returned by `run_workflow_graph_workload`, serialized from the shared Rust `WorkflowGraphReport` in `kogwistar-store-pglite`:

| Field | Type | Meaning |
|---|---|---|
| `executed_by` | `rust-wasm` | Marker that the workload ran in the Rust/WASM core path. |
| `workflow_id` | `string` | The loaded workflow graph id. |
| `nodes_loaded` | `number` | Node projections written and read back. |
| `edges_loaded` | `number` | Edge projections written and read back. |
| `node_ids` | `string[]` | Node identifiers read back from the database. |
| `edge_id` | `string` | The edge identifier read back. |
| `edge_source_ids` | `string[]` | Edge source endpoints read back. |
| `edge_target_ids` | `string[]` | Edge target endpoints read back. |
| `edge_relation` | `string` | The edge relation read back. |
| `endpoints_resolve` | `boolean` | Every edge endpoint resolves to a loaded node. |
| `edge_is_hyperedge` | `boolean` | The loaded edge is classified as a hyperedge. |
| `edge_evidence_accepted` | `boolean` | A proposal citing the edge as grounding evidence was accepted. |
| `missing_evidence_rejected` | `boolean` | A proposal citing an unknown identifier was rejected. |
| `consistent` | `boolean` | Every consistency check held (the overall pass flag). |

### GraphDemoSummary fields

Returned by `run_graph_demo`:

| Field | Type | Meaning |
|---|---|---|
| `executed_by` | `rust-wasm` | Marker that the demo ran in the Rust/WASM core path. |
| `schema` | `string` | The schema the demo wrote into. |
| `projections_read_back` | `number` | Projection rows read back after the write. |
| `projection_ids` | `string[]` | IDs of projections read back. |
| `vector_matches` | `object[]` | Ranked pgvector cosine matches (`{id, distance}`). |

## Browser test harness

`kogwistar/rust/crates/kogwistar-wasm/tests/browser_test.html` is a self-contained browser harness:

1. Loads PGlite from CDN (`https://unpkg.com/@electric-sql/pglite@latest/dist/index.min.js`).
2. Creates an in-page PGlite instance and exposes it as `mockPglite`.
3. Loads the compiled WASM module (`kogwistar_wasm.js` / `kogwistar_wasm_bg.wasm`).
4. Provides four buttons:
   - **Load WASM** — initialises the wasm-bindgen module.
   - **Bind database** — calls `bind_database` with the PGlite instance.
   - **Run workload** — calls `run_workflow_graph_workload(`pglite_poc`)` and logs the `WorkflowGraphSummary`.
   - **Server version** — calls `server_version()` and logs the version string.
5. Results are printed to the `#results` div with `pass`/`fail` styling.

Serve the crate output directory with a local HTTP server and open `browser_test.html`. All four buttons should report `pass`.

## Running the wasm-bindgen tests

The integration tests in `tests/workflow_graph_wasm.rs` use `wasm-bindgen-test` and run in a browser via `wasm-bindgen-test-runner`. They cannot execute on a headless Windows runner.

    wasm-bindgen-test-runner --chrome kogwistar/rust/crates/kogwistar-wasm/tests

or, for Firefox:

    wasm-bindgen-test-runner --firefox kogwistar/rust/crates/kogwistar-wasm/tests

The tests assert:

- `module_marker` returns `kogwistar-wasm`.
- `database_bound` starts `false`.
- After `bind_database` with the harness `mockPglite`, `run_workflow_graph_workload` returns a summary with `consistent` true, `executed_by` `rust-wasm`, `nodes_loaded > 0`, `edges_loaded > 0`, `endpoints_resolve` true, `edge_evidence_accepted` true, and `missing_evidence_rejected` true.
- `server_version` returns a non-empty version string.


## Proof of operation

Follow these steps to prove the core WASM path is working end to end, from
browser binding to in-page PGlite, all in Rust compiled to WebAssembly.

### 1. Build produces the expected artifacts

From `kogwistar/rust/`:

    cargo build --target wasm32-unknown-unknown -p kogwistar-wasm

This produces `kogwistar_wasm.wasm` (raw module). Generate the JS glue
and split wasm with the wasm-bindgen CLI (install once:
cargo install wasm-bindgen-cli --version ^0.2):

    wasm-bindgen kogwistar/rust/target/wasm32-unknown-unknown/debug/kogwistar_wasm.wasm --out-dir kogwistar/rust/target/wasm32-unknown-unknown/debug --target web

Proof: `kogwistar/rust/target/wasm32-unknown-unknown/debug/` contains both:

- `kogwistar_wasm.js` — wasm-bindgen glue
- `kogwistar_wasm_bg.wasm` — compiled WebAssembly module (split by wasm-bindgen)

### 2. Serve and open the browser harness

Serve the output directory with any local HTTP server:

    python -m http.server 8000 --directory kogwistar/rust/target/wasm32-unknown-unknown/debug

Open `http://localhost:8000/kogwistar-wasm/tests/browser_test.html` (adjust the
path to where you place `browser_test.html`).

### 3. Four-button proof sequence

Click the buttons in order and confirm each reports `pass`:

| Step | Button | What it proves |
|---|---|---|
| 1 | **Load WASM** | wasm-bindgen module initialises and the .wasm binary instantiates. |
| 2 | **Bind database** | `bind_database` accepts the in-page PGlite instance; `database_bound` becomes true. |
| 3 | **Run workload** | `run_workflow_graph_workload(`pglite_poc`)` runs the shared kogwistar SQL workload against PGlite and returns a `WorkflowGraphSummary`. |
| 4 | **Server version** | `server_version()` issues `SELECT version()` across the wasm-bindgen boundary and returns a non-empty version string. |

Expected `WorkflowGraphSummary` fields:

- `executed_by` == `rust-wasm`
- `consistent` == `true`
- `nodes_loaded` > 0
- `edges_loaded` > 0
- `endpoints_resolve` == `true`
- `edge_evidence_accepted` == `true`
- `missing_evidence_rejected` == `true`

`consistent: true` is the end-to-end proof: the workflow graph loaded, every edge endpoint resolved to a loaded node, a proposal citing visible edge evidence was accepted, and one citing an unknown id was rejected — all executed by Rust in WASM.

### 4. Graph demo proof (optional)

If your harness exposes `run_graph_demo`, confirm `projections_read_back` > 0 and
`vector_matches` contains ranked pgvector cosine matches. This proves graph projection
write → read → vector query works in WASM.

### 5. Inspect with browser DevTools

- **Console**: confirm `pass`/`fail` lines and no red errors.
- **Network**: confirm `kogwistar_wasm_bg.wasm` fetched with HTTP 200.
- **Application → Storage**: PGlite IndexedDB-backed files created in the browser origin.

### 6. Run the CI gates locally

    cargo fmt --all -- --check
    cargo clippy --target wasm32-unknown-unknown -p kogwistar-wasm --all-targets -- -D warnings
    cargo build --target wasm32-unknown-unknown -p kogwistar-wasm

All three must complete with exit code 0.

### What constitutes proof

The core PGlite POC is proven working when all of the following hold:

- The .js and .wasm artifacts build without errors.
- All four harness buttons report `pass` in the browser.
- `consistent` is `true` in the `WorkflowGraphSummary`.
- `server_version()` returns a non-empty string.
- The three CI gates pass locally.

## Python/Rust parity

The WASM core path runs the **same shared SQL** as the native Rust/Postgres backend via `kogwistar-store-pglite`:

- `run_workflow_graph_workload` is shared and identical across native Postgres, PGlite, and WASM/PGlite.
- Statement SQL, conflict target, and row decoding are shared; only the transport differs (`PgliteWasmTransport` sends calls across the wasm-bindgen boundary to the in-page PGlite).
- `PgliteTransport` trait (`query`/`exec`) is the same trait implemented by the native Postgres client and the WASM transport.

There is no Python equivalent of this browser crate; parity is between the WASM/Rust core path and the native Rust/Postgres path, both driven by the same `kogwistar-store-pglite` workload.

## Application layering

`kogwistar-wasm` is the **core layer**: raw store/graph/vector operations over PGlite.

`kogwistar-llm-wiki-wasm` (in `kogwistar-llm-wiki/rust/crates/kogwistar-llm-wiki-wasm/`) is the **application layer**: it binds PGlite, runs the same shared workflow graph workload, and adds an in-memory MCP gateway (`query`, `search`, `source`, `status`, `ingest`, `memory_capture`, `memory_recall`) plus `call_llm` via the browser `fetch` API. Both layers share the `kogwistar-store-pglite` workload contract, so the same graph operations produce the same results in core and application layers.

## Related links

- Crate: `kogwistar/rust/crates/kogwistar-wasm/`
- Browser harness: `kogwistar/rust/crates/kogwistar-wasm/tests/browser_test.html`
- Integration tests: `kogwistar/rust/crates/kogwistar-wasm/tests/workflow_graph_wasm.rs`
- Shared workload contract: `kogwistar/rust/crates/kogwistar-store-pglite/src/workload.rs`
- Application layer: `kogwistar-llm-wiki/rust/crates/kogwistar-llm-wiki-wasm/`

## CI reminder

Watch GitHub CI results after every push; do not push and forget. The `rust` CI job runs `cargo fmt --all -- --check`, `cargo test --workspace --all-targets --locked`, and `cargo clippy --workspace --all-targets --locked -- -D warnings`.

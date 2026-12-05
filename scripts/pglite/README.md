# PGlite browser proof of concept

Goal: run a real part of the **kogwistar core Rust** as **WebAssembly inside a
browser**, driving an **in-page PGlite** database (Postgres compiled to
WebAssembly) with **pgvector** enabled — end to end, in the browser.

The JavaScript on the page does two things only: create the PGlite instance,
and hand it to the Rust module. The schema, the SQL, the graph write, the
read-back, the vector query and the proposal grounding are all produced by Rust.

## Layers

| Layer | Crate | Where it runs |
|---|---|---|
| Postgres engine | PGlite 0.6.1 — Postgres 19.0 on `wasm32-unknown-emscripten` | in the browser |
| Kogwistar SQL contract | `kogwistar-store-sql` | shared by every backend |
| Kogwistar PGlite store | `kogwistar-store-pglite` | native-safe, no `wasm-bindgen` |
| Browser transport | `kogwistar-wasm` | the browser, via `wasm-bindgen` |

The schema is **pgvector optional**: Postgres keeps `CREATE EXTENSION vector`
and `embedding vector(n) NULL`, while PGlite creates `embedding TEXT NULL`
because PGlite does not ship the extension. The PGlite vector query degrades
to an id-ordered result with a zero distance.

## Why the SQL cannot drift

`kogwistar-store-sql` owns the canonical kogwistar SQL: the meta-store
schema, the graph projection schema, the scoped identity indexes, the graph
scope filters, the identifier rules, the vector literal and the graph record
decoding. It was extracted from `kogwistar-store-postgres` **verbatim**, and
the Postgres backend now calls it. The PGlite backend calls the same code.

That is the parity guarantee: the browser and the native Postgres path cannot
execute different SQL, because there is only one copy of it. The only thing
that differs is the transport that carries the statements to the database.

## What the browser proof does

`run_workflow_graph_workload` loads the **real** kogwistar workflow design
graph fixture (`contracts/golden/workflow-design-graph-http-v1.json`) into the
database, reads it back through the ordinary read contract, and checks the
graph is internally consistent:

- both nodes and the edge are written and read back;
- every edge endpoint resolves to a loaded node;
- the edge relation survives the round trip;
- the edge is classified as a regular edge, not a hyperedge;
- **a proposal citing the loaded edge as grounding evidence is accepted**;
- a proposal citing an unknown identifier is rejected.

`run_graph_demo` additionally writes a node projection with an embedding, reads
it back, and runs the vector query. Running it twice
exercises the scoped identity conflict/update path.

## Build and run

### Interactive TUI

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File rust/test-wasm-poc-tui.ps1
```

The TUI lives in the core repository and never references a downstream
application. It shows the artifact status first (`built`, `served`, `stale`)
and offers:

| Option | Action |
| ------ | ------ |
| 1 | Build, reusing the current artifacts when they are up to date |
| 2 | Force a rebuild |
| 3 | Copy the build artifacts next to `browser_test.html` |
| 4 | Start the HTTP server on port 8000 |
| 5 | Open the proof page in the default browser |
| 6 | Full pipeline: build, serve, open |
| 0 | Exit |

### One-shot script

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File rust/test-wasm-poc.ps1
```

| Parameter | Effect |
| --------- | ------ |
| `-SkipBuild` | Never build. Reuse whatever artifacts are present and warn if they are missing. |
| `-ForceBuild` | Rebuild even when the artifacts are current. |
| `-NoBrowser` | Do not open a browser tab. |
| `-NoServe` | Build and copy only. |
| `-Port` | Port for the proof page (default 8000). |

A build runs only when it is needed: the artifact is missing, or a watched
source file is newer than the artifact. The wasm-bindgen CLI is installed per
version under `rust/.tools/`, so the pinned version never replaces another
crate's version.

### Node tooling

```bash
cd scripts/pglite
npm install
npm run build:wasm       # cargo + the pinned wasm-bindgen CLI -> browser/pkg
npm run test:browser     # playwright: the end-to-end browser proof
```

The browser proof needs a Chromium or Firefox build; set `PLAYWRIGHT_MODULE`
if the Playwright package is not resolvable from this directory.

## What the browser proof asserts

`browser/verify.mjs` serves the page and the PGlite/pgvector assets locally,
drives it with Playwright, and asserts facts that can only be true if the
kogwistar Rust really ran as WebAssembly and really called the in-page PGlite
database:

| Check | What it rules out |
|---|---|
| `kogwistar rust wasm module loaded` | a JavaScript-only reimplementation |
| `rust bound the pglite database` | a page that never crossed the boundary |
| `rust queried the database over wasm-bindgen` | JavaScript issuing the query instead of Rust |
| `server is a WebAssembly Postgres` | a real native Postgres behind the socket |
| `ran in a browser realm` | the page really being Node |
| `workflow graph loaded` / `identifiers round tripped` | a demo that skips the real graph |
| `edge endpoints resolve to loaded nodes` | a broken graph |
| `the loaded edge can ground a proposal as evidence` | node-only grounding |
| `a proposal citing unknown evidence is rejected` | an accept-anything validator |
| `the scoped identity conflict/update path works` | a happy-path-only claim |
| `graph vector query returned the stored projection` | a fake similarity result |
| **negative control: blocking the kogwistar wasm stops the Rust path** | a silent JavaScript fallback |
| **negative control: failure happened while loading the kogwistar wasm** | an unrelated failure being counted as the control |
| **negative control: blocking the PGlite wasm stops the page** | a page that never really used the WASM database |

The negative controls are the important ones: **a green page that still passes
when the kogwistar wasm is blocked proves nothing.** The verifier aborts the
wasm request and requires the page to fail at the expected stage.

## Native parity test

The same workload runs natively against a PGlite socket server, so the browser
path and the native path assert the same behaviour from the same code:

```bash
cd scripts/pglite && npm install && node server.mjs
PGLITE_DSN="host=127.0.0.1 port=5432 user=postgres password=postgres dbname=postgres" \
  cargo test -p kogwistar-store-pglite --features native --test pglite_workload
```

Without `PGLITE_DSN` the native test reports that it was environment-blocked;
it is never counted as a pass.

## PGlite notes worth keeping

* **PGlite is single-connection by default.** The socket server needs its
  multiplexer (`maxConnections`) before more than one client can connect.
* **Bind parameters are text format, and NULL is NULL.** The statements cast
  their binds (`$3::TEXT::JSONB`, `$4::TEXT::vector`, `$2::TEXT::BIGINT`), so
  every bind is sent as text and a JSON null is sent as SQL null. Sending a
  null as an empty string makes `''::vector` a parse error.
* **`bigint` arrives as a JSON string.** PGlite reports `bigint` columns as
  strings, so integer columns are decoded tolerantly.
* **Event sequences are namespace-local.** The next sequence is one past the
  current maximum for that namespace, which is what the event store does.

## Layout

```
scripts/pglite/
├── package.json          pinned PGlite / pgvector / pglite-socket versions
├── server.mjs            PGlite socket server (Node)
├── browser/
│   ├── index.html        in-page PGlite + the kogwistar wasm module
│   ├── verify.mjs        Playwright verifier with the negative controls
│   └── pkg/              wasm-bindgen output (build artifact)
└── .gitignore
```

Rust side:

```
rust/crates/kogwistar-store-sql/       the shared SQL contract
rust/crates/kogwistar-store-pglite/    PGlite store, workload, native transport
rust/crates/kogwistar-wasm/             wasm-bindgen transport for the browser
rust/wasm-tools.ps1                     shared build and serve helpers
rust/test-wasm-poc.ps1                  one-shot build and serve script
rust/test-wasm-poc-tui.ps1              interactive TUI
```

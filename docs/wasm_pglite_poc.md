# WASM PGlite Proof of Concept (core)

The kogwistar core repository can run its graph store inside a browser on top
of [PGlite](https://pglite.dev), a PostgreSQL build compiled to WebAssembly.
Rust drives the whole path: it builds the shared kogwistar SQL contract, calls
the in-page database across the wasm-bindgen boundary, and decodes the returned
rows into kogwistar contract types. The page only creates the PGlite instance
and hands it to the Rust module.

This proof of concept lives entirely in this repository. It has no dependency
on any downstream application repository.

## Layout

    rust/crates/kogwistar-wasm/          the cdylib and the browser proof page
    rust/crates/kogwistar-wasm/tests/    browser_test.html and the PGlite assets
    rust/wasm-tools.ps1                  shared build/serve helpers
    rust/test-wasm-poc.ps1               one-shot build and serve script
    rust/test-wasm-poc-tui.ps1           interactive TUI

## Proof page

    http://localhost:8000/browser_test.html

The page has four buttons that must be clicked in order:

1. **Load WASM** - loads `kogwistar_wasm.js` and creates the PGlite instance.
2. **Bind database** - hands the PGlite instance to the Rust module.
3. **Run workload** - loads the default workflow graph fixture into the
   database, reads it back through the ordinary read contract, and checks that
   every edge endpoint resolves, the edge relation survives the round trip, a
   proposal citing the edge as grounding evidence is accepted, and one citing an
   unknown id is rejected. The summary reports `consistent: true`.
4. **Server version** - asks PGlite for `SELECT version()`.

Every step must report `pass`. A failure is written with the `fail` class, so
the automated check reads the result class rather than the message text.

## Interactive TUI

    powershell -NoProfile -ExecutionPolicy Bypass -File rust/test-wasm-poc-tui.ps1

Menu:

| Option | Action |
| ------ | ------ |
| 1 | Build, reusing the current artifacts when they are up to date |
| 2 | Force a rebuild |
| 3 | Copy the build artifacts next to `browser_test.html` |
| 4 | Start the HTTP server on port 8000 |
| 5 | Open the proof page in the default browser |
| 6 | Full pipeline: build, serve, open |
| 0 | Exit |

The menu shows the artifact status first: `built`, `served`, `stale` and the
proof page URL.

## One-shot script

    powershell -NoProfile -ExecutionPolicy Bypass -File rust/test-wasm-poc.ps1

| Parameter | Effect |
| --------- | ------ |
| `-SkipBuild` | Never build. Reuse whatever artifacts are present and warn if they are missing. |
| `-ForceBuild` | Rebuild even when the artifacts are current. |
| `-NoBrowser` | Do not open a browser tab. |
| `-NoServe` | Build and copy only. |
| `-Port` | Port for the proof page (default 8000). |

## Why a build is skipped

A build runs only when it is needed:

- The artifact is missing, or
- a watched source file (the crate, its path dependencies, the workspace
  manifest, or the lock file) is newer than the artifact.

Otherwise the existing artifact is reused. `-SkipBuild` suppresses the build
unconditionally and never fails when the artifacts are absent; it reports what
is missing so the next run can build it.

## wasm-bindgen versions

The core lock file pins `wasm-bindgen-cli 0.2.126`. The CLI is installed into
`rust/.tools/wasm-bindgen-0.2.126/` instead of the global cargo directory, so
a downstream repository that pins a different version does not replace it. The
install happens once and is reused afterwards.

## pgvector

PGlite does not ship the `vector` extension, so the PGlite schema uses `TEXT`
embeddings and no `CREATE EXTENSION vector`. The Postgres backend keeps
pgvector: the shared schema builder takes a `use_pgvector` flag and emits
`embedding vector(n) NULL` plus `CREATE EXTENSION IF NOT EXISTS vector` when
it is enabled.

## Tests

    cargo test -p kogwistar-store-pglite

The schema tests cover both variants and assert that every relation the
workload reads exists, including `gke_edge_endpoints`.

## End-to-end browser proof

`scripts/pglite/browser/proof_e2e.mjs` drives the real Rust module in a real
browser against a real PGlite database. The page only creates the database and
hands it to the Rust module.

```bash
cd scripts/pglite
npm ci
npm run build:wasm                 # cargo + the pinned wasm-bindgen CLI
node browser/proof_e2e.mjs         # browser execution
```

The proof runs, in this order:

1. the existing Rust workflow loads the existing graph fixture
   (`contracts/golden/workflow-design-graph-http-v1.json`) and checks that the
   graph is internally consistent,
2. the raw records are inspected for their provenance and lifecycle metadata,
3. one reader receives a private ACL grant and the shared ACL filter decides
   what that reader and an unauthorized principal can see,
4. a revision with an embedding and its event are committed inside one
   transaction,
5. the shared vector query returns the stored projections,
6. the page is reloaded and the committed revision is still there.

Every step calls the existing core functions: the shared SQL statements, the
shared record decoding, the shared ACL filter and the shared vector query. The
proof adds no graph logic of its own.

The native side runs the same durable statements over the socket transport:

```bash
cd rust
cargo test -p kogwistar-store-pglite --features native --test pglite_workload
cargo test -p kogwistar-store-pglite --features native --test pglite_durability
```

The durability matrix separates the two layers that are often confused:

| Case | Layer | Assertion |
| --- | --- | --- |
| committed group | PostgreSQL transaction atomicity | the node, the event and the embedding commit together |
| rolled back group | PostgreSQL transaction atomicity | no partial write and no advanced sequence |
| reload | browser storage durability | the committed group survives a restart |
| abrupt termination | browser storage durability | the committed group survives an unclean stop |

## Limitations

- **The workflow workload is not re-runnable against the same schema.** It
  appends events with deterministic identifiers, so a second run in the same
  schema violates the event id constraint. The reload check therefore runs the
  reads and the commit only.
- **The PGlite socket server is single connection.** Several WebAssembly
  Postgres instances at the same time exhaust the runner, so the durability
  matrix runs its cases in order.
- **A server that is still recovering from an abrupt termination closes a
  client connection that arrives too early.** The transport retries the
  connection and the test waits for a real query, not for a socket.
- **Without pgvector the vector query is an id ordered result with a zero
  distance.** The browser proof uses the pgvector free schema, so the vector
  check proves the ordering and the storage, not a cosine similarity.
- **A browser has no gRPC.** An OTLP collector has to accept OTLP over HTTP and
  has to allow the origin, and the content security policy has to allow the
  collector.

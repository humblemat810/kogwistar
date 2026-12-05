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

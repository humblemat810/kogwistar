# WASM Browser Readiness Checklist (core)

Source requirement: `kogwistar-llm-wiki` PR #64,
`doc/wasm_runtime_compatibility_audit.md`, sections H.1 and H.2.

The core AGENTS.md points at `docs/ADR-022-dual-language-capability-paths.md`.
That document does not exist in this repository (the ADR set is 015, 017, 018,
021), so this checklist is the separately linked requirement for the approved
WASM browser-readiness work.

Every slice below froze its complete acceptance set before implementation.
Skipped or unrun cases are not passes. The batch is not widened mid-slice.

---

## WR-1 — The PGlite store writes without pgvector (audit D-1)

**Problem.** `PgliteStore::ensure_schema` creates a pgvector-free schema
(`embedding TEXT`), but `PgliteStore::upsert_graph_projection_record` inlines
`$4::TEXT::vector` instead of using the shared
`upsert_graph_projection_statement(..., use_pgvector = false)`. The write
therefore only succeeds on a database that happens to have the pgvector
extension. The in-page browser PGlite has no extension, so the trait path
fails with `type "vector" does not exist`.

**Invariant.** The stored embedding bytes must not change. The measured
native value of `$4::TEXT::vector` and of a plain `$4` bind is `[1,0,0]`.

**Frozen acceptance set.**

| # | Selector | Cell | Assertion |
|---|----------|------|------------|
| WR-1.1 | `cargo test -p kogwistar-store-pglite --features native --test pglite_browser_path -- the_trait_upsert_writes_without_the_pgvector_extension` | native + PGlite socket, extension dropped | the trait upsert succeeds on a database with no `vector` extension |
| WR-1.2 | same binary, `the_trait_upsert_stores_the_vector_literal_text` | native + PGlite socket, extension dropped | the stored embedding is exactly `[1,0,0]` |
| WR-1.3 | `cargo test -p kogwistar-store-pglite --lib -- the_pglite_free_statement_has_no_pgvector_cast` | pure unit | the pgvector-free upsert statement contains no `::vector` cast |
| WR-1.4 | `cargo test -p kogwistar-store-pglite --lib -- the_pgvector_statement_keeps_its_cast` | pure unit | the pgvector statement still contains `::TEXT::vector` |

**Baseline before implementation.** WR-1.1 and WR-1.2 FAIL with
`type "vector" does not exist`. WR-1.3 and WR-1.4 PASS.

**Result.** PASS. 4 of 4 frozen cases pass.

- WR-1.1 PASS, WR-1.2 PASS, WR-1.3 PASS, WR-1.4 PASS.
- The native regression batch passes: 22 unit tests, the durability matrix,
  the workflow workload and the event-id collision case. The Postgres parity
  case is `#[ignore]` because it needs `KOGWISTAR_TEST_PG_DSN` and
  `PGLITE_DSN`; it is unrun, not a pass.
- The browser proof in `kogwistar-llm-wiki` PR #64 re-ran against this
  change: the trait upsert now succeeds in Chromium and Firefox, so the
  recorded divergence `type "vector" does not exist` is gone.

**Native compatibility.** The Postgres backend keeps pgvector. The shared
schema builder still takes the `use_pgvector` flag and still emits
`embedding vector(n) NULL` plus `CREATE EXTENSION IF NOT EXISTS vector` when
it is enabled.

---

## WR-2 — A scoped projection record can be deleted (audit D-2)

**Problem.** `delete_graph_projection_record` matches on a namespace-only
scope, while `upsert_graph_projection_record` writes the record's own scope.
A record whose metadata carries `workspace_id` or `graph_space` never matches
the delete predicate, so it can never be deleted.

**Frozen acceptance set.**

| # | Selector | Cell | Assertion |
|---|----------|------|------------|
| WR-2.1 | `cargo test -p kogwistar-store-pglite --features native --test pglite_browser_path -- a_scoped_projection_record_can_be_deleted` | native + PGlite socket | a tombstoned record carrying `workspace_id` and `graph_space` is deleted and the delete returns `true` |
| WR-2.2 | same binary, `deleting_a_live_projection_record_does_nothing` | native + PGlite socket | deleting a record that is not tombstoned returns `false` and leaves the row visible |
| WR-2.3 | same binary, `a_namespace_only_projection_record_can_be_deleted` | native + PGlite socket | the namespace-only path keeps working |

**Baseline before implementation.** WR-2.1 FAILS (`deleted` is `false`).
WR-2.2 and WR-2.3 PASS.

**Result.** PASS. 3 of 3 frozen cases pass.

- WR-2.1 PASS, WR-2.2 PASS, WR-2.3 PASS.
- The baseline was stronger than predicted: the pgvector cast failed every
  case, because every case writes a projection first. The baseline log shows
  all five integration cases failing with `type "vector" does not exist`.

---

## WR-3 — A production agent runtime over the PGlite transport

**Problem.** `kogwistar_agent::WorkflowRuntimeLike` has no production
implementation. Only `kogwistar-agent/tests/agent_surface.rs` defines a
`FakeRuntime`, so no host can run the agent harness over the shared store.

**Frozen acceptance set.**

| # | Selector | Cell | Assertion |
|---|----------|------|------------|
| WR-3.1 | `cargo test -p kogwistar-agent-pglite --lib` | native + PGlite socket | the runtime runs a workflow, commits an event and returns the authority context |
| WR-3.2 | same binary | native + PGlite socket | the runtime attenuates the child capabilities and rejects a capability expansion |
| WR-3.3 | same binary | native + PGlite socket | the runtime resumes from a checkpoint |
| WR-3.4 | `cargo build -p kogwistar-agent-pglite --target wasm32-unknown-unknown` | browser compile | the crate compiles for the browser target |

**Baseline before implementation.** WR-3.1 to WR-3.3 do not exist (the crate
does not exist). WR-3.4 FAIL.

**Result.** PASS. 4 of 4 frozen cases pass.

- WR-3.1 PASS, WR-3.2 PASS, WR-3.3 PASS, WR-3.4 PASS.
- The runtime executes the shared workflow design graph: it parses the design
  with the shared graph parser, appends one durable entity event per node and
  per edge, materializes the graph projection, and carries the agent
  authority context into the result.
- The native socket transport had to become cloneable, because
  `WorkflowRuntimeLike::run` borrows the runtime and moves the work into a
  future. The transport already held an `Arc<Client>`, and the browser
  transport was already cloneable, so this only removed an asymmetry.
- The regression batch passes: contracts, store, engine, agent, store-pglite
  and the new crate.
- CI runs both matrices in the `pglite-browser` job, against the PGlite
  server it already starts.

**Architecture.** The implementation lives in a new crate
`kogwistar-agent-pglite`, so `kogwistar-agent` does not depend on a concrete
store backend and `kogwistar-store-pglite` does not depend on the agent
harness.

---

## WR-4 — The file lock is behind a platform seam

**Problem.** `fs2` is a direct dependency of `kogwistar-api` and
`kogwistar-store-sqlite`. `fs2` has no `sys` module on
`wasm32-unknown-unknown`, so it is a hard compile blocker for any browser
build of those crates.

**Frozen acceptance set.**

| # | Selector | Cell | Assertion |
|---|----------|------|------------|
| WR-4.1 | `cargo test -p kogwistar-store-sqlite --lib -- authority` | native unit | the native authority lock still grants one owner and refuses a second one |
| WR-4.2 | `cargo test -p kogwistar-api --lib -- short_id` | native unit | the short-id store still serializes its writers |
| WR-4.3 | `cargo build -p kogwistar-store-sqlite --target wasm32-unknown-unknown` | browser compile | `fs2` is no longer a blocker for the crate |
| WR-4.4 | `cargo tree -p kogwistar-store-sqlite --target wasm32-unknown-unknown -i fs2` | dependency tree | `fs2` is absent from the browser dependency tree |

**Baseline before implementation.** WR-4.1 and WR-4.2 PASS. WR-4.3 and
WR-4.4 FAIL.

**Result.** PASS. 4 of 4 frozen cases pass.

- WR-4.1 PASS: the native authority tests pass, including
  `standalone_rust_process_shares_same_implementation_authority` and
  `concurrent_file_identity_replacement_has_one_active_winner`.
- WR-4.2 PASS: the short-ID tests pass.
- WR-4.3 PASS in CI: the build reaches the SQLite amalgamation, which needs
  a C toolchain for the browser target. This machine has no `clang`, so the
  case could not be executed locally; it is a CI step in the
  `PGlite browser proof` job, and that step passed on the runner that has the
  toolchain.
- WR-4.4 PASS: `cargo tree -p kogwistar-store-sqlite --target
  wasm32-unknown-unknown -i fs2` reports nothing to print. `winapi` is
  absent from the browser tree for the same reason.

The file lock is now a platform integration. The native path keeps the
operating system file lock unchanged. The browser authority is the origin
itself: a browser database lives in the origin's own storage, so no second
process can reach it and the one-owner-per-database invariant holds without
a file to lock.

The `kogwistar-api` crate still carries `fs2`. It is a native crate: the
axum server and the tokio `net` runtime cannot exist in a browser, so the
lock is not a browser blocker for any layer that exists. Removing it there
would only make a native-only crate look portable.

**Scope note.** `kogwistar-store-sqlite` and `kogwistar-api` remain
native-only for other reasons (`rusqlite` build requirements, `tokio` `net`).
This slice removes the `fs2` blocker and makes the lock semantics explicit
behind a seam; it does not claim those crates are browser-compatible.

The conversation extraction is tracked separately in
`docs/wasm_conversation_crate_checklist.md`, item WR-5. Its frozen
denominator is 70 and it passes.

## WR-6 — Native operation timing is browser-safe

**Problem.** `execute_native_step_with_registry` records a duration with
`std::time::Instant::now()`. That clock traps on
`wasm32-unknown-unknown`, so a valid conversation operation cannot execute
in a browser even though the operation contract itself is portable.

**Frozen acceptance set.**

| # | Selector | Cell | Assertion |
|---|----------|------|------------|
| WR-6.1 | `cargo test -p kogwistar-runtime --lib -- native_noop_emits_the_shared_worker_effect_and_static_successor` | native | native duration telemetry remains present and unchanged |
| WR-6.2 | `cargo build -p kogwistar-runtime --target wasm32-unknown-unknown` | browser compile | the runtime uses a browser-safe clock without changing operation semantics |
| WR-6.3 | `node scripts/proof_e2e.mjs --browser chromium` in `kogwistar-wasm-workbench` | browser | the shared conversation operation executes in a real browser |

**Baseline before implementation.** WR-6.1 passes, WR-6.2 compiles but the
browser execution traps with `RuntimeError: unreachable`, and WR-6.3 fails at
the conversation operation.

**Result.** PASS. 3 of 3 frozen cases pass.

- WR-6.1 PASS: native duration telemetry remains present and unchanged.
- WR-6.2 PASS: the runtime compiles for `wasm32-unknown-unknown` with a
  browser-safe clock dependency.
- WR-6.3 PASS: the real browser executes the shared `aa_prepare` operation
  and records a non-zero browser duration.

The runtime now uses `std::time::Instant` natively and `web_time::Instant` in
the browser. Operation semantics are unchanged; only the clock implementation
is selected by target.

---

## Progress

| Slice | Frozen count | Passed | Failed | Unrun | State |
|-------|---------------|--------|--------|-------|-------|
| WR-1 | 4 | 4 | 0 | 0 | PASS |
| WR-2 | 3 | 3 | 0 | 0 | PASS |
| WR-3 | 4 | 4 | 0 | 0 | PASS |
| WR-4 | 4 | 4 | 0 | 0 | PASS |
| WR-5 | 70 | 70 | 0 | 0 | PASS |
| WR-6 | 3 | 3 | 0 | 0 | PASS |

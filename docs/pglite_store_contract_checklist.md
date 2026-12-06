# PGlite Store Contract Checklist

## Progress

| Priority | Contract slice | Status | Evidence |
|---|---|---|---|
| 1 | `GraphReadStore`, `GraphWriteStore`, `VectorCollectionStore`, `NodeIndexStore` | PASS | `crates/kogwistar-store-pglite/src/graph_read.rs`, `graph_write.rs`; native browser-path matrix 7/7 PASS |
| 2 | `IndexJobReadStore`, `IndexJobWriteStore`, `LaneMessageReadStore`, `LaneMessageWriteStore` | PASS | `crates/kogwistar-store-pglite/src/queue.rs`; native `pglite_queue` matrix 2/2 PASS |
| 3 | `ServerRunReadStore`, `ServerRunWriteStore`, `WorkflowDesignHistoryReadStore`, `WorkflowDesignHistoryWriteStore` | PASS | `crates/kogwistar-store-pglite/src/runtime.rs`; native `pglite_runtime` matrix 1/1 PASS |
| 4 | `GraphMutationStore`, `DocumentStore`, `EventPruneStore`, `AuthIdentityStore` | TODO | Closing gap for the full Postgres/SQLite store contract |

Progress: 3 of 4 frozen slices PASS. Do not report full parity until all four are PASS.

## Slice 1 Evidence

Command:

```powershell
PGLITE_DSN="host=127.0.0.1 port=5432 user=postgres password=postgres dbname=postgres" `
  cargo test -p kogwistar-store-pglite --features native --test pglite_browser_path --locked
```

Frozen cases: `the_trait_upsert_writes_without_the_pgvector_extension`,
`the_trait_upsert_stores_the_vector_literal_text`,
`a_scoped_projection_record_can_be_deleted`,
`deleting_a_live_projection_record_does_nothing`,
`a_namespace_only_projection_record_can_be_deleted`,
`canonical_graph_writes_are_kind_aware`, `node_index_round_trip_is_scoped`.

Semantics retained:

- Canonical graph write uses the shared PGlite-free SQL builder, sets the requested namespace, and deletes live rows.
- Projection write remains embedding-required; projection delete remains tombstone-only.
- In-memory and Chroma projection adapters preserve the previous projection composition.
- Node-index reads and queries are namespace-scoped; PGlite has no pgvector, so query ranking remains deterministic ID order.

## Slice 2 Evidence

Command:

```powershell
PGLITE_DSN="host=127.0.0.1 port=5432 user=postgres password=postgres dbname=postgres" `
  cargo test -p kogwistar-store-pglite --features native --test pglite_queue --locked
```

Frozen cases: `index_jobs_coalesce_claim_and_accept_results`,
`lane_messages_project_claim_and_transition`.

Semantics retained:

- Index jobs coalesce by namespace/coalesce key, claim with filtered index kinds, and accept result payloads idempotently.
- Lane messages use inbox and conversation advisory locks, allocate inbox and conversation sequences, and support filtered claims.
- Claim renewal, stale-owner rejection, CAS status transitions, requeue retry count, dead-letter, and clear behavior are covered.

## Slice 3 Evidence

Command:

```powershell
PGLITE_DSN="host=127.0.0.1 port=5432 user=postgres password=postgres dbname=postgres" `
  cargo test -p kogwistar-store-pglite --features native --test pglite_runtime --locked
```

Frozen case: `server_runs_and_workflow_design_history_round_trip`.

Semantics retained:

- Server-run create, event append/read, update, list filtering, and cancel-request behavior are covered.
- Workflow-design snapshot and reversible delta reads are version/schema-version scoped.
- Snapshot and delta replacement upserts and clears return no partial reads.

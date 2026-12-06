# PGlite Store Contract Checklist

## Progress

| Priority | Contract slice | Status | Evidence |
|---|---|---|---|
| 1 | `GraphReadStore`, `GraphWriteStore`, `VectorCollectionStore`, `NodeIndexStore` | PASS | `crates/kogwistar-store-pglite/src/graph_read.rs`, `graph_write.rs`; native browser-path matrix 7/7 PASS |
| 2 | `IndexJobReadStore`, `IndexJobWriteStore`, `LaneMessageReadStore`, `LaneMessageWriteStore` | PASS | `crates/kogwistar-store-pglite/src/queue.rs`; native `pglite_queue` matrix 2/2 PASS |
| 3 | `ServerRunReadStore`, `ServerRunWriteStore`, `WorkflowDesignHistoryReadStore`, `WorkflowDesignHistoryWriteStore` | PASS | `crates/kogwistar-store-pglite/src/runtime.rs`; native `pglite_runtime` matrix 1/1 PASS |
| 4 | `GraphMutationStore`, `DocumentStore`, `EventPruneStore`, `AuthIdentityStore` | PASS | `graph_mutation.rs`, `graph_write.rs`, `auth.rs`; native `pglite_runtime` 2/2 and `pglite_auth` 1/1 PASS |

Progress: 4 of 4 frozen slices PASS. Document rollback remains fail-closed and is tracked as a separate capability.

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

## Slice 4 Evidence

Commands:

```powershell
PGLITE_DSN="host=127.0.0.1 port=5432 user=postgres password=postgres dbname=postgres" `
  cargo test -p kogwistar-store-pglite --features native --test pglite_runtime --locked
PGLITE_DSN="host=127.0.0.1 port=5432 user=postgres password=postgres dbname=postgres" `
  cargo test -p kogwistar-store-pglite --features native --test pglite_auth --locked
```

Frozen cases: `graph_mutations_are_atomic_and_replay_safe`,
`server_runs_and_workflow_design_history_round_trip`,
`document_projections_scope_and_delete_by_source`,
`auth_identity_resolves_and_replays_external_users`.

Semantics retained:

- Graph mutations validate replay equality, commit events/projections/index jobs in one transaction, and declare atomic-batch-with-index-jobs capability.
- Document projection lookup, upsert, scoped delete, and source-document group delete work; rollback remains unsupported rather than silently partial.
- Event pruning is namespace-scoped and returns the exact deleted count.
- Auth identity schema, lookup, external identity replay, workflow ACL role, and advisory-locked resolution are covered.

# PGlite Store Contract Checklist

## Progress

| Priority | Contract slice | Status | Evidence |
|---|---|---|---|
| 1 | `GraphReadStore`, `GraphWriteStore`, `VectorCollectionStore`, `NodeIndexStore` | PASS | `crates/kogwistar-store-pglite/src/graph_read.rs`, `graph_write.rs`; native browser-path matrix 7/7 PASS |
| 2 | `IndexJobReadStore`, `IndexJobWriteStore`, `LaneMessageReadStore`, `LaneMessageWriteStore` | TODO | Shared SQL contract exists; PGlite implementation and socket-server tests pending |
| 3 | `ServerRunReadStore`, `ServerRunWriteStore`, `WorkflowDesignHistoryReadStore`, `WorkflowDesignHistoryWriteStore` | TODO | Shared SQL contract exists; PGlite implementation and agent-orchestration tests pending |
| 4 | `GraphMutationStore`, `DocumentStore`, `EventPruneStore`, `AuthIdentityStore` | TODO | Closing gap for the full Postgres/SQLite store contract |

Progress: 1 of 4 frozen slices PASS. Do not report full parity until all four are PASS.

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

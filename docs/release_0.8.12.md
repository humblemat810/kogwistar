# Kogwistar 0.8.12

## Namespace isolation for Python-backend reads and lane messaging

- **Python-backend read scoping.** `postgresql_backend._get_flat` /
  `_get_flat_async` and `in_memory_backend._select_rows` filter only by
  `ids`/`where` — they carry no namespace predicate. The Rust-selected path
  isolates (`graph_scope_pairs` in
  `rust/crates/kogwistar-store-sql/src/graph.rs`), but
  `meta_store_implementation_mode()` defaults to `"python"` and the production
  image sets no override, so the live fallback path returned workspace-global
  rows for a bare `get_nodes(limit=...)` under `scoped_namespace()`.
  `ReadSubsystem._scoped_where()` now composes a `namespace` equality into
  `where` at every Python-backend fallback read site: `_node_get_raw` /
  `_edge_get_raw` backend calls, vector `node_query` / `edge_query`,
  `search_nodes_as_of`, the Chroma HNSW-gap `node_get` fallback,
  `node_ids_by_doc`, `list_edges_with_ref_filter` /
  `list_nodes_with_ref_filter`, and `ids_with_insertion_method`. Scoping is
  applied only in the Python fallback branch (after the native early return),
  so the Rust projection path — which already isolates via
  `graph_projection_records(namespace=...)` — is untouched. A caller that
  already pins `namespace` keeps its explicit choice, and the legacy
  `default` namespace stays unfiltered so pre-scoping deployments keep their
  current behaviour.
- **`effective_namespace()`.** `scoped_namespace()` does not mutate the
  engine; it rebinds each subsystem's `_e` to a `_NamespacedEngineProxy`, so
  `engine.namespace` keeps reporting the base namespace while
  `WriteSubsystem._attach_graph_namespace` stamps the proxy's. The new public
  `effective_namespace(engine)` reads the write subsystem's binding — the
  namespace the write path actually stamps — and falls back to
  `engine.namespace`.
- **Lane messaging namespace resolution.** `messaging/service.py` resolved
  its namespace as `claims["storage_ns"] or engine.namespace`, so a scoped
  writer stamped `namespace="default"` while a scoped reader looked for the
  real namespace and the message was invisible. The new module-level
  `_lane_namespace(engine, claims)` applies a three-level authority order —
  durable `claims["storage_ns"]`, then the ambient scope via
  `effective_namespace()`, then the engine base namespace — and all seven
  namespace-resolution sites (message write, projection repair, lane lookup,
  and friends) now go through it.

## Regression tests

- `tests/core/test_namespace_scoped_reads.py` (new, 12 tests): namespace
  equality composition across flat/`$and`/explicit-namespace/empty/legacy
  `default` callers, scoping applied on the Python fallback but not on the
  native projection branch, and `effective_namespace()` outside any scope,
  inside an ambient scope, and matching the namespace the write subsystem
  stamps.
- `tests/core/test_lane_messaging.py` (+2 tests): a lane message written
  under an ambient scope is stored under that scope's namespace, and a
  durable `storage_ns` claim still overrides the ambient scope.

## Scope

- No Rust-side changes: the Rust path already isolates reads by namespace,
  and `effective_namespace()` is a Python-side convenience for callers that
  must name where they write. No Rust counterpart is needed.
- No schema, storage-format, or public API changes beyond the new public
  `effective_namespace()` helper.

## Verification

- Frozen-batch baseline on Windows/CPython 3.13 (source tree): 29
  pre-existing failures, every one in the Rust/pglite/Postgres-container
  family (`test_sqlite_context_invariant.py`,
  `test_rust_postgres_transaction_session.py`,
  `test_rust_meta_sqlite_authority.py`,
  `test_mixed_python_rust_postgres_writers_serialize_across_processes`, and
  the `test_rust_store_*_differential.py` family).
- Post-fix full `tests/core` batch: 905 passed, 28 failed — the same
  baseline set (the 29th, `..._serialize_across_processes[authority_order1]`,
  is container/parametrization-order flaky and passes when re-run alone:
  14 passed). Zero regressions.
- Focused gate: `tests/core/test_namespace_scoped_reads.py` +
  `test_lane_messaging.py` + `test_lane_message_visibility_smoke.py` +
  `test_rust_postgres_session_facade.py` → 84 passed, 4 skipped; final
  re-run of the two new/changed files → 36 passed.
- `python -m ruff check .` — clean.

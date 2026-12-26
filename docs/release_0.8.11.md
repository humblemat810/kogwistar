# Kogwistar 0.8.11

## RustEngineSQLite concurrent native-call serialization

- `RustEngineSQLite._call` now holds a single `threading.RLock`
  (`_call_lock`) across the `store_sqlite(...)` native boundary call. Every
  meta-store operation on the facade funnels through `_call`, so concurrent
  native calls from different threads are serialized in Python before
  entering the Rust JSON boundary.
- This fixes a downstream-reported Windows crash: a poller thread listing
  projected lane messages while a submitter thread reconciled index jobs
  (`reconcile_indexes` -> `mark_index_job_done`) entered `store_sqlite`
  concurrently and the process died with an access violation (SEGV) — not a
  recoverable Python exception. The same concurrency surfaced earlier as
  `database is locked` SQLite file-lock contention.
- `RLock` (not `Lock`) is used because the same thread can legitimately
  re-enter the facade (session/transaction nesting); a plain `Lock` would
  self-deadlock. The existing `_transaction_lock` and contextvar-based
  transaction/session bookkeeping are unchanged.
- The critical section is one native call, not a whole unit of work, so the
  engine namespace lock and its concurrent-scope serialization contract
  (established in `51e976fc`, guarded by
  `test_scoped_namespace_serializes_concurrent_engine_scopes`) are
  deliberately left intact.

## Regression test

- `tests/core/test_rust_meta_sqlite_concurrent_calls.py` mirrors the
  downstream crash shape: two writer threads (enqueue/claim/mark-done index
  jobs) plus a reader thread (list index jobs) hammer one facade and assert
  zero errors, no hung threads, and no lost writes.

## Scope

- No public API, schema, or storage-format changes. No Rust-side changes:
  the earlier iteration of this branch that narrowed `scoped_namespace()`
  and rewrote the standalone cached-store path in
  `sqlite_store_operations.rs` was reverted before release because it broke
  the concurrent-scope contract, leaked process-lifetime file handles on
  Windows (`WinError 32` in wheel-smoke cleanup), and changed
  authority/transaction semantics.
- The lock is per `RustEngineSQLite` instance. Two separate facade instances
  on the same database file from different threads remain governed by the
  existing SQLite authority mechanism and each Rust store's internal
  connection mutex, unchanged by this release.

## Verification

- Focused local batch on Windows/CPython 3.13 (source tree): new concurrency
  regression test passed; `tests/core/test_engine_namespaced_shims.py`
  passed (serialization contract restored); `tests/test_package_version.py`
  passed for 0.8.11.
- Full CI on the release PR head (`88baf159`, run 51890849004): every job
  completed with no failures, including the CPython 3.12/3.13/3.14 and
  PyPy 3.11 lanes, SQLite context invariants, native-wheel-smoke on
  Windows/macOS/Ubuntu, and rust-python-interop.
- Downstream verification path: `kogwistar-agent`
  `tests/test_control_queue_lock_repro.py` (2000 concurrent polls vs 200
  submits) re-runs against this published version.

# Kogwistar 0.8.15

## Fix: lane message claims-only visibility under durable namespaces

- **Problem.** Since `e3294aec` (v0.8.12), durable `storage_ns` claims take
  first authority for lane namespace resolution and Python-backend reads
  compose namespace equality. But `LaneMessagingService._row_visible` still
  read the message node under the ambient/base namespace. Claims-only readers
  (no ambient scope — the contract used by llm-wiki's job dispatch) found the
  lane meta rows, then the visibility check found 0 nodes and silently dropped
  every row. Instrumented proof captured: meta visible, node read returned
  nothing, rows filtered out.
- **Fix.** `_row_visible(self, row, namespace)` now wraps its
  `read.get_nodes` in `scoped_namespace`, mirroring the composition that
  `find_messages` already applies. No behavior change for readers that already
  carry an ambient scope; the durable-namespace claim is now honored
  consistently on both the meta and node sides of the visibility check.
- **Regression test.** `test_lane_message_claims_only_projection_read_sees_
  claimed_namespace_rows` in `tests/core/test_lane_messaging.py`, verified
  red-before / green-after. The test requires the base namespace
  `"conversation"`; `"default"` is deliberately unfiltered.
- **Evidence.** Frozen batch (7 selectors, llm-wiki
  `tests/unit/test_lane_message_contract_integration.py`): baseline 7 failed
  -> 7 passed. Core lane messaging + namespace scoped reads: 38 passed.
  Surrounding batch (namespaces, projection consistency, worker runtime
  orchestration, maintenance observation/patches, adaptive maintenance,
  daemon interrupt recovery): 107 passed, 2 skipped (postgres DSN-gated).
- **Known follow-up (unchanged, degrades gracefully).**
  `_lane_projection_record_from_node` still performs an unscoped read under a
  named namespace on the idempotent re-projection/repair refresh paths; it is
  a candidate for the same scoping treatment in a future release.

## Compatibility

- Python and Rust behavior unchanged apart from the fix above.
- No data model, schema, wire format, or public API changes.

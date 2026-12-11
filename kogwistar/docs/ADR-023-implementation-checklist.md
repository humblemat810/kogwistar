# ADR-023 Implementation Checklist

**Status:** PASS (4/4 slices, 275/275 tests)
**Frozen:** 2026-12-11

This is the fixed TDD acceptance batch for the read-side provenance resolver.
No persistent graph or ACL event schema is in scope.

## Baseline

| Slice | Existing selectors | Baseline |
| --- | --- | --- |
| Core regression | `tests/core/test_provenance.py`, `tests/core/test_source_pointers.py` | 6 passed |
| Rust regression | `cargo test -p kogwistar-contracts --locked` | 148 passed |
| llm-wiki regression | `tests/unit/test_ingest_pipeline_projection.py`, `tests/unit/test_projection_consistency.py` | 15 passed |
| Parser regression | `tests/test_pointer_edge_cases.py`, `tests/test_document_adapters.py` | 67 passed |
| **Total** |  | **236 passed / 0 failed / 0 unrun** |

## Frozen New Tests

### C1: Python read-side resolver (20)

Selector: `tests/core/test_provenance_resolution.py`

- `test_bare_node_preserves_append_only_identity`
- `test_node_id_uri_is_internal_not_http`
- `test_node_id_scheme_underscore_is_opaque`
- `test_legacy_document_conversation_workflow_and_external_forms`
- `test_unknown_and_dummy_refs_are_opaque`
- `test_parser_pointer_converts_inclusive_end_and_validates_revision`
- `test_revision_mismatch_does_not_fall_back_to_latest`
- `test_internal_view_resolves_summary_dag_and_dedupes_terminal`
- `test_structural_edges_are_not_followed_as_lineage`
- `test_cycle_and_cross_workspace_are_explicit`
- `test_truncation_is_deterministic_and_complete_false`
- `test_external_view_redacts_private_sources_and_keeps_public`
- `test_public_derived_artifact_does_not_declassify_private_source`
- `test_existing_redact_event_id_is_used_without_new_history`
- `test_multiple_private_owners_redact_independently`
- `test_missing_tombstoned_and_redirect_lifecycle`
- `test_require_complete_fails_closed`
- `test_view_digest_is_principal_scoped_and_legacy_shape_stays_parseable`
- `test_multimodal_locators_survive_projection`
- `test_shared_reference_forms_match_golden_fixture`

### C2: Rust contract and projector parity (8)

Selector: `cargo test -p kogwistar-contracts provenance --locked`

- `bare_node_preserves_identity`
- `node_id_uri_is_internal`
- `reference_forms_match_shared_golden_fixture`
- `summary_dag_is_bounded_and_deduplicated`
- `structural_edges_are_not_lineage`
- `external_view_redacts_private_sources`
- `existing_redact_event_id_is_reused`
- `require_complete_fails_closed`

### A1: llm-wiki projection adapters (6)

Selector: `tests/unit/test_provenance_projection.py`

- `test_external_view_redacts_derived_private_sources`
- `test_public_summary_does_not_declassify_sources`
- `test_snapshot_metadata_redaction_preserves_projection_shape`
- `test_relationship_properties_are_sanitized`
- `test_legacy_projection_shape_remains_parseable`
- `test_no_network_fetch_during_resolution`

### P1: kg-doc-parser adapters (5)

Selector: `tests/test_provenance_adapter.py`

- `test_parser_pointer_becomes_exclusive_core_reference`
- `test_parser_source_map_revision_and_digest_are_pinned`
- `test_revision_mismatch_is_unresolved`
- `test_multimodal_span_becomes_typed_locator`
- `test_existing_doc_url_shape_remains_compatible`

## Frozen Totals

- New tests: **39 unrun / 0 passed / 0 failed**
- Existing regression: **236 passed**
- Complete batch: **275 tests** (39 new + 236 regression)
- Coarse slices: **0/4 PASS**; fine tests: **0/39 PASS**

No additional test may be added to this batch except for a reproduced
regression or an approved contract change. Skipped or unrun tests do not count
as passes.

Regression hardening within the frozen selectors: external cycle, missing, and
opaque references must not leak identifiers. This adds assertions only and does
not change the 39-test denominator.

## Completion Evidence

- C1 Python resolver: **20/20 PASS**. `ProvenanceReferenceV1`, locator DTOs,
  bounded DAG traversal, source revision validation, principal-scoped redaction,
  and principal-scoped view digests are implemented in
  `kogwistar/provenance_resolution.py`.
- C2 Rust parity: **8/8 PASS**. The same reference forms, relation allowlist,
  redaction default, and strict-export behavior are implemented in
  `rust/crates/kogwistar-contracts/src/provenance.rs` and exercised by
  `rust/crates/kogwistar-contracts/tests/provenance.rs` using the shared golden
  fixture.
- A1 llm-wiki: **6/6 new tests and 15/15 regression tests PASS**. The pipeline
  exposes `build_provenance_view`; legacy `ProjectionEntity` shape is preserved
  while non-visible lineage metadata is filtered. No network fetch is used.
- P1 parser: **5/5 new tests and 67/67 regression tests PASS**. Parser pointer,
  source-map, multimodal, and legacy `doc://` adapters are implemented in
  `kg_doc_parser/provenance.py`.

Final frozen batch: **275 passed / 0 failed / 0 unrun**. Coarse slices: **4/4
PASS (100%)**; fine new tests: **39/39 PASS (100%)**.

Final verification commands:

```text
python -m pytest tests/core/test_provenance.py tests/core/test_source_pointers.py tests/core/test_provenance_resolution.py -p no:cacheprovider -q
cargo test -p kogwistar-contracts --locked
cargo clippy -p kogwistar-contracts --all-targets --locked -- -D warnings
python -m pytest tests/unit/test_provenance_projection.py tests/unit/test_ingest_pipeline_projection.py tests/unit/test_projection_consistency.py -p no:cacheprovider -q
python -m pytest tests/test_provenance_adapter.py tests/test_pointer_edge_cases.py tests/test_document_adapters.py -p no:cacheprovider -q
```

Ruff and `git diff --check` pass for all changed implementation and test files.

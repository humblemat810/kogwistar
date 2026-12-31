# Kogwistar 0.8.13

## Chroma where-grammar normalization for namespace-scoped reads

- **The regression.** 0.8.12 scoped Python-backend reads by composing the
  caller's metadata filter with a namespace equality:
  `{"$and": [caller_filter, {"namespace": ns}]}`
  (`ReadSubsystem._namespace_scoped_where`). chromadb 1.5.9 `validate_where`
  validates `$and`/`$or` clauses recursively and requires every clause to carry
  exactly one top-level key, so a multi-key caller filter inside the scoped
  wrapper reached Chroma as an invalid clause and raised
  `ValueError: Expected where to have exactly one operator` on every
  Python-backend Chroma read. Downstream impact: llm-wiki 0.7.27 MCP container
  smoke (`status`/`ingest` -> `ReviewQueryService.get_review_nodes` multi-key
  filter) failed both container jobs; the bug stayed latent while parser
  releases pinned `kogwistar==0.8.11` and pip replaced the local checkout.
- **The fix.** `_chroma_safe_where` in `engine_core/chroma_backend.py` extends
  the existing `_chroma_safe_kwargs` boundary adapter to nested clauses:
  top-level multi-key filters still split into `$and` (unchanged behavior);
  multi-key clauses under `$and` split into single-key equalities
  (AND-preserving); multi-key clauses under `$or` become nested `{"$and":
  [...]}` wrappers; single-clause wrappers collapse because Chroma rejects
  logical operators with fewer than two clauses; shapes Chroma already accepts
  are returned by identity. Deeper nesting than the namespace-scope wrapper is
  left for Chroma to accept or reject.
- **Rust parity: no change needed.** The Rust chroma store
  (`query_where` / `query_where_with_exclusions` in
  `rust/crates/kogwistar-store-chroma/src/records.rs`) already builds its
  filter as a top-level `$and` whose every clause is single-key (the namespace
  `$or` clause, per-field `$eq`/`$ne`/`$lte` equalities). The Python boundary
  now emits the same grammar the Rust store has always emitted.

## Regression tests

- `tests/core/test_two_stage_projection_capability.py` (+3 tests):
  the exact CI-shaped namespace-scope wrapper (`$and` around a multi-key
  caller filter) splits into single-key clauses; `$or` clauses stay nested and
  single-clause wrappers collapse; and the scoped-where shape passes the real
  `chromadb.api.types.validate_where` (skipped when chromadb is absent).
  Baseline pre-fix: all 3 fail; post-fix: all 3 pass on chromadb 1.5.9.

## Scope

- Python-side boundary adapter only; no storage-format, schema, or public API
  changes. `effective_namespace()` and the 0.8.12 scoping semantics are
  unchanged.

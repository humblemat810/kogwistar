# Kogwistar 0.8.4

## Read-side provenance resolution

- Implement ADR-023 with typed provenance references, character/page/temporal/
  structural/opaque locators, bounded lineage DAG resolution, and
  principal-scoped internal and external views.
- Preserve append-only graph identity and existing ACL/redaction events. No
  persistent graph or ACL schema migration is required.
- Recognize bare internal IDs, `node-id://` internal URIs, legacy document,
  conversation, workflow, parser, external-resource, and opaque reference forms
  without converting internal IDs into HTTP resources.
- Validate parser pointers against pinned source revisions and digests, and
  keep derived-artifact visibility separate from source disclosure.

## Python and Rust contracts

- Add matching Python and Rust resolvers with a shared reference-form golden
  fixture, the same lineage relation allowlist, redaction default, and strict
  export behavior.
- External projections redact non-visible sources without deleting lineage or
  exposing private IDs. Strict `require_complete` export fails closed.
- Downstream llm-wiki and kg-doc-parser adapters use the same read-side
  contract; no external dataset or network fetch is required.

## Verification

- Full cross-repository frozen batch: 275 tests passed.
- Core Python resolver and regression: 26 tests passed.
- Rust contract and regression: 148 tests passed.
- llm-wiki projection and regression: 21 tests passed.
- Parser and regression: 72 tests passed.
- Pyright, Ruff, Clippy, rustfmt, and the full Core CI matrix pass.

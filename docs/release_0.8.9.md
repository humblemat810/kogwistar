# Kogwistar 0.8.9

## Chroma corrupt-vector startup resilience

- Isolate persistent Chroma collection counts in a disposable subprocess using
  the same Chroma client construction as the engine, so a native Chroma abort
  cannot terminate the parent process.
- Represent unavailable collections with `unavailable_collections`, an unknown
  `vector_count`, and an actionable `RuntimeWarning`.
- Fail closed in `EmbeddingStorageState.has_vectors` when the vector count is
  unknown, preventing unsafe legacy-profile adoption.
- Expose `degraded` and `unavailable_collections` in the embedding-profile
  inspection report.
- Keep this fix Python-only: the Rust Chroma store uses the Chroma HTTP API and
  does not invoke the embedded Python `chromadb` count path.

## Scope

This release contains the failure and preserves engine startup. It does not
repair a corrupt Chroma segment or automatically rebuild it. The underlying
native `SIGSEGV` remains a Chroma upstream issue.

## Verification

- Focused Chroma and embedding-profile core batch: 22 passed.
- Targeted ruff check for the changed Python files: passed.
- Manual healthy persistent Chroma probe: passed while the parent client
  remained open.

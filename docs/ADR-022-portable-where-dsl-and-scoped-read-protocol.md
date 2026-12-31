# ADR-022: Portable where-DSL and a namespace-scoped read protocol for backends

## Status

Accepted — implemented in this repository (post-0.8.13). See *Implementation*
below for the landed surfaces and the enforcement decision.

## Context

Kogwistar 0.8.12 scoped Python-backend reads by synthesizing a metadata
filter: `ReadSubsystem._namespace_scoped_where` composes
`{"$and": [caller_filter, {"namespace": ns}]}` because the Python backends'
generic flat-read API (`_get_flat(ids, where)`, `_select_rows`) has no
namespace parameter. The Rust stores scope natively instead (`graph_scope_pairs`
in the SQL store; `query_where(namespace, filter)` in the Chroma store takes
namespace as a first-class parameter).

Each Python backend then interprets the "Chroma-like" where-DSL its own way:

- **PostgreSQL** (`postgres_backend.py`): own DSL -> SQLAlchemy translator
  (`where_jsonb`); lenient — iterates all keys of a dict AND-ing them, so
  multi-key clauses nested inside `$and` pass.
- **In-memory** (`in_memory_backend.py`): own Python evaluator
  (`_matches_where_python`).
- **Chroma**: delegates to chromadb's strict `validate_where` — every `$and`/
  `$or` clause must carry exactly one top-level key — adapted at the backend
  boundary by `_chroma_safe_kwargs`.
- **Rust stores**: no where-DSL involvement for isolation; namespace is a
  first-class store parameter.

The portable-DSL contract is documented only in the PostgreSQL module docstring
("Chroma-shaped ... where-dsl: Chroma-like dicts (portable)"), with no formal
protocol and no cross-backend conformance tests.

The 0.8.12 regression proved the cost of the implicit contract: the synthesized
scoped wrapper nested a multi-key caller filter inside `$and`; chromadb 1.5.9
rejected it (`ValueError: Expected where to have exactly one operator`); every
Python-backend Chroma read failed, turning llm-wiki 0.7.27's MCP container
smoke red. Kogwistar 0.8.13 fixed it by extending the Chroma boundary adapter
(`_chroma_safe_where`) to nested clauses — the right layer, but still a
single-backend special case.

## Decision

1. **Portable denominator grammar.** Define the portable where-DSL as the
   strictest common grammar — chromadb's: every clause (including top level)
   carries exactly one key, or is a logical operator whose clauses are
   single-key. Multi-key input dicts remain a convenience form that the
   subsystem normalizes before it reaches any backend.

2. **`WhereFilterBackend` protocol.** Following the existing `acl_protocol.py`
   convention (`runtime_checkable` Protocol + conformance registry), declare a
   protocol every storage backend implements:
   - `normalize_scoped_where(where, namespace)` — the backend's composition
     hook producing a shape that backend accepts; Chroma implements it with the
     promoted `_chroma_safe_where`, PostgreSQL/in-memory implement it as
     identity-or-normalize (their evaluators already accept the canonical
     form), and future backends must implement it (type-checked, not hoped).
   - Migration target (not this ADR's scope): first-class `namespace`
     parameters on Python flat reads, full parity with the Rust stores'
     `query_where(namespace, filter)`.

3. **Cross-backend conformance suite.** Each backend's composed output is
   validated against that backend's real validator: chromadb's
   `chromadb.api.types.validate_where`, the PostgreSQL SQLAlchemy translation
   (compile smoke), the in-memory evaluator round-trip. Frozen-batch method:
   enumerate per-backend selectors before implementation; skipped/unrun cases
   do not count as passing.

4. **Rust parity.** The Rust stores already exceed the protocol (namespace is a
   first-class parameter; the Chroma store emits single-key clauses natively).
   No Rust behavior change is required; the conformance harness may reuse the
   existing store tests as the Rust-side evidence.

## Alternatives considered

- **(A) First-class `namespace` parameter on all Python flat reads now.**
  Cleanest end-state, but a breaking API change across three backends plus
  every call site; deferred as the protocol's migration target.
- **(B) Keep per-backend ad-hoc adapters (status quo ante).** The implicit
  contract is exactly what produced the 0.8.12 regression; rejected.
- **(C) Shared canonical-form normalizer for all backends.** Adopted in
  spirit: `_chroma_safe_where` becomes the reference normalizer for the
  portable grammar; backends whose evaluators accept the canonical form pass
  it through unchanged.

## Implementation

- `kogwistar/engine_core/where_filter.py` — the contract module:
  `compose_namespace_where(where, namespace)` (the portable composition moved
  verbatim out of `subsystems/read.py`, including the legacy-`default` and
  explicit-namespace-pinning rules), the `runtime_checkable`
  `WhereFilterBackend` protocol, and the fail-closed
  `require_where_filter_protocol(backend)` helper following the
  `require_acl_protocols` convention.
- Backend hooks: `ChromaBackend.normalize_scoped_where` composes the namespace
  scope and then applies `_chroma_safe_where` (AsyncChromaBackend inherits it);
  `PgVectorBackend` and `InMemoryBackend` return the portable composition
  unchanged because their evaluators already accept the canonical form.
- `ReadSubsystem._scoped_where` delegates to the backend hook when the backend
  implements `WhereFilterBackend`; backends without the hook keep the shared
  portable composition.
- Conformance suite: `tests/core/test_where_filter_protocol.py` (frozen batch
  of 8 selectors), validating each core backend against its real validator.

### Enforcement decision

The engine does **not** hard-fail hookless backends at construction: existing
test fakes and third-party `backend_factory` stores must keep working (the
Consequences below promise no downstream API change). The contract is instead
made explicit and testable in three places — the runtime-checkable protocol,
the per-backend conformance cells, and `require_where_filter_protocol` for
backend authors wiring their own factories — while the read boundary degrades
to the shared composition for hookless backends.

## Consequences

- The where-DSL contract becomes explicit, typed, and testable per backend
  instead of living in one docstring.
- New backends inherit the normalizer and the conformance harness instead of
  rediscovering the grammar.
- No downstream API change: llm-wiki and other consumers are unaffected; the
  work is internal to core.

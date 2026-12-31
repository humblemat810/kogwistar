# Kogwistar 0.8.14

## ADR-022: portable where-DSL and a namespace-scoped read protocol

- **Why.** 0.8.12 scoped Python-backend reads by synthesizing
  `{"$and": [caller_filter, {"namespace": ns}]}` in
  `ReadSubsystem._namespace_scoped_where` because the Python flat-read API has
  no namespace parameter. Each Python backend then interpreted the
  Chroma-shaped where-DSL its own way: PostgreSQL with a lenient SQLAlchemy
  translator, in-memory with a Python evaluator, Chroma with chromadb's strict
  `validate_where` plus a boundary adapter. The portable contract existed only
  in the PostgreSQL module docstring — no formal protocol, no cross-backend
  conformance tests. The 0.8.12 regression (llm-wiki 0.7.27 MCP container
  smoke red) proved the cost of that implicit contract; 0.8.13 fixed it with a
  Chroma-only boundary adapter — the right layer, but still a single-backend
  special case. ADR-022 turns the special case into a protocol.
- **Portable denominator grammar.** The portable where-DSL is now defined as
  the strictest common grammar — chromadb's: every clause (including the top
  level) carries exactly one key, or is a logical operator whose clauses are
  single-key. Multi-key input dicts remain a convenience form that the
  subsystem normalizes before it reaches any backend.
- **`WhereFilterBackend` protocol** (new `engine_core/where_filter.py`,
  following the `acl_protocol.py` convention — `runtime_checkable` Protocol
  plus conformance registry):
  - `normalize_scoped_where(where, namespace)` — the backend's composition
    hook producing a shape that backend accepts. Chroma implements it with
    the promoted `_chroma_safe_where`; PostgreSQL and in-memory implement it
    as identity-or-normalize because their evaluators already accept the
    canonical form.
  - `require_where_filter_protocol(backend)` — fails closed when a backend
    lacks the hook, so future backends are type-checked, not hoped.
  - `compose_namespace_where(where, namespace)` — the centralized
    namespace-scope composition used by the hookless fallback.
- **Backends hook in.** `chroma_backend.py`, `in_memory_backend.py`, and
  `postgres_backend.py` implement `normalize_scoped_where`;
  `subsystems/read.py` delegates through an `isinstance(backend,
  WhereFilterBackend)` check and falls back to `compose_namespace_where` for
  third-party backends without the hook, preserving 0.8.13 behavior.
- **Rust parity: no change needed.** The Rust stores scope natively
  (`graph_scope_pairs` in the SQL store; first-class `namespace` parameter on
  the Chroma store's `query_where`) and the Rust Chroma filter already uses
  the single-key grammar this protocol now mandates.

## Tests

- New frozen conformance batch `tests/core/test_where_filter_protocol.py`
  (8 selectors): protocol runtime-checkability, all three core backends
  implementing the protocol, fail-closed enforcement without the hook,
  Chroma output passing real `chromadb.api.types.validate_where`, in-memory
  round-trip, PostgreSQL composition compiling through SQLAlchemy, and
  `ReadSubsystem` delegation plus hookless fallback.
- `tests/core/test_namespace_scoped_reads.py` updated to exercise the
  protocol path.
- Full PR CI run green, including rust-python-interop on cpython 3.12/3.13/
  3.14 and pypy 3.11.

## Scope

- Python-side protocol and backend hooks only; no storage-format, schema, or
  public API changes. The 0.8.13 Chroma boundary behavior and the 0.8.12
  scoping semantics are unchanged. Migration to first-class `namespace`
  parameters on Python flat reads (full parity with the Rust stores) remains
  out of scope and is documented as the migration target in ADR-022.

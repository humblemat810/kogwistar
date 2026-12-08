# Kogwistar 0.8.3

## Rust source organization and parity

- Split oversized Rust API, workflow-route test, and native-answer modules into
  focused files while retaining their existing facade paths and public
  behavior.
- Keep route dispatch ordering and authorization checks unchanged, with
  explicit asynchronous helpers for the PostgreSQL effect dispatcher.
- Add high-confidence Rust-to-Python parity mappings and make the dual-language
  inventory tooling read through local Rust `include!` facades.

## Dependency security

- Upgrade the locked `serde_json` dependency from 1.0.150 to 1.0.157, addressing
  RUSTSEC-2026-0649, RUSTSEC-2026-0650, and RUSTSEC-2026-0659.
- `cargo audit` reports no remaining vulnerabilities; the three pre-existing
  allowed unsound/yanked warnings remain visible.

## Compatibility and verification

- Preserve Python and Rust public APIs, route behavior, graph semantics, and
  interpreter support; this is a source-organization and dependency-security
  patch release.
- Verify the complete native Rust workspace with all targets, the API suite,
  conversation suite, Clippy, rustfmt, Ruff, and 167 Python parity/manifest
  gates.

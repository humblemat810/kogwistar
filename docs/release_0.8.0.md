# Kogwistar 0.8.0

## Rust/Python interoperability

- Close the declared Rust capability inventory across graph, storage, runtime,
  conversation, agent, REST, MCP, and CLI surfaces, while retaining the Python
  implementations and explicit language-selection boundaries.
- Verify Rust-native request paths, Python-worker composition, backend
  interoperability, authorization, and transaction ownership against the
  documented support matrix.
- Add Rust ontology catalog and lifecycle behavior aligned with the shared
  Python contracts.
- Complete OCR graph/vector projection and rollback coverage across the
  declared in-memory, PostgreSQL, and Chroma compositions.
- Add downstream-ready Python-only, Rust-native, and mixed Python/Rust runtime
  recipes in [Tutorial 28](tutorials/28_python_rust_runtime_paths.md), tied to
  the executable runtime integration tests.

## Compatibility

- Preserve the Python public API and persisted contracts for supported
  configurations.
- Keep `Requires-Python >=3.11`, CPython native wheels, and the PyPy 3.11
  Python-authority compatibility profile.
- Chroma remains an eventual vector projection; this release does not claim
  cross-store atomicity or support for undeclared backend combinations.

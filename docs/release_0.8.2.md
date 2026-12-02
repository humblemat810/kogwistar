# Kogwistar 0.8.2

## OCR primitives

- Add provider-neutral Rust OCR batch primitives to `kogwistar-engine`, including
  Poppler `pdftoppm` rendering, page-range selection, per-page provider
  dispatch, JSON caching, isolated render directories, and partial-failure
  aggregation.
- Keep Poppler executable selection fixed inside the core primitive, and add
  optional artifact-root confinement for legacy Python callers that accept
  untrusted output paths.
- Remove caller-selected Python Poppler executable paths; trusted Poppler
  installation configuration remains owned by the parser runtime.
- Keep active OCR application models and runtime-backed provider execution in
  `kg-doc-parser`. The direct Gemini OCR path in legacy Python remains only
  for backward compatibility and is not a new Kogwistar core workflow.
- Remove legacy OCR payload logging and remove a dead prompt path that could
  accidentally promote document-derived OCR text into a system instruction.
- Keep raw retry diagnostics in logs and send only a fixed retry instruction
  back to the legacy OCR model.
- Move page-index and provider-dispatch coverage out of Kogwistar core so the
  application-level contract is tested with its owning parser repository.

## Compatibility

- Preserve the existing legacy Python OCR model exports for backward
  compatibility.
- Keep `Requires-Python >=3.11`, CPython native-wheel support, and the PyPy
  3.11 Python-authority compatibility profile unchanged.
- No graph, storage, transaction, or persisted document contract changes are
  introduced by this release.

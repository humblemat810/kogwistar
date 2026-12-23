# Kogwistar 0.8.10

## PyPy 3.12 native extension support

- Bump `pyo3` from 0.29.0 to 0.29.3. PyO3 0.29.0 cannot compile against
  PyPy 3.12: `pyo3-ffi` referenced CPython-only `PyDict_Watch`,
  `PyDict_ClearWatcher`, `PyDict_Unwatch`, and
  `PyUnstable_InterpreterFrame_*` declarations, and built artifacts
  referenced `PyPyExc_*` symbols that PyPy 3.12 does not export. 0.29.3
  guards the incompatible renames.
- Refresh the PyPy 3.12 CI constraint pins to `pydantic==2.14.4`,
  `pydantic-core==2.50.5`, and `rpds-py==2026.9.1`. The previous
  pre-PyO3-fix workaround pins built compiled extensions referencing
  `PyPyObject_*` symbols that PyPy 3.12's `libpypy3.12-c.so` does not
  export, causing
  `ImportError: undefined symbol: PyPyObject_IsInstance`.

## Deterministic SQLite lease release

- Release the Rust store's one-shot `SQLiteDatabaseLease` explicitly in a
  `finally` path instead of relying on reference-count finalization. PyPy
  has no refcount finalization, so a stale `rust` owner remained in the
  process-local authority registry and a later Python open raised
  `KOGWISTAR_SQLITE_DATABASE_ENGINE_CONFLICT` ("SQLite database is already
  open through another implementation").
- The `store_sqlite` bridge likewise releases the lease acquired by
  `native_sqlite_enter` for `open_init` operations; `native_sqlite_exit`
  is a no-op for non-transaction operations.
- On CPython the explicit release is behaviorally identical to the previous
  finalization-based release.

## CI support

- Add `scripts/pypy_stage_wheel_extension.py`, a wheel-staging seam that
  lets the PyPy CI lane run provider-free tests against the staged
  source-tree extension.
- The PyPy CI lane now verifies the PyPy 3.12 dependency wheels directly.

## Scope

- No public API, schema, or storage-format changes. The `pyo3` bump is a
  semver-compatible patch; CPython 3.12-3.14 behavior is unchanged.
- The constraint pins are CI-only and are not shipped in the wheel.
- The PyPy 3.12 lane remains experimental and non-gating; promotion rules
  in the downstream compatibility matrix still apply.

## Verification

- Frozen five-failure CI batch on PyPy 3.12 (v8.0.1, CI-parity Ubuntu
  24.04 container): baseline 5 failed, after the fix 5 passed.
- SQLite trio on PyPy 3.12: 72 passed. Rust-port and PyPy CI contract
  files: 180 passed. Same batch on CPython 3.12: 185 passed.
- Core CI on the release branch: `pypy-beta-best-effort` lane fully green
  and all gating cells green. The single red cell was an infra-cancelled
  macOS runner cell that executed zero steps; the same cell is green for
  CPython 3.13/3.14 in the same run and on `main`.

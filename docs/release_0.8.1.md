# Kogwistar 0.8.1

## Runtime observability

- Emit a correlated terminal lifecycle event for every fresh async workflow run
  outcome: completed, failed, cancelled, or suspended. This closes the run span
  in event-driven telemetry sinks such as the optional OpenTelemetry sink.
- Preserve best-effort telemetry behavior: a sink or trace-context failure does
  not change the authoritative workflow result.

## Compatibility

- No workflow result, persistence, or public API contract changes.
- Keep `Requires-Python >=3.11`, CPython native wheels, and the PyPy 3.11
  Python-authority compatibility profile unchanged.

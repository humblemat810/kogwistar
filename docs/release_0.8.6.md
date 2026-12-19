# Kogwistar 0.8.6

## ACL scope matching

- Treat unset and empty workspace or graph-space security scope as a wildcard.
- Require an exact match whenever a security scope explicitly contains a
  non-empty workspace or graph space.
- Preserve namespace authorization and graph mutation semantics.

## Verification

- Focused ACL scope unit tests: 7/7 passed.
- In-memory API tests: 53/53 passed.
- SQLite API tests: 73/73 passed, with 18 external-service cases ignored.
- PostgreSQL agentic-answer E2E: 1/1 passed.
- Full `kogwistar-api` package tests: 500/500 passed.
- Pull-request CI run `50488850347` passed.

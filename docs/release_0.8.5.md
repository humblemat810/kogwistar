# Kogwistar 0.8.5

## Lane-message projection primitives

- Restore the shared lane-message read/list primitives in the Python SQLite and
  PostgreSQL metastores.
- Preserve idempotent lane-message sends in PostgreSQL-backed consumers instead
  of failing through the abstract storage primitive.
- Keep the public projection, claim, ack, requeue, dead-letter, namespace, ACL,
  and graph semantics unchanged. No graph or ACL schema migration is required.

## Verification

- Frozen Python backend contract: 3/3 passed across in-memory, SQLite, and
  PostgreSQL.
- Broader Python lane-message suite: 42/42 passed.
- Core pull-request CI run `49191130650` passed the required matrix; the
  release CI now runs the existing Python/Rust PostgreSQL lane-message oracle
  selectors directly in the native-extension PostgreSQL parity job.
- Downstream LLM-Wiki focused regression set passed 11/11 after the repair.
- Targeted Ruff checks passed.

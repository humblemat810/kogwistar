from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Coroutine, Literal, TypeVar, cast

import sqlalchemy as sa
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from ..json_types import JsonValue
from ..implementation_selection import assert_no_python_transaction_during_rust_scope
from ..messaging.models import ProjectedLaneMessageRow
from ..typing_interfaces import SqlAlchemyConnectionLike, SqlAlchemyResultLike
from .event_envelope import EntityEventEnvelope
from .meta_lane_messages import LaneMessageMetaStoreMixin
from .postgres_backend import (
    _guard_sqlalchemy_transaction_entry,
    _set_active_conn,
    get_active_conn,
)

_SCHEMA_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# All processes must serialize the startup DDL batch.  This is deliberately a
# literal, stable PostgreSQL advisory-lock key rather than Python's randomized
# hash so independent processes and releases use the same lock.
POSTGRES_BOOTSTRAP_ADVISORY_LOCK_KEY = 748219503
logger = logging.getLogger(__name__)
T = TypeVar("T")


def _int_or_default(value: object, default: int = 0) -> int:
    """Normalize opaque SQL-driver scalar values at one boundary."""
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, (float, str)):
        try:
            return int(value)
        except (TypeError, ValueError):
            return default
    return default


def _run_coro_blocking(coro: Coroutine[Any, Any, T]) -> T:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        if sys.platform == "win32":
            runner = asyncio.Runner(loop_factory=asyncio.SelectorEventLoop)
            try:
                return runner.run(coro)
            finally:
                runner.close()
        return asyncio.run(coro)

    box: dict[str, object] = {}

    def _worker() -> None:
        try:
            box["result"] = _run_coro_blocking(coro)
        except BaseException as exc:  # pragma: no cover - thread ferry
            box["error"] = exc

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    thread.join()
    if "error" in box:
        raise cast(BaseException, box["error"])
    return cast(T, box.get("result"))


class _BufferedMappings:
    def __init__(self, rows: list[object]) -> None:
        self._rows = rows

    def all(self) -> list[dict[str, object]]:
        mappings: list[dict[str, object]] = []
        for row in self._rows:
            value = getattr(row, "_mapping", row)
            mappings.append(dict(value) if isinstance(value, Mapping) else {})
        return mappings

    def first(self) -> dict[str, object] | None:
        rows = self.all()
        return rows[0] if rows else None


class _BufferedResult:
    def __init__(self, rows: list[object], rowcount: int | None = None) -> None:
        self._rows = rows
        self.rowcount: int = rowcount if rowcount is not None else len(rows)

    def __iter__(self) -> Iterator[object]:
        return iter(self._rows)

    def fetchone(self) -> Sequence[Any] | None:
        return cast(Sequence[Any], self._rows[0]) if self._rows else None

    def first(self) -> Sequence[Any] | None:
        return self.fetchone()

    def fetchall(self) -> list[object]:
        return list(self._rows)

    def mappings(self) -> _BufferedMappings:
        return _BufferedMappings(self._rows)


class _AsyncConnectionAdapter:
    def __init__(self, conn: AsyncConnection, runner: asyncio.Runner) -> None:
        self._conn = conn
        self._runner = runner

    def invoke_sync(self, fn: Callable[[Connection], object]) -> object:
        return _run_coro_blocking(self._conn.run_sync(fn))

    async def invoke_async(self, fn: Callable[[Connection], object]) -> object:
        return await self._conn.run_sync(fn)

    def execute(self, statement: object, params: object = None) -> SqlAlchemyResultLike:
        def _execute(sync_conn: Connection) -> SqlAlchemyResultLike:
            typed_conn = cast(SqlAlchemyConnectionLike, sync_conn)
            result = (
                typed_conn.execute(statement)
                if params is None
                else typed_conn.execute(statement, params)
            )
            rows = (
                cast(list[object], list(result.fetchall()))
                if bool(getattr(result, "returns_rows", False))
                else []
            )
            return cast(
                SqlAlchemyResultLike,
                _BufferedResult(rows, getattr(result, "rowcount", None)),
            )

        return cast(SqlAlchemyResultLike, self.invoke_sync(_execute))

    def begin_nested(self) -> _AsyncNestedTransaction:
        return _AsyncNestedTransaction(self)


class _AsyncNestedTransaction:
    def __init__(self, adapter: _AsyncConnectionAdapter) -> None:
        self.adapter = adapter
        self.transaction = None

    def __enter__(self) -> _AsyncNestedTransaction:
        self.transaction = self.adapter._runner.run(
            self.adapter._conn.begin_nested().start()
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        if self.transaction is None:
            return False
        operation = (
            self.transaction.rollback()
            if exc_type is not None
            else self.transaction.commit()
        )
        self.adapter._runner.run(operation)
        return False


def _make_runner() -> asyncio.Runner:
    if sys.platform == "win32":
        return asyncio.Runner(loop_factory=asyncio.SelectorEventLoop)
    return asyncio.Runner()


@dataclass
class IndexJob:
    """Typed PostgreSQL view with the same fields as the SQLite job row."""

    job_id: str
    namespace: str
    entity_kind: str
    entity_id: str
    index_kind: str
    coalesce_key: str
    op: str
    status: str
    lease_until: str | None = None
    next_run_at: str | None = None
    max_retries: int = 10
    retry_count: int = 0
    last_error: str | None = None
    payload_json: str | None = None
    claim_token: str | None = None
    claim_attempts: int = 0
    accepted_result_json: str | None = None
    accepted_result_sha256: str | None = None
    accepted_at: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


@dataclass
class ProjectedLaneMessage:
    message_id: str
    namespace: str
    inbox_id: str
    conversation_id: str
    recipient_id: str
    sender_id: str
    msg_type: str
    status: str
    seq: int
    conversation_seq: int
    claimed_by: str | None = None
    lease_until: str | None = None
    retry_count: int = 0
    created_at: int = 0
    available_at: int = 0
    run_id: str | None = None
    step_id: str | None = None
    correlation_id: str | None = None
    payload_json: str | None = None
    error_json: str | None = None
    prev_message_id: str | None = None
    next_message_id: str | None = None
    inbox_tail_message_id: str | None = None
    conversation_tail_message_id: str | None = None


@dataclass
class EnginePostgresMetaStore(LaneMessageMetaStoreMixin):
    """Postgres-backed replacement for EngineSQLite.

    Responsibilities:
      - allocate monotonic sequence numbers (global + per-user)
      - provide a transaction context that joins the active Postgres UoW
      - persist outbox-style index jobs with leasing for derived-index convergence

    Tables (in `schema`):
      - global_seq(value BIGINT NOT NULL) single-row
      - user_seq(user_id TEXT PRIMARY KEY, value BIGINT NOT NULL)
      - index_jobs(...) durable queue
    """

    engine: sa.Engine | AsyncEngine
    schema: str = "public"
    global_table: str = "global_seq"
    user_table: str = "user_seq"
    index_jobs_table: str = "index_jobs"

    def __post_init__(self) -> None:
        if not _SCHEMA_RE.match(self.schema):
            raise ValueError(f"invalid schema: {self.schema!r}")
        _guard_sqlalchemy_transaction_entry(self.engine)
        self._is_async_engine = isinstance(self.engine, AsyncEngine)

    # ----------------------------
    # Initialization
    # ----------------------------
    def _bootstrap_identifiers(self) -> tuple[str, str, str, str, str]:
        schema = self.schema
        gt = (
            f'{schema}."{self.global_table}"'
            if self.global_table != "global_seq"
            else f"{schema}.global_seq"
        )
        ut = (
            f'{schema}."{self.user_table}"'
            if self.user_table != "user_seq"
            else f"{schema}.user_seq"
        )
        ij = (
            f"{schema}.{self.index_jobs_table}"
            if self.index_jobs_table == "index_jobs"
            else f'{schema}."{self.index_jobs_table}"'
        )
        ias = f"{schema}.index_applied_state"
        return schema, gt, ut, ij, ias

    def _bootstrap_statements(self) -> list[str]:
        schema, gt, ut, ij, ias = self._bootstrap_identifiers()
        plm = f"{schema}.projected_lane_messages"
        return [
            f"CREATE SCHEMA IF NOT EXISTS {schema}",
            f"CREATE TABLE IF NOT EXISTS {gt} (value BIGINT NOT NULL)",
            f"INSERT INTO {gt}(value) SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM {gt})",
            f"CREATE TABLE IF NOT EXISTS {ut} (user_id TEXT PRIMARY KEY, value BIGINT NOT NULL)",
            f"""
                CREATE TABLE IF NOT EXISTS {ij} (
                    job_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL DEFAULT 'default',
                    entity_kind TEXT NOT NULL,
                    entity_id TEXT NOT NULL,
                    index_kind TEXT NOT NULL,
                    coalesce_key TEXT NOT NULL,
                    op TEXT NOT NULL,
                    status TEXT NOT NULL,
                    lease_until TIMESTAMPTZ NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NULL,
                    payload_json TEXT NULL,
                    next_run_at TIMESTAMPTZ NULL,
                    max_retries INTEGER NOT NULL DEFAULT 10,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    accepted_result_json TEXT NULL,
                    accepted_result_sha256 TEXT NULL,
                    accepted_at TIMESTAMPTZ NULL
                )
            """,
            f"ALTER TABLE {ij} ADD COLUMN IF NOT EXISTS namespace TEXT NOT NULL DEFAULT 'default'",
            f"ALTER TABLE {ij} ADD COLUMN IF NOT EXISTS coalesce_key TEXT NOT NULL DEFAULT ''",
            f"ALTER TABLE {ij} ADD COLUMN IF NOT EXISTS next_run_at TIMESTAMPTZ NULL",
            f"ALTER TABLE {ij} ADD COLUMN IF NOT EXISTS max_retries INTEGER NOT NULL DEFAULT 10",
            f"ALTER TABLE {ij} ADD COLUMN IF NOT EXISTS claim_token TEXT NULL",
            f"ALTER TABLE {ij} ADD COLUMN IF NOT EXISTS claim_attempts INTEGER NOT NULL DEFAULT 0",
            f"ALTER TABLE {ij} ADD COLUMN IF NOT EXISTS accepted_result_json TEXT NULL",
            f"ALTER TABLE {ij} ADD COLUMN IF NOT EXISTS accepted_result_sha256 TEXT NULL",
            f"ALTER TABLE {ij} ADD COLUMN IF NOT EXISTS accepted_at TIMESTAMPTZ NULL",
            f"CREATE INDEX IF NOT EXISTS idx_index_jobs_status_lease ON {ij}(status, lease_until)",
            f"CREATE INDEX IF NOT EXISTS idx_index_jobs_status_next_run ON {ij}(status, next_run_at)",
            f"CREATE INDEX IF NOT EXISTS idx_index_jobs_entity ON {ij}(entity_kind, entity_id, index_kind)",
            f"CREATE INDEX IF NOT EXISTS idx_index_jobs_namespace ON {ij}(namespace)",
            f"CREATE UNIQUE INDEX IF NOT EXISTS uq_index_jobs_pending_ns_ck ON {ij}(namespace, coalesce_key) WHERE status='PENDING'",
            f"""
                CREATE TABLE IF NOT EXISTS {ias} (
                    namespace TEXT NOT NULL DEFAULT 'default',
                    coalesce_key TEXT NOT NULL,
                    applied_fingerprint TEXT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    last_job_id TEXT NULL,
                    PRIMARY KEY(namespace, coalesce_key)
                )
            """,
            f"CREATE INDEX IF NOT EXISTS idx_index_applied_state_key ON {ias}(coalesce_key)",
            f"""
                CREATE TABLE IF NOT EXISTS {plm} (
                    message_id TEXT PRIMARY KEY,
                    namespace TEXT NOT NULL DEFAULT 'default',
                    purpose TEXT NOT NULL DEFAULT 'user_visible',
                    inbox_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    recipient_id TEXT NOT NULL,
                    sender_id TEXT NOT NULL,
                    msg_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    seq BIGINT NOT NULL,
                    conversation_seq BIGINT NOT NULL,
                    claimed_by TEXT NULL,
                    lease_until TIMESTAMPTZ NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    created_at BIGINT NOT NULL,
                    available_at BIGINT NOT NULL,
                    run_id TEXT NULL,
                    step_id TEXT NULL,
                    correlation_id TEXT NULL,
                    payload_json TEXT NULL,
                    error_json TEXT NULL,
                    prev_message_id TEXT NULL,
                    next_message_id TEXT NULL,
                    inbox_tail_message_id TEXT NULL,
                    conversation_tail_message_id TEXT NULL
                )
            """,
            f"ALTER TABLE {plm} ADD COLUMN IF NOT EXISTS purpose TEXT NOT NULL DEFAULT 'user_visible'",
            f"CREATE INDEX IF NOT EXISTS idx_lane_messages_namespace_inbox_seq ON {plm}(namespace, inbox_id, seq)",
            f"CREATE INDEX IF NOT EXISTS idx_lane_messages_claim ON {plm}(namespace, inbox_id, status, available_at, lease_until)",
            f"CREATE INDEX IF NOT EXISTS idx_lane_messages_conversation_seq ON {plm}(namespace, conversation_id, conversation_seq)",
            f"""
            CREATE TABLE IF NOT EXISTS {schema}.namespace_seq (
                namespace TEXT PRIMARY KEY,
                next_seq  BIGINT NOT NULL
            )
            """,
            f"""
            INSERT INTO {schema}.namespace_seq(namespace, next_seq)
            VALUES ('default', 1)
            ON CONFLICT(namespace) DO NOTHING
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {schema}.entity_events (
                namespace    TEXT NOT NULL DEFAULT 'default',
                seq          BIGINT NOT NULL,
                event_id     TEXT NOT NULL,
                entity_kind  TEXT NOT NULL,
                entity_id    TEXT NOT NULL,
                op           TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY(namespace, seq),
                UNIQUE(event_id)
            )
            """,
            f"""
            CREATE INDEX IF NOT EXISTS idx_entity_events_aggregate
            ON {schema}.entity_events(namespace, entity_kind, entity_id, seq)
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {schema}.replay_cursors (
                namespace  TEXT NOT NULL DEFAULT 'default',
                consumer   TEXT NOT NULL,
                last_seq   BIGINT NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                PRIMARY KEY(namespace, consumer)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {schema}.named_projections (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                last_authoritative_seq BIGINT NOT NULL,
                last_materialized_seq BIGINT NOT NULL,
                projection_schema_version INTEGER NOT NULL,
                materialization_status TEXT NOT NULL,
                updated_at_ms BIGINT NOT NULL,
                PRIMARY KEY(namespace, key)
            )
            """,
            f"""
            CREATE INDEX IF NOT EXISTS idx_named_projections_namespace
            ON {schema}.named_projections(namespace, updated_at_ms)
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {schema}.workflow_design_snapshots (
                workflow_id TEXT NOT NULL,
                version BIGINT NOT NULL,
                seq BIGINT NOT NULL,
                payload_json TEXT NOT NULL,
                schema_version INTEGER NOT NULL,
                created_at_ms BIGINT NOT NULL,
                PRIMARY KEY(workflow_id, version)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {schema}.workflow_design_version_deltas (
                workflow_id TEXT NOT NULL,
                version BIGINT NOT NULL,
                prev_version BIGINT NOT NULL,
                target_seq BIGINT NOT NULL,
                forward_json TEXT NOT NULL,
                inverse_json TEXT NOT NULL,
                schema_version INTEGER NOT NULL,
                created_at_ms BIGINT NOT NULL,
                PRIMARY KEY(workflow_id, version)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {schema}.server_runs (
                run_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                workflow_id TEXT NOT NULL,
                user_id TEXT NULL,
                user_turn_node_id TEXT NULL,
                assistant_turn_node_id TEXT NULL,
                status TEXT NOT NULL,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                result_json TEXT NULL,
                error_json TEXT NULL,
                created_at_ms BIGINT NOT NULL,
                updated_at_ms BIGINT NOT NULL,
                started_at_ms BIGINT NULL,
                finished_at_ms BIGINT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS {schema}.server_run_events (
                seq BIGSERIAL PRIMARY KEY,
                run_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at_ms BIGINT NOT NULL
            )
            """,
            f"CREATE INDEX IF NOT EXISTS idx_server_runs_status ON {schema}.server_runs(status, updated_at_ms)",
            f"CREATE INDEX IF NOT EXISTS idx_server_run_events_run_seq ON {schema}.server_run_events(run_id, seq)",
            f"CREATE UNIQUE INDEX IF NOT EXISTS idx_server_run_events_recorded_transition_id "
            f"ON {schema}.server_run_events ((payload_json::jsonb->>'transition_id')) "
            "WHERE event_type='workflow.recorded_transition.v1'",
        ]

    def _run_bootstrap(self, conn: SqlAlchemyConnectionLike) -> None:
        conn.execute(
            sa.text("SELECT pg_advisory_xact_lock(:lock_key)"),
            {"lock_key": POSTGRES_BOOTSTRAP_ADVISORY_LOCK_KEY},
        )
        for stmt in self._bootstrap_statements():
            conn.execute(sa.text(stmt))

    def ensure_initialized(self) -> None:
        if self._is_async_engine:
            _run_coro_blocking(self._ensure_initialized_async())
            return
        with self.transaction() as conn:
            self._run_bootstrap(cast(SqlAlchemyConnectionLike, conn))

    async def _ensure_initialized_async(self) -> None:
        async_engine = cast(AsyncEngine, self.engine)
        async with async_engine.begin() as conn:
            await conn.execute(
                sa.text("SELECT pg_advisory_xact_lock(:lock_key)"),
                {"lock_key": POSTGRES_BOOTSTRAP_ADVISORY_LOCK_KEY},
            )
            for stmt in self._bootstrap_statements():
                await conn.execute(sa.text(stmt))

    # ----------------------------
    # Transaction helpers
    # ----------------------------
    @contextmanager
    def transaction(self) -> Iterator[SqlAlchemyConnectionLike]:
        # PostgreSQL begin-event enforcement makes external Python observation
        # read-only under Rust selection; nested work inside a Rust UoW is still
        # rejected before a second SQLAlchemy transaction can start.
        assert_no_python_transaction_during_rust_scope()
        existing = get_active_conn()
        if existing is not None:
            if isinstance(existing, _AsyncConnectionAdapter):
                with existing.begin_nested():
                    yield cast(SqlAlchemyConnectionLike, existing)
            elif isinstance(existing, AsyncConnection):
                runner = _make_runner()
                try:
                    adapter = _AsyncConnectionAdapter(existing, runner)
                    with adapter.begin_nested():
                        yield cast(SqlAlchemyConnectionLike, adapter)
                finally:
                    runner.close()
            else:
                nested = getattr(existing, "begin_nested", None)
                if callable(nested):
                    with cast(AbstractContextManager[object], nested()):
                        yield cast(SqlAlchemyConnectionLike, existing)
                else:  # pragma: no cover - defensive adapter compatibility
                    yield cast(SqlAlchemyConnectionLike, existing)
            return

        if self._is_async_engine:
            runner = _make_runner()
            async_engine = cast(AsyncEngine, self.engine)
            conn_ctx = async_engine.connect()
            conn = cast(AsyncConnection, _run_coro_blocking(conn_ctx.__aenter__()))
            txn = conn.begin()
            _run_coro_blocking(txn.start())
            adapter = _AsyncConnectionAdapter(conn, runner)
            try:
                with _set_active_conn(adapter):
                    yield cast(SqlAlchemyConnectionLike, adapter)
            except BaseException:
                _run_coro_blocking(txn.rollback())
                raise
            else:
                _run_coro_blocking(txn.commit())
            finally:
                _run_coro_blocking(conn.close())
                runner.close()
            return

        sync_engine = cast(sa.Engine, self.engine)
        with sync_engine.begin() as conn:
            with _set_active_conn(conn):
                yield cast(SqlAlchemyConnectionLike, conn)

    def lock_entity_identity(
        self, *, namespace: str, entity_kind: str, entity_id: str
    ) -> None:
        """Serialize create-once admission across application processes."""

        active = get_active_conn()
        if active is None:
            raise RuntimeError("identity locks require an active metadata transaction")
        key = f"{namespace}\x1f{entity_kind}\x1f{entity_id}"
        cast(SqlAlchemyConnectionLike, active).execute(
            sa.text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
            {"key": key},
        )

    @contextmanager
    def _queue_transaction(
        self, *, job_id: str, namespace: str
    ) -> Iterator[SqlAlchemyConnectionLike]:
        """Run queue metadata in a savepoint-aware transaction with diagnostics."""
        try:
            with self.transaction() as conn:
                yield conn
        except Exception as exc:
            logger.warning(
                "postgres_queue_rollback application_name=kogwistar pid=%s tid=%s "
                "job_id=%s namespace=%s savepoint_status=rolled_back rollback_reason=%s",
                os.getpid(),
                threading.get_ident(),
                job_id,
                namespace,
                f"{type(exc).__name__}: {exc}",
            )
            raise

    # ----------------------------
    # Global sequence
    # ----------------------------
    def next_global_seq(self) -> int:
        with self.transaction() as conn:
            gt = f"{self.schema}.global_seq"
            row = conn.execute(
                sa.text(f"UPDATE {gt} SET value = value + 1 RETURNING value")
            ).fetchone()
            if not row:
                conn.execute(
                    sa.text(
                        f"INSERT INTO {gt}(value) SELECT 0 WHERE NOT EXISTS (SELECT 1 FROM {gt})"
                    )
                )
                row = conn.execute(
                    sa.text(f"UPDATE {gt} SET value = value + 1 RETURNING value")
                ).fetchone()
            if row is None:
                raise RuntimeError("failed to allocate global sequence")
            return int(row[0])

    def current_global_seq(self) -> int:
        gt = f"{self.schema}.global_seq"
        with self.transaction() as conn:
            row = conn.execute(sa.text(f"SELECT value FROM {gt} LIMIT 1")).fetchone()
            return int(row[0]) if row else 0

    # ----------------------------
    # Per-user sequence
    # ----------------------------
    def next_user_seq(self, user_id: str) -> int:
        with self.transaction() as conn:
            ut = f"{self.schema}.user_seq"
            row = conn.execute(
                sa.text(
                    f"""
                INSERT INTO {ut}(user_id, value)
                VALUES (:user_id, 1)
                ON CONFLICT(user_id)
                DO UPDATE SET value = {ut}.value + 1
                RETURNING value
                """
                ),
                {"user_id": user_id},
            ).fetchone()
            if row is None:
                raise RuntimeError("failed to allocate user sequence")
            return int(row[0])

    def next_scoped_seq(self, scope_id: str) -> int:
        return self.next_user_seq(scope_id)

    def current_user_seq(self, user_id: str) -> int:
        ut = f"{self.schema}.user_seq"
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(f"SELECT value FROM {ut} WHERE user_id = :user_id"),
                {"user_id": user_id},
            ).fetchone()
            return int(row[0]) if row else 0

    def current_scoped_seq(self, scope_id: str) -> int:
        return self.current_user_seq(scope_id)

    def set_user_seq(self, user_id: str, value: int) -> None:
        if value < 0:
            raise ValueError("value must be >= 0")
        ut = f"{self.schema}.user_seq"
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                INSERT INTO {ut}(user_id, value)
                VALUES (:user_id, :value)
                ON CONFLICT(user_id)
                DO UPDATE SET value = EXCLUDED.value
                """
                ),
                {"user_id": user_id, "value": int(value)},
            )

    def set_scoped_seq(self, scope_id: str, value: int) -> None:
        self.set_user_seq(scope_id, value)

    # ----------------------------
    # Index jobs
    # ----------------------------

    def enqueue_index_job(
        self,
        *,
        job_id: str,
        namespace: str = "default",
        entity_kind: str,
        entity_id: str,
        index_kind: str,
        op: str,
        payload_json: str | None = None,
        max_retries: int = 10,
    ) -> str:
        """Enqueue durable derived-index work in the Postgres metastore.

        This queue is DB-backed, not an in-memory deque. Pending jobs coalesce by
        (namespace, coalesce_key), so repeated UPSERTs reuse one row while DELETE
        wins over UPSERT. The returned job_id may therefore be an existing pending
        row rather than the caller-provided id.
        """
        ij = (
            f"{self.schema}.{self.index_jobs_table}"
            if self.index_jobs_table == "index_jobs"
            else f'{self.schema}."{self.index_jobs_table}"'
        )
        coalesce_key = f"{entity_kind}:{entity_id}:{index_kind}"

        with self._queue_transaction(job_id=job_id, namespace=namespace) as conn:
            result = conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {ij}(
                        job_id, namespace, entity_kind, entity_id, index_kind, coalesce_key, op,
                        status, lease_until, next_run_at, max_retries, retry_count, last_error, payload_json, created_at, updated_at
                    )
                    VALUES (:job_id, :ns, :entity_kind, :entity_id, :index_kind, :ck, :op,
                            'PENDING', NULL, NULL, :max_retries, 0, NULL, :payload_json, NOW(), NOW())
                    ON CONFLICT (namespace, coalesce_key) WHERE status='PENDING'
                    DO UPDATE SET
                        op = CASE
                            WHEN EXCLUDED.op = 'DELETE' OR {ij}.op = 'DELETE' THEN 'DELETE'
                            ELSE EXCLUDED.op
                        END,
                        payload_json = EXCLUDED.payload_json,
                        updated_at = NOW()
                    RETURNING job_id
                    """
                ),
                {
                    "job_id": job_id,
                    "ns": namespace,
                    "entity_kind": entity_kind,
                    "entity_id": entity_id,
                    "index_kind": index_kind,
                    "ck": coalesce_key,
                    "op": op,
                    "payload_json": payload_json,
                    "max_retries": int(max_retries),
                },
            )
            row = result.fetchone()
            chosen_job_id = str(row[0]) if row else str(job_id)
            logger.debug(
                "postgres_queue_enqueue job_id=%s selected_job_id=%s namespace=%s "
                "coalesce_key=%s pid=%s tid=%s joined_transaction=%s",
                job_id,
                chosen_job_id,
                namespace,
                coalesce_key,
                os.getpid(),
                threading.get_ident(),
                get_active_conn() is not None,
            )
            return chosen_job_id

    def claim_index_jobs(
        self,
        *,
        limit: int = 50,
        lease_seconds: int = 60,
        namespace: str | None = "default",
    ) -> list[IndexJob]:
        """Lease runnable jobs from the Postgres-backed queue.

        Eligibility is decided in SQL: pending jobs whose delay has elapsed plus
        doing jobs whose lease expired. Ordering is created_at ASC, namespace
        scoping happens at claim time, and FOR UPDATE SKIP LOCKED prevents workers
        from claiming the same row concurrently. FAILED rows are terminal.
        """
        if limit <= 0:
            return []
        ij = (
            f"{self.schema}.{self.index_jobs_table}"
            if self.index_jobs_table == "index_jobs"
            else f'{self.schema}."{self.index_jobs_table}"'
        )
        namespace_sql = ""
        params: dict[str, Any] = {
            "limit": int(limit),
            "lease_seconds": int(lease_seconds),
            "claim_token": str(uuid.uuid4()),
        }
        if namespace is not None:
            namespace_sql = "AND namespace = :namespace"
            params["namespace"] = namespace
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"UPDATE {ij} SET status='FAILED', last_error='lease ownership exceeded', lease_until=NULL, claim_token=NULL, updated_at=NOW() "
                    "WHERE status='DOING' AND lease_until < NOW() AND claim_attempts >= :max_takeovers"
                ),
                {"max_takeovers": 3},
            )
            res = conn.execute(
                sa.text(
                    f"""
                    WITH candidates AS (
                        SELECT job_id
                        FROM {ij}
                        WHERE (
                            status = 'PENDING' AND (next_run_at IS NULL OR next_run_at <= NOW())
                            OR (status='DOING' AND lease_until IS NOT NULL AND lease_until < NOW())
                        )
                        {namespace_sql}
                        ORDER BY created_at ASC
                        LIMIT :limit
                        FOR UPDATE SKIP LOCKED
                    )
                    UPDATE {ij} j
                    SET status='DOING',
                        lease_until = NOW() + (:lease_seconds || ' seconds')::interval,
                        claim_token = :claim_token,
                        claim_attempts = claim_attempts + CASE WHEN j.status='DOING' THEN 1 ELSE 0 END,
                        updated_at = NOW()
                    FROM candidates c
                    WHERE j.job_id = c.job_id
                    RETURNING j.job_id, j.namespace, j.entity_kind, j.entity_id, j.index_kind, j.coalesce_key, j.op, j.status,
                              j.lease_until, j.next_run_at, j.max_retries, j.retry_count, j.last_error, j.payload_json, j.claim_token, j.claim_attempts,
                              j.created_at, j.updated_at,
                              j.accepted_result_json, j.accepted_result_sha256, j.accepted_at
                    """
                ),
                params,
            )
            rows = res.mappings().all()

        logger.debug(
            "postgres_queue_claim namespace=%s limit=%s claimed=%s pid=%s tid=%s",
            namespace,
            limit,
            len(rows),
            os.getpid(),
            threading.get_ident(),
        )

        out: list[IndexJob] = []
        for r in rows:
            out.append(
                IndexJob(
                    job_id=str(r.get("job_id")),
                    namespace=str(r.get("namespace")),
                    entity_kind=str(r.get("entity_kind")),
                    entity_id=str(r.get("entity_id")),
                    index_kind=str(r.get("index_kind")),
                    coalesce_key=str(r.get("coalesce_key")),
                    op=str(r.get("op")),
                    status=str(r.get("status")),
                    lease_until=(
                        str(r.get("lease_until"))
                        if r.get("lease_until") is not None
                        else None
                    ),
                    next_run_at=(
                        str(r.get("next_run_at"))
                        if r.get("next_run_at") is not None
                        else None
                    ),
                    max_retries=_int_or_default(r.get("max_retries"), 10),
                    retry_count=_int_or_default(r.get("retry_count")),
                    last_error=(
                        str(r.get("last_error"))
                        if r.get("last_error") is not None
                        else None
                    ),
                    payload_json=(
                        str(r.get("payload_json"))
                        if r.get("payload_json") is not None
                        else None
                    ),
                    claim_token=(str(r.get("claim_token")) if r.get("claim_token") is not None else None),
                    claim_attempts=_int_or_default(r.get("claim_attempts")),
                    created_at=(str(r.get("created_at")) if r.get("created_at") is not None else None),
                    updated_at=(str(r.get("updated_at")) if r.get("updated_at") is not None else None),
                    accepted_result_json=(str(r.get("accepted_result_json")) if r.get("accepted_result_json") is not None else None),
                    accepted_result_sha256=(str(r.get("accepted_result_sha256")) if r.get("accepted_result_sha256") is not None else None),
                    accepted_at=(str(r.get("accepted_at")) if r.get("accepted_at") is not None else None),
                )
            )
        return out

    def mark_index_job_done(self, job_id: str, *, claim_token: str | None = None) -> bool:
        ij = (
            f"{self.schema}.{self.index_jobs_table}"
            if self.index_jobs_table == "index_jobs"
            else f'{self.schema}."{self.index_jobs_table}"'
        )
        with self.transaction() as conn:
            result = conn.execute(
                sa.text(
                    f"UPDATE {ij} SET status='DONE', lease_until=NULL, claim_token=NULL, updated_at=NOW() WHERE job_id=:job_id AND status='DOING' AND (CAST(:claim_token AS TEXT) IS NULL OR (claim_token=CAST(:claim_token AS TEXT) AND lease_until IS NOT NULL AND lease_until>=NOW()))"
                ),
                {"job_id": job_id, "claim_token": claim_token},
            )
            return bool(getattr(result, "rowcount", 0))

    def accept_index_job_result(
        self,
        job_id: str,
        *,
        claim_token: str,
        result_json: str,
        result_sha256: str,
    ) -> dict[str, object]:
        """Atomically accept the first valid leased candidate."""
        ij = f"{self.schema}.{self.index_jobs_table}"
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(
                    f"SELECT status, claim_token, lease_until, accepted_result_json, accepted_result_sha256, accepted_at FROM {ij} WHERE job_id=:job_id FOR UPDATE"
                ),
                {"job_id": job_id},
            ).mappings().first()
            if row is None:
                return {"status": "rejected", "reason": "job_not_found"}
            if row.get("accepted_result_json") is not None:
                return {"status": "existing", "result_json": str(row["accepted_result_json"]), "result_sha256": str(row.get("accepted_result_sha256") or ""), "accepted_at": row.get("accepted_at")}
            now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
            valid = row.get("status") == "DOING" and row.get("claim_token") == claim_token and row.get("lease_until") is not None and row["lease_until"] >= now
            if not valid:
                return {"status": "rejected", "reason": "claim_not_valid"}
            result = conn.execute(
                sa.text(
                    f"UPDATE {ij} SET accepted_result_json=:result_json, accepted_result_sha256=:result_sha256, accepted_at=NOW(), updated_at=NOW() WHERE job_id=:job_id AND status='DOING' AND claim_token=:claim_token AND lease_until>=NOW() AND accepted_result_json IS NULL"
                ),
                {"job_id": job_id, "claim_token": claim_token, "result_json": result_json, "result_sha256": result_sha256},
            )
            if not getattr(result, "rowcount", 0):
                return {"status": "rejected", "reason": "claim_not_valid"}
            return {"status": "accepted", "result_json": result_json, "result_sha256": result_sha256}

    def get_index_job_result(self, job_id: str) -> dict[str, object] | None:
        ij = f"{self.schema}.{self.index_jobs_table}"
        with self.transaction() as conn:
            row = conn.execute(sa.text(f"SELECT accepted_result_json, accepted_result_sha256, accepted_at FROM {ij} WHERE job_id=:job_id"), {"job_id": job_id}).mappings().first()
        if row is None or row.get("accepted_result_json") is None:
            return None
        return {"status": "existing", "result_json": str(row["accepted_result_json"]), "result_sha256": str(row.get("accepted_result_sha256") or ""), "accepted_at": row.get("accepted_at")}

    def renew_index_job_lease(self, job_id: str, *, claim_token: str, lease_seconds: int) -> bool:
        ij = f"{self.schema}.{self.index_jobs_table}"
        with self.transaction() as conn:
            result = conn.execute(
                sa.text(
                    f"UPDATE {ij} SET lease_until=NOW() + (:lease_seconds || ' seconds')::interval, updated_at=NOW() "
                    "WHERE job_id=:job_id AND status='DOING' AND claim_token=:claim_token "
                    "AND (lease_until IS NULL OR lease_until >= NOW())"
                ),
                {"job_id": job_id, "claim_token": claim_token, "lease_seconds": int(lease_seconds)},
            )
            return bool(getattr(result, "rowcount", 0))

    def mark_index_job_failed(
        self, job_id: str, error: str, *, final: bool = True, claim_token: str | None = None
    ) -> None:
        """Mark a job failed.

        If final=True, job becomes terminal FAILED (DLQ) and will never be reclaimed.
        If final=False, caller should use bump_retry_and_requeue(...).
        """
        ij = (
            f"{self.schema}.{self.index_jobs_table}"
            if self.index_jobs_table == "index_jobs"
            else f"{self.schema}.{self.index_jobs_table}"
        )
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    UPDATE {ij}
                    SET status = CASE WHEN :final THEN 'FAILED' ELSE status END,
                        lease_until=NULL,
                        claim_token=NULL,
                        last_error=:err,
                        updated_at=NOW()
                    WHERE job_id=:job_id AND status='DOING' AND (CAST(:claim_token AS TEXT) IS NULL OR (claim_token=CAST(:claim_token AS TEXT) AND lease_until IS NOT NULL AND lease_until>=NOW()))
                    """
                ),
                {"job_id": job_id, "err": (error or "")[:2000], "final": bool(final), "claim_token": claim_token},
            )

    def bump_retry_and_requeue(
        self, job_id: str, error: str, *, next_run_at_seconds: int, claim_token: str | None = None
    ) -> None:
        """Advance retry state after a failed apply attempt.

        The row stays in the durable queue: retry_count increments, last_error is
        updated, status returns to PENDING with next_run_at in the future, and rows
        that exhaust max_retries are promoted to terminal FAILED. The caller chooses
        the delay and backoff policy.
        """
        ij = (
            f"{self.schema}.{self.index_jobs_table}"
            if self.index_jobs_table == "index_jobs"
            else f"{self.schema}.{self.index_jobs_table}"
        )
        delay = max(0, int(next_run_at_seconds))
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    UPDATE {ij}
                    SET retry_count = retry_count + 1,
                        last_error = :err,
                        status = CASE
                            WHEN (retry_count + 1) >= max_retries THEN 'FAILED'
                            ELSE 'PENDING'
                        END,
                        lease_until = NULL,
                        claim_token = NULL,
                        next_run_at = CASE
                            WHEN (retry_count + 1) >= max_retries THEN NULL
                            ELSE NOW() + (:delay || ' seconds')::interval
                        END,
                        updated_at = NOW()
                    WHERE job_id=:job_id AND status='DOING' AND (CAST(:claim_token AS TEXT) IS NULL OR (claim_token=CAST(:claim_token AS TEXT) AND lease_until IS NOT NULL AND lease_until>=NOW()))
                    """
                ),
                {"job_id": job_id, "err": (error or "")[:2000], "delay": delay, "claim_token": claim_token},
            )

    def requeue_index_job_at_tail(
        self,
        job_id: str,
        *,
        payload_json: str,
        delay_seconds: int = 0,
        claim_token: str | None = None,
    ) -> None:
        """Cooperatively requeue a claimed job after a bounded work slice."""
        ij = (
            f"{self.schema}.{self.index_jobs_table}"
            if self.index_jobs_table == "index_jobs"
            else f"{self.schema}.{self.index_jobs_table}"
        )
        delay = max(0, int(delay_seconds))
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    UPDATE {ij}
                    SET status='PENDING', lease_until=NULL, claim_token=NULL,
                        next_run_at=NOW() + (:delay || ' seconds')::interval,
                        payload_json=:payload_json,
                        created_at=(SELECT COALESCE(MAX(created_at), NOW()) + INTERVAL '1 microsecond' FROM {ij}),
                        updated_at=NOW()
                    WHERE job_id=:job_id AND status='DOING' AND (CAST(:claim_token AS TEXT) IS NULL OR (claim_token=CAST(:claim_token AS TEXT) AND lease_until IS NOT NULL AND lease_until>=NOW()))
                    """
                ),
                {
                    "job_id": job_id,
                    "payload_json": payload_json,
                    "delay": delay,
                    "claim_token": claim_token,
                },
            )

    def list_index_jobs(
        self,
        *,
        namespace: str | None = "default",
        status: str | None = None,
        entity_kind: str | None = None,
        entity_id: str | None = None,
        index_kind: str | None = None,
        limit: int = 1000,
    ) -> list[IndexJob]:
        ij = (
            f"{self.schema}.{self.index_jobs_table}"
            if self.index_jobs_table == "index_jobs"
            else f'{self.schema}."{self.index_jobs_table}"'
        )
        where: list[str] = []
        params: dict[str, Any] = {"limit": int(limit)}
        if namespace is not None:
            where.append("namespace = :namespace")
            params["namespace"] = namespace
        if status:
            where.append("status = :status")
            params["status"] = status
        if entity_kind:
            where.append("entity_kind = :entity_kind")
            params["entity_kind"] = entity_kind
        if entity_id:
            where.append("entity_id = :entity_id")
            params["entity_id"] = entity_id
        if index_kind:
            where.append("index_kind = :index_kind")
            params["index_kind"] = index_kind
        where_sql = ("WHERE " + " AND ".join(where)) if where else ""
        sql = sa.text(
            f"""
            SELECT job_id, namespace, entity_kind, entity_id, index_kind, coalesce_key, op, status,
                   lease_until, next_run_at, max_retries, retry_count, last_error, payload_json,
                   created_at, updated_at, claim_token, claim_attempts, accepted_result_json,
                   accepted_result_sha256, accepted_at
            FROM {ij}
            {where_sql}
            ORDER BY created_at ASC
            LIMIT :limit
            """
        )
        with self.transaction() as conn:
            rows = conn.execute(sql, params).mappings().all()
        out: list[IndexJob] = []
        for r in rows:
            out.append(
                IndexJob(
                    job_id=str(r.get("job_id")),
                    namespace=str(r.get("namespace")),
                    entity_kind=str(r.get("entity_kind")),
                    entity_id=str(r.get("entity_id")),
                    index_kind=str(r.get("index_kind")),
                    coalesce_key=str(r.get("coalesce_key")),
                    op=str(r.get("op")),
                    status=str(r.get("status")),
                    lease_until=(
                        str(r.get("lease_until"))
                        if r.get("lease_until") is not None
                        else None
                    ),
                    next_run_at=(
                        str(r.get("next_run_at"))
                        if r.get("next_run_at") is not None
                        else None
                    ),
                    max_retries=_int_or_default(r.get("max_retries"), 10),
                    retry_count=_int_or_default(r.get("retry_count")),
                    last_error=(
                        str(r.get("last_error"))
                        if r.get("last_error") is not None
                        else None
                    ),
                    payload_json=(
                        str(r.get("payload_json"))
                        if r.get("payload_json") is not None
                        else None
                    ),
                    claim_token=(
                        str(r.get("claim_token"))
                        if r.get("claim_token") is not None
                        else None
                    ),
                    claim_attempts=_int_or_default(r.get("claim_attempts")),
                    created_at=(
                        str(r.get("created_at"))
                        if r.get("created_at") is not None
                        else None
                    ),
                    updated_at=(
                        str(r.get("updated_at"))
                        if r.get("updated_at") is not None
                        else None
                    ),
                    accepted_result_json=(
                        str(r.get("accepted_result_json"))
                        if r.get("accepted_result_json") is not None
                        else None
                    ),
                    accepted_result_sha256=(
                        str(r.get("accepted_result_sha256"))
                        if r.get("accepted_result_sha256") is not None
                        else None
                    ),
                    accepted_at=(
                        str(r.get("accepted_at"))
                        if r.get("accepted_at") is not None
                        else None
                    ),
                )
            )
        return out

    def project_lane_message(
        self,
        *,
        message_id: str,
        namespace: str,
        purpose: str = "user_visible",
        inbox_id: str,
        conversation_id: str,
        recipient_id: str,
        sender_id: str,
        msg_type: str,
        status: str,
        created_at: int,
        available_at: int,
        run_id: str | None,
        step_id: str | None,
        correlation_id: str | None,
        payload_json: str | None = None,
        error_json: str | None = None,
    ) -> None:
        table = f"{self.schema}.projected_lane_messages"
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {table}(
                        message_id, namespace, purpose, inbox_id, conversation_id,
                        recipient_id, sender_id, msg_type, status,
                        seq, conversation_seq, claimed_by, lease_until,
                        retry_count, created_at, available_at, run_id,
                        step_id, correlation_id, payload_json, error_json,
                        prev_message_id, next_message_id,
                        inbox_tail_message_id, conversation_tail_message_id
                    )
                    SELECT
                        :message_id, :namespace, :purpose, :inbox_id, :conversation_id,
                        :recipient_id, :sender_id, :msg_type, :status,
                        COALESCE((
                            SELECT MAX(seq) + 1 FROM {table}
                            WHERE namespace = :namespace AND inbox_id = :inbox_id
                        ), 1),
                        COALESCE((
                            SELECT MAX(conversation_seq) + 1 FROM {table}
                            WHERE namespace = :namespace AND conversation_id = :conversation_id
                        ), 1),
                        NULL, NULL, 0, :created_at, :available_at, :run_id,
                        :step_id, :correlation_id, :payload_json, :error_json,
                        (
                            SELECT message_id FROM {table}
                            WHERE namespace = :namespace AND inbox_id = :inbox_id
                            ORDER BY seq DESC, created_at DESC
                            LIMIT 1
                        ),
                        NULL, :message_id, :message_id
                    ON CONFLICT (message_id) DO NOTHING
                    """
                ),
                {
                        "message_id": str(message_id),
                        "namespace": str(namespace),
                        "purpose": str(purpose or "user_visible"),
                        "inbox_id": str(inbox_id),
                    "conversation_id": str(conversation_id),
                    "recipient_id": str(recipient_id),
                    "sender_id": str(sender_id),
                    "msg_type": str(msg_type),
                    "status": str(status),
                    "created_at": int(created_at),
                    "available_at": int(available_at),
                    "run_id": run_id,
                    "step_id": step_id,
                    "correlation_id": correlation_id,
                    "payload_json": payload_json,
                    "error_json": error_json,
                },
            )

    def update_projected_lane_message_status(
        self,
        *,
        message_id: str,
        status: str,
        error_json: str | None = None,
    ) -> None:
        table = f"{self.schema}.projected_lane_messages"
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    UPDATE {table}
                    SET status = :status,
                        error_json = COALESCE(:error_json, error_json),
                        claimed_by = CASE WHEN :status IN ('completed','failed','cancelled') THEN NULL ELSE claimed_by END,
                        lease_until = CASE WHEN :status IN ('completed','failed','cancelled') THEN NULL ELSE lease_until END
                    WHERE message_id = :message_id
                    """
                ),
                {
                    "message_id": str(message_id),
                    "status": str(status),
                    "error_json": error_json,
                },
            )

    def claim_projected_lane_messages(
        self,
        *,
        namespace: str = "default",
        inbox_id: str,
        claimed_by: str,
        limit: int = 50,
        lease_seconds: int = 60,
        message_ids: list[str] | tuple[str, ...] | None = None,
        run_id: str | None = None,
        msg_type: str | None = None,
        recipient_id: str | None = None,
    ) -> list[ProjectedLaneMessageRow]:
        table = f"{self.schema}.projected_lane_messages"
        filters = [
            "namespace = :namespace",
            "inbox_id = :inbox_id",
            "((status = 'pending' AND available_at <= EXTRACT(EPOCH FROM NOW())::BIGINT)"
            " OR (status = 'claimed' AND lease_until IS NOT NULL AND lease_until < NOW()))",
        ]
        params: dict[str, Any] = {
            "namespace": str(namespace),
            "inbox_id": str(inbox_id),
            "claimed_by": str(claimed_by),
            "lease_seconds": int(lease_seconds),
            "limit": int(limit),
        }
        if message_ids is not None:
            ids_filter = [str(item) for item in message_ids]
            if not ids_filter:
                return []
            names = []
            for index, message_id in enumerate(ids_filter):
                name = f"message_id_{index}"
                names.append(f":{name}")
                params[name] = message_id
            filters.append("message_id IN (" + ",".join(names) + ")")
        if run_id is not None:
            filters.append("run_id = :run_id")
            params["run_id"] = str(run_id)
        if msg_type is not None:
            filters.append("msg_type = :msg_type")
            params["msg_type"] = str(msg_type)
        if recipient_id is not None:
            filters.append("recipient_id = :recipient_id")
            params["recipient_id"] = str(recipient_id)
        with self.transaction() as conn:
            rows = conn.execute(
                sa.text(
                    f"""
                    WITH picked AS (
                        SELECT message_id
                        FROM {table}
                        WHERE {' AND '.join(filters)}
                        ORDER BY seq ASC, created_at ASC
                        LIMIT :limit
                        FOR UPDATE
                    )
                    UPDATE {table} t
                    SET status = 'claimed',
                        claimed_by = :claimed_by,
                        lease_until = NOW() + (:lease_seconds || ' seconds')::interval
                    FROM picked
                    WHERE t.message_id = picked.message_id
                    RETURNING t.message_id, t.namespace, t.purpose, t.inbox_id, t.conversation_id, t.recipient_id, t.sender_id,
                              t.msg_type, t.status, t.seq, t.conversation_seq, t.claimed_by, t.lease_until,
                              t.retry_count, t.created_at, t.available_at, t.run_id, t.step_id, t.correlation_id,
                              t.payload_json, t.error_json,
                              t.prev_message_id, t.next_message_id,
                              t.inbox_tail_message_id, t.conversation_tail_message_id
                    """
                ),
                params,
            ).mappings().all()
        return [
            ProjectedLaneMessageRow(
                message_id=str(r.get("message_id")),
                namespace=str(r.get("namespace")),
                purpose=str(r.get("purpose") or "user_visible"),
                inbox_id=str(r.get("inbox_id")),
                conversation_id=str(r.get("conversation_id")),
                recipient_id=str(r.get("recipient_id")),
                sender_id=str(r.get("sender_id")),
                msg_type=str(r.get("msg_type")),
                status=str(r.get("status")),
                seq=_int_or_default(r.get("seq")),
                conversation_seq=_int_or_default(r.get("conversation_seq")),
                claimed_by=(str(r.get("claimed_by")) if r.get("claimed_by") is not None else None),
                lease_until=None,
                retry_count=_int_or_default(r.get("retry_count")),
                created_at=_int_or_default(r.get("created_at")),
                available_at=_int_or_default(r.get("available_at")),
                run_id=(str(r.get("run_id")) if r.get("run_id") is not None else None),
                step_id=(str(r.get("step_id")) if r.get("step_id") is not None else None),
                correlation_id=(str(r.get("correlation_id")) if r.get("correlation_id") is not None else None),
                payload_json=(str(r.get("payload_json")) if r.get("payload_json") is not None else None),
                error_json=(str(r.get("error_json")) if r.get("error_json") is not None else None),
                prev_message_id=(str(r.get("prev_message_id")) if r.get("prev_message_id") is not None else None),
                next_message_id=(str(r.get("next_message_id")) if r.get("next_message_id") is not None else None),
                inbox_tail_message_id=(str(r.get("inbox_tail_message_id")) if r.get("inbox_tail_message_id") is not None else None),
                conversation_tail_message_id=(str(r.get("conversation_tail_message_id")) if r.get("conversation_tail_message_id") is not None else None),
            )
            for r in rows
        ]

    def ack_projected_lane_message(self, *, message_id: str, claimed_by: str) -> None:
        table = f"{self.schema}.projected_lane_messages"
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    UPDATE {table}
                    SET status = 'completed', claimed_by = NULL, lease_until = NULL
                    WHERE message_id = :message_id
                      AND (
                        claimed_by IS NULL OR
                        (status = 'claimed' AND claimed_by = :claimed_by
                         AND lease_until >= NOW())
                      )
                    """
                ),
                {"message_id": str(message_id), "claimed_by": str(claimed_by)},
            )

    def requeue_projected_lane_message(
        self,
        *,
        message_id: str,
        claimed_by: str,
        error_json: str | None = None,
        delay_seconds: int = 0,
    ) -> None:
        table = f"{self.schema}.projected_lane_messages"
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    UPDATE {table}
                    SET status = 'pending',
                        claimed_by = NULL,
                        lease_until = NULL,
                        retry_count = retry_count + 1,
                        available_at = EXTRACT(EPOCH FROM (NOW() + (:delay_seconds || ' seconds')::interval))::BIGINT,
                        error_json = COALESCE(:error_json, error_json)
                    WHERE message_id = :message_id
                      AND (
                        claimed_by IS NULL OR
                        (status = 'claimed' AND claimed_by = :claimed_by
                         AND lease_until >= NOW())
                      )
                    """
                ),
                {
                    "message_id": str(message_id),
                    "claimed_by": str(claimed_by),
                    "delay_seconds": int(delay_seconds),
                    "error_json": error_json,
                },
            )

    def dead_letter_projected_lane_message(
        self,
        *,
        message_id: str,
        claimed_by: str,
        error_json: str | None = None,
    ) -> None:
        table = f"{self.schema}.projected_lane_messages"
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    UPDATE {table}
                    SET status = 'dead-letter', claimed_by = NULL, lease_until = NULL,
                        error_json = COALESCE(:error_json, error_json)
                    WHERE message_id = :message_id
                      AND status NOT IN ('completed', 'failed', 'cancelled', 'dead-letter')
                      AND (
                        claimed_by IS NULL OR
                        (status = 'claimed' AND claimed_by = :claimed_by
                         AND lease_until >= NOW())
                      )
                    """
                ),
                {
                    "message_id": str(message_id),
                    "claimed_by": str(claimed_by),
                    "error_json": error_json,
                },
            )

    def clear_projected_lane_messages(self, namespace: str) -> int:
        table = f"{self.schema}.projected_lane_messages"
        with self.transaction() as conn:
            result = conn.execute(
                sa.text(f"DELETE FROM {table} WHERE namespace = :namespace"),
                {"namespace": str(namespace)},
            )
            return int(result.rowcount or 0)

    def _lane_message_get_row(
        self, *, message_id: str
    ) -> ProjectedLaneMessageRow | None:
        table = f"{self.schema}.projected_lane_messages"
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(
                    f"""
                    SELECT message_id, namespace, purpose, inbox_id, conversation_id,
                           recipient_id, sender_id, msg_type, status, seq, conversation_seq,
                           claimed_by, lease_until, retry_count, created_at, available_at,
                           run_id, step_id, correlation_id, payload_json, error_json,
                           prev_message_id, next_message_id, inbox_tail_message_id,
                           conversation_tail_message_id
                    FROM {table}
                    WHERE message_id = :message_id
                    LIMIT 1
                    """
                ),
                {"message_id": str(message_id)},
            ).mappings().first()
        if row is None:
            return None
        return ProjectedLaneMessageRow(
            message_id=str(row.get("message_id")),
            namespace=str(row.get("namespace")),
            purpose=str(row.get("purpose") or "user_visible"),
            inbox_id=str(row.get("inbox_id")),
            conversation_id=str(row.get("conversation_id")),
            recipient_id=str(row.get("recipient_id")),
            sender_id=str(row.get("sender_id")),
            msg_type=str(row.get("msg_type")),
            status=str(row.get("status")),
            seq=_int_or_default(row.get("seq")),
            conversation_seq=_int_or_default(row.get("conversation_seq")),
            claimed_by=(str(row.get("claimed_by")) if row.get("claimed_by") is not None else None),
            lease_until=None,
            retry_count=_int_or_default(row.get("retry_count")),
            created_at=_int_or_default(row.get("created_at")),
            available_at=_int_or_default(row.get("available_at")),
            run_id=(str(row.get("run_id")) if row.get("run_id") is not None else None),
            step_id=(str(row.get("step_id")) if row.get("step_id") is not None else None),
            correlation_id=(str(row.get("correlation_id")) if row.get("correlation_id") is not None else None),
            payload_json=(str(row.get("payload_json")) if row.get("payload_json") is not None else None),
            error_json=(str(row.get("error_json")) if row.get("error_json") is not None else None),
            prev_message_id=(str(row.get("prev_message_id")) if row.get("prev_message_id") is not None else None),
            next_message_id=(str(row.get("next_message_id")) if row.get("next_message_id") is not None else None),
            inbox_tail_message_id=(str(row.get("inbox_tail_message_id")) if row.get("inbox_tail_message_id") is not None else None),
            conversation_tail_message_id=(str(row.get("conversation_tail_message_id")) if row.get("conversation_tail_message_id") is not None else None),
        )

    def _lane_message_list_rows(
        self,
        *,
        namespace: str | None = None,
        purpose: str | None = None,
        inbox_id: str | None = None,
        run_id: str | None = None,
        conversation_id: str | None = None,
        status: str | None = None,
        msg_type: str | None = None,
        sender_id: str | None = None,
        recipient_id: str | None = None,
        correlation_id: str | None = None,
        reply_to_message_id: str | None = None,
        created_at_gte: int | None = None,
        created_at_lte: int | None = None,
        available_at_gte: int | None = None,
        available_at_lte: int | None = None,
    ) -> list[ProjectedLaneMessageRow]:
        return self.list_projected_lane_messages(
            namespace=str(namespace or "default"),
            purpose=purpose,
            inbox_id=inbox_id,
            run_id=run_id,
            conversation_id=conversation_id,
            status=status,
            msg_type=msg_type,
            sender_id=sender_id,
            recipient_id=recipient_id,
            correlation_id=correlation_id,
            reply_to_message_id=reply_to_message_id,
            created_at_gte=created_at_gte,
            created_at_lte=created_at_lte,
            available_at_gte=available_at_gte,
            available_at_lte=available_at_lte,
            limit=None,
        )

    def list_projected_lane_messages(
        self,
        *,
        namespace: str = "default",
        purpose: str | None = None,
        inbox_id: str | None = None,
        run_id: str | None = None,
        conversation_id: str | None = None,
        status: str | None = None,
        msg_type: str | None = None,
        sender_id: str | None = None,
        recipient_id: str | None = None,
        correlation_id: str | None = None,
        reply_to_message_id: str | None = None,
        created_at_gte: int | None = None,
        created_at_lte: int | None = None,
        available_at_gte: int | None = None,
        available_at_lte: int | None = None,
        limit: int | None = 1000,
        newest_first: bool = False,
    ) -> list[ProjectedLaneMessageRow]:
        table = f"{self.schema}.projected_lane_messages"
        where = ["namespace = :namespace"]
        params: dict[str, Any] = {"namespace": str(namespace)}
        _ = reply_to_message_id
        if purpose is not None:
            where.append("purpose = :purpose")
            params["purpose"] = str(purpose)
        if inbox_id is not None:
            where.append("inbox_id = :inbox_id")
            params["inbox_id"] = str(inbox_id)
        if run_id is not None:
            where.append("run_id = :run_id")
            params["run_id"] = str(run_id)
        if conversation_id is not None:
            where.append("conversation_id = :conversation_id")
            params["conversation_id"] = str(conversation_id)
        if status is not None:
            where.append("status = :status")
            params["status"] = str(status)
        if msg_type is not None:
            where.append("msg_type = :msg_type")
            params["msg_type"] = str(msg_type)
        if sender_id is not None:
            where.append("sender_id = :sender_id")
            params["sender_id"] = str(sender_id)
        if recipient_id is not None:
            where.append("recipient_id = :recipient_id")
            params["recipient_id"] = str(recipient_id)
        if correlation_id is not None:
            where.append("correlation_id = :correlation_id")
            params["correlation_id"] = str(correlation_id)
        if created_at_gte is not None:
            where.append("created_at >= :created_at_gte")
            params["created_at_gte"] = int(created_at_gte)
        if created_at_lte is not None:
            where.append("created_at <= :created_at_lte")
            params["created_at_lte"] = int(created_at_lte)
        if available_at_gte is not None:
            where.append("available_at >= :available_at_gte")
            params["available_at_gte"] = int(available_at_gte)
        if available_at_lte is not None:
            where.append("available_at <= :available_at_lte")
            params["available_at_lte"] = int(available_at_lte)
        order_dir = "DESC" if newest_first else "ASC"
        limit_clause = ""
        if limit is not None:
            params["limit"] = int(limit)
            limit_clause = " LIMIT :limit"
        with self.transaction() as conn:
            rows = conn.execute(
                sa.text(
                    f"""
                    SELECT message_id, namespace, purpose, inbox_id, conversation_id, recipient_id, sender_id,
                           msg_type, status, seq, conversation_seq, claimed_by, lease_until,
                           retry_count, created_at, available_at, run_id, step_id, correlation_id,
                           payload_json, error_json,
                           prev_message_id, next_message_id,
                           inbox_tail_message_id, conversation_tail_message_id
                    FROM {table}
                    WHERE {' AND '.join(where)}
                    ORDER BY created_at {order_dir}, seq {order_dir}, message_id {order_dir}
                    {limit_clause}
                    """
                ),
                params,
            ).mappings().all()
        return [
            ProjectedLaneMessageRow(
                message_id=str(r.get("message_id")),
                namespace=str(r.get("namespace")),
                purpose=str(r.get("purpose") or "user_visible"),
                inbox_id=str(r.get("inbox_id")),
                conversation_id=str(r.get("conversation_id")),
                recipient_id=str(r.get("recipient_id")),
                sender_id=str(r.get("sender_id")),
                msg_type=str(r.get("msg_type")),
                status=str(r.get("status")),
                seq=_int_or_default(r.get("seq")),
                conversation_seq=_int_or_default(r.get("conversation_seq")),
                claimed_by=(str(r.get("claimed_by")) if r.get("claimed_by") is not None else None),
                lease_until=None,
                retry_count=_int_or_default(r.get("retry_count")),
                created_at=_int_or_default(r.get("created_at")),
                available_at=_int_or_default(r.get("available_at")),
                run_id=(str(r.get("run_id")) if r.get("run_id") is not None else None),
                step_id=(str(r.get("step_id")) if r.get("step_id") is not None else None),
                correlation_id=(str(r.get("correlation_id")) if r.get("correlation_id") is not None else None),
                payload_json=(str(r.get("payload_json")) if r.get("payload_json") is not None else None),
                error_json=(str(r.get("error_json")) if r.get("error_json") is not None else None),
                prev_message_id=(str(r.get("prev_message_id")) if r.get("prev_message_id") is not None else None),
                next_message_id=(str(r.get("next_message_id")) if r.get("next_message_id") is not None else None),
                inbox_tail_message_id=(str(r.get("inbox_tail_message_id")) if r.get("inbox_tail_message_id") is not None else None),
                conversation_tail_message_id=(str(r.get("conversation_tail_message_id")) if r.get("conversation_tail_message_id") is not None else None),
            )
            for r in rows
        ]

    # ----------------------------
    # Phase 2: applied fingerprints (derived index status)
    # ----------------------------

    def get_index_applied_fingerprint(
        self, *, namespace: str = "default", coalesce_key: str
    ) -> str | None:
        ias = f"{self.schema}.index_applied_state"
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(
                    f"SELECT applied_fingerprint FROM {ias} WHERE namespace=:ns AND coalesce_key=:ck"
                ),
                {"ns": namespace, "ck": coalesce_key},
            ).fetchone()
            return str(row[0]) if row and row[0] is not None else None

    def set_index_applied_fingerprint(
        self,
        *,
        namespace: str = "default",
        coalesce_key: str,
        applied_fingerprint: str | None,
        last_job_id: str | None = None,
    ) -> None:
        ias = f"{self.schema}.index_applied_state"
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {ias}(namespace, coalesce_key, applied_fingerprint, applied_at, last_job_id)
                    VALUES (:ns, :ck, :fp, NOW(), :jid)
                    ON CONFLICT(namespace, coalesce_key)
                    DO UPDATE SET applied_fingerprint = EXCLUDED.applied_fingerprint,
                                  applied_at = NOW(),
                                  last_job_id = EXCLUDED.last_job_id
                    """
                ),
                {
                    "ns": namespace,
                    "ck": coalesce_key,
                    "fp": applied_fingerprint,
                    "jid": last_job_id,
                },
            )

    # ------------------------------------------------------------------
    # Phase 2b: event log foundation
    # ------------------------------------------------------------------

    def alloc_event_seq(self, namespace: str = "default") -> int:
        schema = self.schema
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(f"""
                    INSERT INTO {schema}.namespace_seq(namespace, next_seq)
                    VALUES (:ns, 2)
                    ON CONFLICT(namespace)
                    DO UPDATE SET next_seq = {schema}.namespace_seq.next_seq + 1
                    RETURNING next_seq - 1
                """),
                {"ns": namespace},
            ).fetchone()
            if row is None:
                raise RuntimeError(f"failed to allocate event seq for namespace {namespace!r}")
            return int(row[0])

    def append_entity_event(
        self,
        *,
        namespace: str = "default",
        event_id: str,
        entity_kind: str,
        entity_id: str,
        op: str,
        payload_json: str,
    ) -> int:
        schema = self.schema
        with self.transaction() as conn:
            existing = conn.execute(
                sa.text(f"SELECT namespace, seq FROM {schema}.entity_events WHERE event_id = :eid"),
                {"eid": event_id},
            ).fetchone()
            if existing is not None:
                if str(existing[0]) != str(namespace):
                    raise ValueError(f"event_id already belongs to namespace {existing[0]!r}")
                return int(existing[1])
            seq_row = conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {schema}.namespace_seq(namespace, next_seq)
                    VALUES (:ns, 2)
                    ON CONFLICT(namespace)
                    DO UPDATE SET next_seq = {schema}.namespace_seq.next_seq + 1
                    RETURNING next_seq - 1
                    """
                ),
                {"ns": namespace},
            ).fetchone()
            if seq_row is None:
                raise RuntimeError(
                    f"failed to allocate entity event seq for namespace {namespace!r}"
                )
            seq = int(seq_row[0])
            conn.execute(
                sa.text(f"""
                    INSERT INTO {schema}.entity_events(
                        namespace, seq, event_id, entity_kind, entity_id, op, payload_json
                    )
                    VALUES (:ns, :seq, :eid, :ek, :id, :op, :payload)
                """),
                {
                    "ns": namespace,
                    "seq": seq,
                    "eid": event_id,
                    "ek": entity_kind,
                    "id": entity_id,
                    "op": op,
                    "payload": payload_json,
                },
            )
        return seq

    async def append_entity_event_async(
        self,
        *,
        namespace: str,
        event_id: str,
        entity_kind: str,
        entity_id: str,
        op: str,
        payload_json: str,
    ) -> int:
        """Append an entity event on the current async PostgreSQL transaction."""
        import asyncio

        if not self._is_async_engine:
            return await asyncio.to_thread(
                self.append_entity_event,
                namespace=namespace,
                event_id=event_id,
                entity_kind=entity_kind,
                entity_id=entity_id,
                op=op,
                payload_json=payload_json,
            )

        async def _append(conn: AsyncConnection) -> int:
            existing = await conn.execute(
                sa.text(
                    f"SELECT namespace, seq FROM {self.schema}.entity_events "
                    "WHERE event_id = :eid"
                ),
                {"eid": event_id},
            )
            row = existing.fetchone()
            if row is not None:
                if str(row[0]) != str(namespace):
                    raise ValueError(
                        f"event_id already belongs to namespace {row[0]!r}"
                    )
                return int(row[1])

            sequence = await conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {self.schema}.namespace_seq(namespace, next_seq)
                    VALUES (:ns, 2)
                    ON CONFLICT(namespace)
                    DO UPDATE SET next_seq = {self.schema}.namespace_seq.next_seq + 1
                    RETURNING next_seq - 1
                    """
                ),
                {"ns": namespace},
            )
            sequence_row = sequence.fetchone()
            if sequence_row is None:
                raise RuntimeError(
                    f"failed to allocate entity event seq for namespace {namespace!r}"
                )
            seq = int(sequence_row[0])
            await conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {self.schema}.entity_events(
                        namespace, seq, event_id, entity_kind, entity_id, op, payload_json
                    ) VALUES (:ns, :seq, :eid, :ek, :id, :op, :payload)
                    """
                ),
                {
                    "ns": namespace,
                    "seq": seq,
                    "eid": event_id,
                    "ek": entity_kind,
                    "id": entity_id,
                    "op": op,
                    "payload": payload_json,
                },
            )
            return seq

        active = get_active_conn()
        if isinstance(active, AsyncConnection):
            return await _append(active)
        async with cast(AsyncEngine, self.engine).begin() as conn:
            return await _append(conn)

    def iter_entity_events(
        self,
        *,
        namespace: str = "default",
        from_seq: int = 1,
        to_seq: int | None = None,
        batch_size: int = 500,
    ) -> Iterator[tuple[int, str, str, str, str]]:
        # PostgreSQL streams the selected range from one transaction.  Keep
        # the common projection-store signature even though this backend does
        # not need client-side paging for the current iterator.
        del batch_size
        schema = self.schema
        with self.transaction() as conn:
            if to_seq is None:
                rows = conn.execute(
                    sa.text(f"""
                        SELECT seq, entity_kind, entity_id, op, payload_json
                        FROM {schema}.entity_events
                        WHERE namespace=:ns AND seq >= :from_seq
                        ORDER BY seq ASC
                    """),
                    {"ns": namespace, "from_seq": int(from_seq)},
                )
            else:
                rows = conn.execute(
                    sa.text(f"""
                        SELECT seq, entity_kind, entity_id, op, payload_json
                        FROM {schema}.entity_events
                        WHERE namespace=:ns AND seq BETWEEN :from_seq AND :to_seq
                        ORDER BY seq ASC
                    """),
                    {"ns": namespace, "from_seq": int(from_seq), "to_seq": int(to_seq)},
                )
            for row in rows:
                yield (
                    int(row[0]),
                    str(row[1]),
                    str(row[2]),
                    str(row[3]),
                    str(row[4]),
                )

    def iter_entity_event_envelopes(
        self,
        *,
        namespace: str = "default",
        from_seq: int = 1,
        to_seq: int | None = None,
    ) -> Iterator[EntityEventEnvelope]:
        """Yield the complete immutable event envelope for archive export."""
        schema = self.schema
        with self.transaction() as conn:
            predicates = "namespace=:ns AND seq >= :from_seq"
            params: dict[str, Any] = {"ns": namespace, "from_seq": int(from_seq)}
            if to_seq is not None:
                predicates += " AND seq <= :to_seq"
                params["to_seq"] = int(to_seq)
            rows = conn.execute(sa.text(f"""
                SELECT namespace, seq, event_id, entity_kind, entity_id, op,
                       payload_json, EXTRACT(EPOCH FROM created_at)::BIGINT
                FROM {schema}.entity_events
                WHERE {predicates}
                ORDER BY seq ASC
            """), params)
            for row in rows:
                yield EntityEventEnvelope(
                    namespace=str(row[0]), seq=int(row[1]), event_id=str(row[2]),
                    entity_kind=str(row[3]), entity_id=str(row[4]), op=str(row[5]),
                    payload_json=str(row[6]), created_at=int(row[7]),
                )

    def append_entity_event_envelope(self, event: EntityEventEnvelope) -> int:
        """Import one lossless event, idempotently, into a fresh namespace."""
        if not isinstance(event, EntityEventEnvelope):
            raise TypeError("event must be an EntityEventEnvelope")
        schema = self.schema
        with self.transaction() as conn:
            existing = conn.execute(sa.text(f"""
                SELECT namespace, seq, event_id, entity_kind, entity_id, op,
                       payload_json, EXTRACT(EPOCH FROM created_at)::BIGINT
                FROM {schema}.entity_events WHERE event_id=:event_id
            """), {"event_id": event.event_id}).fetchone()
            if existing is not None:
                actual = EntityEventEnvelope(
                    namespace=str(existing[0]), seq=int(existing[1]), event_id=str(existing[2]),
                    entity_kind=str(existing[3]), entity_id=str(existing[4]), op=str(existing[5]),
                    payload_json=str(existing[6]), created_at=int(existing[7]),
                )
                if actual != event:
                    raise ValueError(f"event_id {event.event_id!r} conflicts with stored event")
                return actual.seq
            latest = _int_or_default(conn.execute(sa.text(
                f"SELECT COALESCE(MAX(seq), 0) FROM {schema}.entity_events WHERE namespace=:ns"
            ), {"ns": event.namespace}).scalar_one())
            if event.seq != latest + 1:
                raise ValueError(
                    f"event sequence for {event.namespace!r} must be {latest + 1}, got {event.seq}"
                )
            json.loads(event.payload_json)
            conn.execute(sa.text(f"""
                INSERT INTO {schema}.entity_events(
                    namespace, seq, event_id, entity_kind, entity_id, op, payload_json, created_at
                ) VALUES (:namespace, :seq, :event_id, :entity_kind, :entity_id, :op,
                          :payload_json, to_timestamp(:created_at))
            """), {
                "namespace": event.namespace, "seq": event.seq, "event_id": event.event_id,
                "entity_kind": event.entity_kind, "entity_id": event.entity_id, "op": event.op,
                "payload_json": event.payload_json, "created_at": event.created_at,
            })
            conn.execute(sa.text(f"""
                INSERT INTO {schema}.namespace_seq(namespace, next_seq) VALUES (:namespace, :next_seq)
                ON CONFLICT(namespace) DO UPDATE SET next_seq=GREATEST({schema}.namespace_seq.next_seq, EXCLUDED.next_seq)
            """), {"namespace": event.namespace, "next_seq": event.seq + 1})
        return event.seq

    def prune_entity_events_after(
        self, *, namespace: str = "default", to_seq: int
    ) -> int:
        schema = self.schema
        with self.transaction() as conn:
            res = conn.execute(
                sa.text(
                    f"""
                    DELETE FROM {schema}.entity_events
                    WHERE namespace=:ns AND seq > :to_seq
                    """
                ),
                {"ns": namespace, "to_seq": int(to_seq)},
            )
            return int(res.rowcount or 0)

    def cursor_get(self, *, namespace: str, consumer: str) -> int:
        schema = self.schema
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(f"""
                    SELECT last_seq FROM {schema}.replay_cursors
                    WHERE namespace=:ns AND consumer=:c
                """),
                {"ns": namespace, "c": consumer},
            ).fetchone()
        return int(row[0]) if row else 0

    def cursor_set(self, *, namespace: str, consumer: str, last_seq: int) -> None:
        schema = self.schema
        with self.transaction() as conn:
            conn.execute(
                sa.text(f"""
                    INSERT INTO {schema}.replay_cursors(namespace, consumer, last_seq, updated_at)
                    VALUES (:ns, :c, :s, NOW())
                    ON CONFLICT(namespace, consumer)
                    DO UPDATE SET last_seq=EXCLUDED.last_seq, updated_at=NOW()
                """),
                {"ns": namespace, "c": consumer, "s": int(last_seq)},
            )

    def get_latest_entity_event_seq(self, *, namespace: str = "default") -> int:
        schema = self.schema
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(
                    f"SELECT COALESCE(MAX(seq), 0) FROM {schema}.entity_events WHERE namespace = :ns"
                ),
                {"ns": namespace},
            ).fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _decode_named_projection_payload(raw_payload: object) -> dict[str, Any]:
        payload = json.loads(str(raw_payload)) if raw_payload is not None else {}
        if not isinstance(payload, dict):
            raise ValueError("named projection payload must deserialize to a dict")
        return payload

    def get_named_projection(self, namespace: str, key: str) -> dict[str, Any] | None:
        schema = self.schema
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(
                    f"""
                    SELECT namespace, key, payload_json,
                           last_authoritative_seq, last_materialized_seq,
                           projection_schema_version, materialization_status, updated_at_ms
                    FROM {schema}.named_projections
                    WHERE namespace = :namespace AND key = :key
                    """
                ),
                {"namespace": str(namespace), "key": str(key)},
            ).fetchone()
        if row is None:
            return None
        return {
            "namespace": str(row[0]),
            "key": str(row[1]),
            "payload": self._decode_named_projection_payload(row[2]),
            "last_authoritative_seq": int(row[3]),
            "last_materialized_seq": int(row[4]),
            "projection_schema_version": int(row[5]),
            "materialization_status": str(row[6]),
            "updated_at_ms": int(row[7]),
        }

    def replace_named_projection(
        self,
        namespace: str,
        key: str,
        payload: dict[str, Any],
        *,
        last_authoritative_seq: int,
        last_materialized_seq: int,
        projection_schema_version: int,
        materialization_status: str,
    ) -> None:
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        schema = self.schema
        updated_at_ms = int(time.time() * 1000)
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {schema}.named_projections(
                        namespace, key, payload_json,
                        last_authoritative_seq, last_materialized_seq,
                        projection_schema_version, materialization_status, updated_at_ms
                    ) VALUES (
                        :namespace, :key, :payload_json,
                        :last_authoritative_seq, :last_materialized_seq,
                        :projection_schema_version, :materialization_status, :updated_at_ms
                    )
                    ON CONFLICT(namespace, key) DO UPDATE SET
                        payload_json = EXCLUDED.payload_json,
                        last_authoritative_seq = EXCLUDED.last_authoritative_seq,
                        last_materialized_seq = EXCLUDED.last_materialized_seq,
                        projection_schema_version = EXCLUDED.projection_schema_version,
                        materialization_status = EXCLUDED.materialization_status,
                        updated_at_ms = EXCLUDED.updated_at_ms
                    """
                ),
                {
                    "namespace": str(namespace),
                    "key": str(key),
                    "payload_json": payload_json,
                    "last_authoritative_seq": int(last_authoritative_seq),
                    "last_materialized_seq": int(last_materialized_seq),
                    "projection_schema_version": int(projection_schema_version),
                    "materialization_status": str(materialization_status),
                    "updated_at_ms": updated_at_ms,
                },
            )

    def compare_and_swap_named_projection(
        self,
        namespace: str,
        key: str,
        payload: dict[str, Any],
        *,
        expected_last_authoritative_seq: int | None,
        expected_last_materialized_seq: int | None,
        last_authoritative_seq: int,
        last_materialized_seq: int,
        projection_schema_version: int,
        materialization_status: str,
    ) -> bool:
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        schema = self.schema
        updated_at_ms = int(time.time() * 1000)
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        with self.transaction() as conn:
            lock_key = json.dumps(
                [str(namespace), str(key)], separators=(",", ":")
            )
            conn.execute(
                sa.text(
                    "SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"
                ),
                {"lock_key": lock_key},
            )
            params = {
                "namespace": str(namespace),
                "key": str(key),
                "payload_json": payload_json,
                "last_authoritative_seq": int(last_authoritative_seq),
                "last_materialized_seq": int(last_materialized_seq),
                "projection_schema_version": int(projection_schema_version),
                "materialization_status": str(materialization_status),
                "updated_at_ms": updated_at_ms,
            }
            if expected_last_authoritative_seq is None and expected_last_materialized_seq is None:
                result = conn.execute(
                    sa.text(
                        f"""
                        INSERT INTO {schema}.named_projections(
                            namespace, key, payload_json,
                            last_authoritative_seq, last_materialized_seq,
                            projection_schema_version, materialization_status, updated_at_ms
                        ) VALUES (
                            :namespace, :key, :payload_json,
                            :last_authoritative_seq, :last_materialized_seq,
                            :projection_schema_version, :materialization_status, :updated_at_ms
                        ) ON CONFLICT(namespace, key) DO NOTHING
                        """
                    ),
                    params,
                )
            else:
                params.update(
                    expected_last_authoritative_seq=_int_or_default(expected_last_authoritative_seq),
                    expected_last_materialized_seq=_int_or_default(expected_last_materialized_seq),
                )
                result = conn.execute(
                    sa.text(
                        f"""
                        UPDATE {schema}.named_projections
                        SET payload_json = :payload_json,
                            last_authoritative_seq = :last_authoritative_seq,
                            last_materialized_seq = :last_materialized_seq,
                            projection_schema_version = :projection_schema_version,
                            materialization_status = :materialization_status,
                            updated_at_ms = :updated_at_ms
                        WHERE namespace = :namespace AND key = :key
                          AND last_authoritative_seq = :expected_last_authoritative_seq
                          AND last_materialized_seq = :expected_last_materialized_seq
                        """
                    ),
                    params,
                )
        return bool(result.rowcount == 1)

    def compare_and_swap_named_projections(self, updates: list[dict[str, Any]]) -> bool:
        """Atomically CAS multiple named projections in one database transaction."""
        if not updates:
            return True
        rows = sorted(updates, key=lambda item: (str(item["namespace"]), str(item["key"])))
        if len({(str(x["namespace"]), str(x["key"])) for x in rows}) != len(rows):
            raise ValueError("duplicate named projection key")
        schema = self.schema
        now = int(time.time() * 1000)
        with self.transaction() as conn:
            for item in rows:
                # PostgreSQL cannot lock a row that does not exist.  Serialize
                # the absent-row create path per logical key before checking
                # CAS expectations, otherwise two creators can both win.
                lock_key = json.dumps(
                    [str(item["namespace"]), str(item["key"])],
                    separators=(",", ":"),
                )
                conn.execute(
                    sa.text(
                        "SELECT pg_advisory_xact_lock(hashtextextended(:lock_key, 0))"
                    ),
                    {"lock_key": lock_key},
                )
                current = conn.execute(sa.text(f"SELECT last_authoritative_seq, last_materialized_seq FROM {schema}.named_projections WHERE namespace=:namespace AND key=:key FOR UPDATE"), {"namespace": str(item["namespace"]), "key": str(item["key"])}).first()
                expected_a = item.get("expected_last_authoritative_seq")
                expected_m = item.get("expected_last_materialized_seq")
                if expected_a is None and expected_m is None:
                    if current is not None:
                        return False
                elif current is None or _int_or_default(current[0]) != _int_or_default(expected_a) or _int_or_default(current[1]) != _int_or_default(expected_m):
                    return False
            for item in rows:
                params = {"namespace": str(item["namespace"]), "key": str(item["key"]), "payload_json": json.dumps(item["payload"], sort_keys=True, separators=(",", ":")), "a": int(item.get("last_authoritative_seq", 0)), "m": int(item.get("last_materialized_seq", 0)), "v": int(item.get("projection_schema_version", 1)), "status": str(item.get("materialization_status", "ready")), "now": now}
                conn.execute(sa.text(f"""INSERT INTO {schema}.named_projections(namespace,key,payload_json,last_authoritative_seq,last_materialized_seq,projection_schema_version,materialization_status,updated_at_ms) VALUES (:namespace,:key,:payload_json,:a,:m,:v,:status,:now) ON CONFLICT(namespace,key) DO UPDATE SET payload_json=EXCLUDED.payload_json,last_authoritative_seq=EXCLUDED.last_authoritative_seq,last_materialized_seq=EXCLUDED.last_materialized_seq,projection_schema_version=EXCLUDED.projection_schema_version,materialization_status=EXCLUDED.materialization_status,updated_at_ms=EXCLUDED.updated_at_ms"""), params)
        return True

    def list_named_projections(self, namespace: str) -> list[dict[str, Any]]:
        schema = self.schema
        with self.transaction() as conn:
            rows = conn.execute(
                sa.text(
                    f"""
                    SELECT namespace, key, payload_json,
                           last_authoritative_seq, last_materialized_seq,
                           projection_schema_version, materialization_status, updated_at_ms
                    FROM {schema}.named_projections
                    WHERE namespace = :namespace
                    ORDER BY key ASC
                    """
                ),
                {"namespace": str(namespace)},
            ).fetchall()
        return [
            {
                "namespace": str(row[0]),
                "key": str(row[1]),
                "payload": self._decode_named_projection_payload(row[2]),
                "last_authoritative_seq": int(row[3]),
                "last_materialized_seq": int(row[4]),
                "projection_schema_version": int(row[5]),
                "materialization_status": str(row[6]),
                "updated_at_ms": int(row[7]),
            }
            for row in rows
        ]

    def clear_named_projection(self, namespace: str, key: str) -> None:
        schema = self.schema
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    DELETE FROM {schema}.named_projections
                    WHERE namespace = :namespace AND key = :key
                    """
                ),
                {"namespace": str(namespace), "key": str(key)},
            )

    def clear_projection_namespace(self, namespace: str) -> None:
        schema = self.schema
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    DELETE FROM {schema}.named_projections
                    WHERE namespace = :namespace
                    """
                ),
                {"namespace": str(namespace)},
            )

    def get_workflow_design_projection(
        self, *, workflow_id: str
    ) -> dict[str, Any] | None:
        projection = self.get_named_projection("workflow_design", str(workflow_id))
        if projection is None:
            return None
        payload = projection.get("payload") or {}
        versions = payload.get("versions") or []
        dropped_ranges = payload.get("dropped_ranges") or []
        return {
            "workflow_id": str(workflow_id),
            "current_version": int(payload.get("current_version") or 0),
            "active_tip_version": int(payload.get("active_tip_version") or 0),
            "last_authoritative_seq": int(
                projection.get("last_authoritative_seq") or 0
            ),
            "last_materialized_seq": int(projection.get("last_materialized_seq") or 0),
            "projection_schema_version": int(
                projection.get("projection_schema_version") or 1
            ),
            "snapshot_schema_version": int(payload.get("snapshot_schema_version") or 1),
            "materialization_status": str(
                projection.get("materialization_status") or "ready"
            ),
            "updated_at_ms": int(projection.get("updated_at_ms") or 0),
            "versions": [
                {
                    "version": int(item.get("version") or 0),
                    "prev_version": int(item.get("prev_version") or 0),
                    "target_seq": int(item.get("target_seq") or 0),
                    "created_at_ms": int(item.get("created_at_ms") or 0),
                }
                for item in versions
                if isinstance(item, dict)
            ],
            "dropped_ranges": [
                {
                    "start_seq": int(item.get("start_seq") or 0),
                    "end_seq": int(item.get("end_seq") or 0),
                    "start_version": int(item.get("start_version") or 0),
                    "end_version": int(item.get("end_version") or 0),
                }
                for item in dropped_ranges
                if isinstance(item, dict)
            ],
        }

    def replace_workflow_design_projection(
        self,
        *,
        workflow_id: str,
        head: dict[str, Any],
        versions: list[dict[str, Any]],
        dropped_ranges: list[dict[str, Any]],
    ) -> None:
        payload = {
            "current_version": int(head.get("current_version") or 0),
            "active_tip_version": int(head.get("active_tip_version") or 0),
            "snapshot_schema_version": int(head.get("snapshot_schema_version") or 1),
            "versions": [
                {
                    "version": int(item.get("version") or 0),
                    "prev_version": int(item.get("prev_version") or 0),
                    "target_seq": int(item.get("target_seq") or 0),
                    "created_at_ms": int(item.get("created_at_ms") or 0),
                }
                for item in versions
            ],
            "dropped_ranges": [
                {
                    "start_seq": int(item.get("start_seq") or 0),
                    "end_seq": int(item.get("end_seq") or 0),
                    "start_version": int(item.get("start_version") or 0),
                    "end_version": int(item.get("end_version") or 0),
                }
                for item in dropped_ranges
            ],
        }
        self.replace_named_projection(
            "workflow_design",
            str(workflow_id),
            payload,
            last_authoritative_seq=int(head.get("last_authoritative_seq") or 0),
            last_materialized_seq=int(head.get("last_materialized_seq") or 0),
            projection_schema_version=int(head.get("projection_schema_version") or 1),
            materialization_status=str(head.get("materialization_status") or "ready"),
        )

    def clear_workflow_design_projection(self, *, workflow_id: str) -> None:
        self.clear_named_projection("workflow_design", str(workflow_id))

    def put_workflow_design_snapshot(
        self,
        *,
        workflow_id: str,
        version: int,
        seq: int,
        payload_json: str,
        schema_version: int,
    ) -> None:
        schema = self.schema
        now_ms = int(time.time() * 1000)
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {schema}.workflow_design_snapshots(
                        workflow_id, version, seq, payload_json, schema_version, created_at_ms
                    ) VALUES (
                        :workflow_id, :version, :seq, :payload_json, :schema_version, :created_at_ms
                    )
                    ON CONFLICT(workflow_id, version) DO UPDATE SET
                        seq = EXCLUDED.seq,
                        payload_json = EXCLUDED.payload_json,
                        schema_version = EXCLUDED.schema_version,
                        created_at_ms = EXCLUDED.created_at_ms
                    """
                ),
                {
                    "workflow_id": workflow_id,
                    "version": int(version),
                    "seq": int(seq),
                    "payload_json": payload_json,
                    "schema_version": int(schema_version),
                    "created_at_ms": now_ms,
                },
            )

    def get_workflow_design_snapshot(
        self,
        *,
        workflow_id: str,
        max_version: int,
        schema_version: int,
    ) -> dict[str, Any] | None:
        schema = self.schema
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(
                    f"""
                    SELECT workflow_id, version, seq, payload_json, schema_version, created_at_ms
                    FROM {schema}.workflow_design_snapshots
                    WHERE workflow_id = :workflow_id
                      AND version <= :max_version
                      AND schema_version = :schema_version
                    ORDER BY version DESC
                    LIMIT 1
                    """
                ),
                {
                    "workflow_id": workflow_id,
                    "max_version": int(max_version),
                    "schema_version": int(schema_version),
                },
            ).fetchone()
        if row is None:
            return None
        return {
            "workflow_id": str(row[0]),
            "version": int(row[1]),
            "seq": int(row[2]),
            "payload_json": str(row[3]),
            "schema_version": int(row[4]),
            "created_at_ms": int(row[5]),
        }

    def clear_workflow_design_snapshots(self, *, workflow_id: str) -> None:
        schema = self.schema
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"DELETE FROM {schema}.workflow_design_snapshots WHERE workflow_id = :workflow_id"
                ),
                {"workflow_id": workflow_id},
            )

    def put_workflow_design_delta(
        self,
        *,
        workflow_id: str,
        version: int,
        prev_version: int,
        target_seq: int,
        forward_json: str,
        inverse_json: str,
        schema_version: int,
    ) -> None:
        schema = self.schema
        now_ms = int(time.time() * 1000)
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {schema}.workflow_design_version_deltas(
                        workflow_id, version, prev_version, target_seq,
                        forward_json, inverse_json, schema_version, created_at_ms
                    ) VALUES (
                        :workflow_id, :version, :prev_version, :target_seq,
                        :forward_json, :inverse_json, :schema_version, :created_at_ms
                    )
                    ON CONFLICT(workflow_id, version) DO UPDATE SET
                        prev_version = EXCLUDED.prev_version,
                        target_seq = EXCLUDED.target_seq,
                        forward_json = EXCLUDED.forward_json,
                        inverse_json = EXCLUDED.inverse_json,
                        schema_version = EXCLUDED.schema_version,
                        created_at_ms = EXCLUDED.created_at_ms
                    """
                ),
                {
                    "workflow_id": workflow_id,
                    "version": int(version),
                    "prev_version": int(prev_version),
                    "target_seq": int(target_seq),
                    "forward_json": forward_json,
                    "inverse_json": inverse_json,
                    "schema_version": int(schema_version),
                    "created_at_ms": now_ms,
                },
            )

    def get_workflow_design_delta(
        self,
        *,
        workflow_id: str,
        version: int,
        schema_version: int,
    ) -> dict[str, Any] | None:
        schema = self.schema
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(
                    f"""
                    SELECT workflow_id, version, prev_version, target_seq,
                           forward_json, inverse_json, schema_version, created_at_ms
                    FROM {schema}.workflow_design_version_deltas
                    WHERE workflow_id = :workflow_id
                      AND version = :version
                      AND schema_version = :schema_version
                    """
                ),
                {
                    "workflow_id": workflow_id,
                    "version": int(version),
                    "schema_version": int(schema_version),
                },
            ).fetchone()
        if row is None:
            return None
        return {
            "workflow_id": str(row[0]),
            "version": int(row[1]),
            "prev_version": int(row[2]),
            "target_seq": int(row[3]),
            "forward_json": str(row[4]),
            "inverse_json": str(row[5]),
            "schema_version": int(row[6]),
            "created_at_ms": int(row[7]),
        }

    def clear_workflow_design_deltas(self, *, workflow_id: str) -> None:
        schema = self.schema
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"DELETE FROM {schema}.workflow_design_version_deltas WHERE workflow_id = :workflow_id"
                ),
                {"workflow_id": workflow_id},
            )

    @staticmethod
    def _decode_run_json(raw: object) -> JsonValue | None:
        if raw in (None, ""):
            return None
        return cast(JsonValue, json.loads(str(raw)))

    def create_server_run(
        self,
        *,
        run_id: str,
        conversation_id: str,
        workflow_id: str,
        user_id: str | None,
        user_turn_node_id: str,
        status: str = "queued",
    ) -> None:
        schema = self.schema
        now_ms = int(time.time() * 1000)
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {schema}.server_runs(
                        run_id, conversation_id, workflow_id, user_id,
                        user_turn_node_id, assistant_turn_node_id, status,
                        cancel_requested, result_json, error_json,
                        created_at_ms, updated_at_ms, started_at_ms, finished_at_ms
                    ) VALUES (
                        :run_id, :conversation_id, :workflow_id, :user_id,
                        :user_turn_node_id, NULL, :status,
                        0, NULL, NULL,
                        :created_at_ms, :updated_at_ms, NULL, NULL
                    )
                    """
                ),
                {
                    "run_id": run_id,
                    "conversation_id": conversation_id,
                    "workflow_id": workflow_id,
                    "user_id": user_id,
                    "user_turn_node_id": user_turn_node_id,
                    "status": status,
                    "created_at_ms": now_ms,
                    "updated_at_ms": now_ms,
                },
            )

    def get_server_run(self, run_id: str) -> dict[str, Any] | None:
        schema = self.schema
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(
                    f"""
                    SELECT run_id, conversation_id, workflow_id, user_id, user_turn_node_id,
                           assistant_turn_node_id, status, cancel_requested, result_json,
                           error_json, created_at_ms, updated_at_ms, started_at_ms, finished_at_ms
                    FROM {schema}.server_runs
                    WHERE run_id = :run_id
                    """
                ),
                {"run_id": run_id},
            ).fetchone()
        if row is None:
            return None
        status = str(row[6])
        return {
            "run_id": str(row[0]),
            "conversation_id": str(row[1]),
            "workflow_id": str(row[2]),
            "user_id": None if row[3] is None else str(row[3]),
            "user_turn_node_id": None if row[4] is None else str(row[4]),
            "assistant_turn_node_id": None if row[5] is None else str(row[5]),
            "status": status,
            "cancel_requested": bool(int(row[7] or 0)),
            "result": self._decode_run_json(row[8]),
            "error": self._decode_run_json(row[9]),
            "created_at_ms": int(row[10]),
            "updated_at_ms": int(row[11]),
            "started_at_ms": None if row[12] is None else int(row[12]),
            "finished_at_ms": None if row[13] is None else int(row[13]),
            "terminal": status in {"succeeded", "failed", "cancelled"},
        }

    def list_server_runs(
        self,
        *,
        status: str | None = None,
        workflow_id: str | None = None,
        conversation_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        schema = self.schema
        clauses = []
        params: dict[str, Any] = {"limit": int(limit)}
        if status is not None:
            clauses.append("status = :status")
            params["status"] = str(status)
        if workflow_id is not None:
            clauses.append("workflow_id = :workflow_id")
            params["workflow_id"] = str(workflow_id)
        if conversation_id is not None:
            clauses.append("conversation_id = :conversation_id")
            params["conversation_id"] = str(conversation_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.transaction() as conn:
            rows = conn.execute(
                sa.text(
                    f"""
                    SELECT run_id, conversation_id, workflow_id, user_id, user_turn_node_id,
                           assistant_turn_node_id, status, cancel_requested, result_json,
                           error_json, created_at_ms, updated_at_ms, started_at_ms, finished_at_ms
                    FROM {schema}.server_runs
                    {where}
                    ORDER BY created_at_ms DESC, run_id DESC
                    LIMIT :limit
                    """
                ),
                params,
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            status_val = str(row[6])
            out.append(
                {
                    "run_id": str(row[0]),
                    "conversation_id": str(row[1]),
                    "workflow_id": str(row[2]),
                    "user_id": None if row[3] is None else str(row[3]),
                    "user_turn_node_id": None if row[4] is None else str(row[4]),
                    "assistant_turn_node_id": None if row[5] is None else str(row[5]),
                    "status": status_val,
                    "cancel_requested": bool(int(row[7] or 0)),
                    "result": self._decode_run_json(row[8]),
                    "error": self._decode_run_json(row[9]),
                    "created_at_ms": int(row[10]),
                    "updated_at_ms": int(row[11]),
                    "started_at_ms": None if row[12] is None else int(row[12]),
                    "finished_at_ms": None if row[13] is None else int(row[13]),
                    "terminal": status_val in {"succeeded", "failed", "cancelled"},
                }
            )
        return out

    def list_server_run_events(
        self, run_id: str, *, after_seq: int = 0, limit: int = 500
    ) -> list[dict[str, Any]]:
        schema = self.schema
        with self.transaction() as conn:
            rows = conn.execute(
                sa.text(
                    f"""
                    SELECT seq, run_id, event_type, payload_json, created_at_ms
                    FROM {schema}.server_run_events
                    WHERE run_id = :run_id AND seq > :after_seq
                    ORDER BY seq ASC
                    LIMIT :limit
                    """
                ),
                {"run_id": run_id, "after_seq": int(after_seq), "limit": int(limit)},
            ).fetchall()
        return [
            {
                "seq": int(row[0]),
                "run_id": str(row[1]),
                "event_type": str(row[2]),
                "payload": self._decode_run_json(row[3]) or {},
                "created_at_ms": int(row[4]),
            }
            for row in rows
        ]

    def append_server_run_event(
        self, run_id: str, event_type: str, payload_json: str
    ) -> dict[str, Any]:
        schema = self.schema
        now_ms = int(time.time() * 1000)
        with self.transaction() as conn:
            row = conn.execute(
                sa.text(
                    f"""
                    INSERT INTO {schema}.server_run_events(run_id, event_type, payload_json, created_at_ms)
                    VALUES (:run_id, :event_type, :payload_json, :created_at_ms)
                    RETURNING seq
                    """
                ),
                {
                    "run_id": run_id,
                    "event_type": event_type,
                    "payload_json": payload_json,
                    "created_at_ms": now_ms,
                },
            ).fetchone()
            if row is None:
                raise RuntimeError("failed to append server run event")
            seq = int(row[0])
        return {
            "seq": seq,
            "run_id": run_id,
            "event_type": event_type,
            "payload": self._decode_run_json(payload_json) or {},
            "created_at_ms": now_ms,
        }

    def update_server_run(
        self,
        *,
        run_id: str,
        status: str,
        assistant_turn_node_id: str | None,
        result_json: str | None,
        error_json: str | None,
        started_at_ms: int | None,
        finished_at_ms: int | None,
        cancel_requested: bool | None = None,
    ) -> None:
        schema = self.schema
        now_ms = int(time.time() * 1000)
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    UPDATE {schema}.server_runs
                    SET status = :status,
                        assistant_turn_node_id = :assistant_turn_node_id,
                        result_json = :result_json,
                        error_json = :error_json,
                        started_at_ms = :started_at_ms,
                        finished_at_ms = :finished_at_ms,
                        cancel_requested = COALESCE(:cancel_requested, cancel_requested),
                        updated_at_ms = :updated_at_ms
                    WHERE run_id = :run_id
                    """
                ),
                {
                    "run_id": run_id,
                    "status": status,
                    "assistant_turn_node_id": assistant_turn_node_id,
                    "result_json": result_json,
                    "error_json": error_json,
                    "started_at_ms": started_at_ms,
                    "finished_at_ms": finished_at_ms,
                    "cancel_requested": (
                        None
                        if cancel_requested is None
                        else int(bool(cancel_requested))
                    ),
                    "updated_at_ms": now_ms,
                },
            )

    def request_server_run_cancel(self, *, run_id: str) -> None:
        schema = self.schema
        now_ms = int(time.time() * 1000)
        with self.transaction() as conn:
            conn.execute(
                sa.text(
                    f"""
                    UPDATE {schema}.server_runs
                    SET cancel_requested = 1,
                        status = CASE
                            WHEN status IN ('cancelled', 'failed', 'succeeded') THEN status
                            ELSE 'cancelling'
                        END,
                        updated_at_ms = :updated_at_ms
                    WHERE run_id = :run_id
                    """
                ),
                {"run_id": run_id, "updated_at_ms": now_ms},
            )

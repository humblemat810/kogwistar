from __future__ import annotations

import asyncio
import contextvars
import threading
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import fields
from pathlib import Path
from typing import Any, NoReturn, Protocol, TYPE_CHECKING, TypeVar, cast

from kogwistar._rust_bridge import store_sqlite
from kogwistar.engine_core.engine_sqlite import (
    IndexJobRow,
    ProjectedLaneMessageSqlRow,
    _stage1_equality_filter,
)
from kogwistar.json_types import JsonObject, JsonValue
from kogwistar.implementation_selection import assert_transaction_entry_allowed

from .event_envelope import EntityEventEnvelope

if TYPE_CHECKING:
    from .engine_sqlite import EngineSQLite

_INDEX_JOB_FIELDS = {field.name for field in fields(IndexJobRow)}
_LANE_MESSAGE_FIELDS = {field.name for field in fields(ProjectedLaneMessageSqlRow)}
_RustResultT = TypeVar("_RustResultT")


def _index_job_row(value: dict[str, Any]) -> IndexJobRow:
    return IndexJobRow(**{key: item for key, item in value.items() if key in _INDEX_JOB_FIELDS})


def _lane_message_row(value: dict[str, Any]) -> ProjectedLaneMessageSqlRow:
    return ProjectedLaneMessageSqlRow(
        **{key: item for key, item in value.items() if key in _LANE_MESSAGE_FIELDS}
    )


class RustSQLiteConnectionUnavailable(RuntimeError):
    """Raised when Rust authority code asks for a raw Python SQLite writer."""


class _TransactionToken(Protocol):
    value: str


class _RustTransactionToken:
    def __init__(self, value: str, owner_id: str) -> None:
        self.value = value
        self.owner_id = owner_id

    def execute(self, *args: object, **kwargs: object) -> NoReturn:
        raise RustSQLiteConnectionUnavailable(
            "raw SQL is unavailable while KOGWISTAR_IMPL_META_STORE=rust; "
            "use a meta-store capability method"
        )


class RustEngineSQLite:
    """Python-compatible meta facade with Rust as sole SQLite writer."""

    sqlite_implementation = "rust"

    def __init__(self, persistent_directory: Path, filename: str = "engine.db") -> None:
        self.persistent_directory = Path(persistent_directory)
        self.db_path = self.persistent_directory / filename
        self._authority_id = uuid.uuid4().hex
        self._transaction_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            f"kogwistar_rust_sqlite_transaction_{id(self)}", default=None
        )
        self._session_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
            f"kogwistar_rust_sqlite_session_depth_{id(self)}", default=0
        )
        self._transaction_lock = threading.Lock()
        self._call_lock = threading.RLock()

    def _call(self, kind: str, **values: JsonValue) -> _RustResultT:  # pyright: ignore[reportInvalidTypeVarUse]
        """Call the Rust JSON boundary with an explicit caller result type.

        The native bridge returns decoded JSON whose concrete shape is defined
        by ``kind``.  Keeping the boundary generic lets each facade method
        state its existing result contract without leaking an untyped ``Any``
        through the whole meta-store facade.
        """
        with self._call_lock:
            return cast(
                _RustResultT,
                store_sqlite(
                    path=self.db_path,
                    operation={"kind": kind, **values},
                    transaction_id=self._transaction_id.get(),
                    reuse_session=(
                        self._transaction_id.get() is not None
                        or self._session_depth.get() > 0
                    ),
                ),
            )

    @property
    def transaction_active(self) -> bool:
        """Whether this facade currently owns an explicit native transaction."""
        return self._transaction_id.get() is not None

    def execute_batch(
        self, operations: Sequence[JsonObject], *, abort: bool = False
    ) -> list[JsonValue]:
        """Execute several compatible store operations across one native seam.

        The Rust store owns one immediate transaction for the batch. Existing
        one-operation methods remain unchanged; callers opt into this path only
        when the operations are intentionally atomic and do not require an
        externally visible commit between individual items.
        """
        if not operations:
            return []
        if self.transaction_active:
            raise RuntimeError(
                "Rust store batches cannot be nested inside an active transaction; "
                "use individual operations or make the batch the transaction owner"
            )
        result = self._call(
            "batch",
            operations=[dict(operation) for operation in operations],
            abort=abort,
        )
        if not isinstance(result, list):
            raise RuntimeError("Rust SQLite batch returned a non-list result")
        return cast(list[JsonValue], result)

    def ensure_initialized(self) -> None:
        self.persistent_directory.mkdir(parents=True, exist_ok=True)
        self._call("open_init")

    def close(self) -> None:
        """Release the native cached SQLite handle for this facade path."""
        self._call("close")

    @contextmanager
    def session(self) -> Iterator[RustEngineSQLite]:
        """Reuse one Rust-owned SQLite connection for this execution context.

        A session is useful for a request or worker performing several
        operations. It avoids reopening the database and rerunning schema
        initialization for every read. Nested sessions share the outer
        connection; a transaction inside a session retains it after commit.
        """
        from .sqlite_context import sqlite_execution_context

        with sqlite_execution_context("rust"):
            depth = self._session_depth.get()
            token = self._session_depth.set(depth + 1)
            initialized = False
            try:
                if depth == 0:
                    self.ensure_initialized()
                    initialized = True
                yield self
            finally:
                try:
                    if depth == 0 and initialized:
                        self.close()
                finally:
                    self._session_depth.reset(token)

    def connect(self) -> None:
        raise RustSQLiteConnectionUnavailable(
            "raw Python SQLite connection would create a second writer while "
            "KOGWISTAR_IMPL_META_STORE=rust"
        )

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[_TransactionToken]:
        if self._transaction_id.get() is not None:
            with self._transaction_scope(immediate=immediate) as token:
                yield token
            return
        with self._transaction_lock:
            with self._transaction_scope(immediate=immediate) as token:
                yield token

    def lock_entity_identity(
        self, *, namespace: str, entity_kind: str, entity_id: str
    ) -> None:
        """Use the active native ``BEGIN IMMEDIATE`` transaction as identity lock."""
        del namespace, entity_kind, entity_id
        if not self.transaction_active:
            raise RustSQLiteConnectionUnavailable(
                "identity locks require an active Rust SQLite transaction"
            )

    @asynccontextmanager
    async def async_transaction(
        self, *, immediate: bool = True
    ) -> AsyncIterator[_TransactionToken]:
        """Serialize async UoWs with sync callers of this Rust SQLite facade."""
        if self._transaction_id.get() is not None:
            with self._transaction_scope(immediate=immediate) as token:
                yield token
            return

        acquire = asyncio.create_task(asyncio.to_thread(self._transaction_lock.acquire))
        try:
            await asyncio.shield(acquire)
        except asyncio.CancelledError:
            await acquire
            self._transaction_lock.release()
            raise
        try:
            with self._transaction_scope(immediate=immediate) as token:
                yield token
        finally:
            self._transaction_lock.release()

    @contextmanager
    def _transaction_scope(self, *, immediate: bool) -> Iterator[_TransactionToken]:
        from .sqlite_context import sqlite_execution_context

        assert_transaction_entry_allowed()
        del immediate
        with sqlite_execution_context("rust"):
            current = self._transaction_id.get()
            if current is not None:
                yield _RustTransactionToken(current, self._authority_id)
                return
            transaction_id = uuid.uuid4().hex
            token = self._transaction_id.set(transaction_id)
            try:
                self._call("begin_transaction")
                try:
                    yield _RustTransactionToken(transaction_id, self._authority_id)
                except BaseException:
                    self._call("rollback_transaction")
                    raise
                else:
                    self._call("commit_transaction")
            finally:
                try:
                    if self._session_depth.get() == 0:
                        self._call("close")
                finally:
                    self._transaction_id.reset(token)

    def next_global_seq(self) -> int:
        return int(self._call("next_global_seq"))

    def next_global_seq_conn(self, conn: _TransactionToken) -> int:
        self._require_token(conn)
        return self.next_global_seq()

    def current_global_seq(self) -> int:
        return int(self._call("current_global_seq"))

    def next_user_seq(self, user_id: str) -> int:
        return int(self._call("next_user_seq", user_id=user_id))

    def next_scoped_seq(self, scope_id: str) -> int:
        return int(self._call("next_scoped_seq", scope_id=scope_id))

    def next_user_seq_conn(self, conn: _TransactionToken, user_id: str) -> int:
        self._require_token(conn)
        return self.next_user_seq(user_id)

    def current_user_seq(self, user_id: str) -> int:
        return int(self._call("current_user_seq", user_id=user_id))

    def current_scoped_seq(self, scope_id: str) -> int:
        return int(self._call("current_scoped_seq", scope_id=scope_id))

    def set_user_seq(self, user_id: str, value: int) -> None:
        self._call("set_user_seq", user_id=user_id, value=int(value))

    def set_scoped_seq(self, scope_id: str, value: int) -> None:
        self._call("set_scoped_seq", scope_id=scope_id, value=int(value))

    def set_user_seq_conn(
        self, conn: _TransactionToken, user_id: str, value: int
    ) -> None:
        self._require_token(conn)
        self.set_user_seq(user_id, value)

    def _require_token(self, conn: _TransactionToken) -> None:
        active = self._transaction_id.get()
        if (
            not isinstance(conn, _RustTransactionToken)
            or conn.value != active
            or conn.owner_id != self._authority_id
        ):
            raise RustSQLiteConnectionUnavailable("stale Rust SQLite transaction token")

    def enqueue_index_job(self, **values: JsonValue) -> str:
        return str(self._call("enqueue_index_job", **values))

    def claim_index_jobs(
        self, *, limit: int = 50, lease_seconds: int = 60, namespace: str | None = "default"
    ) -> list[IndexJobRow]:
        rows = self._call(
            "claim_index_jobs", limit=limit, lease_seconds=lease_seconds, namespace=namespace
        )
        return [_index_job_row(row) for row in rows]

    def mark_index_job_done(self, job_id: str, *, claim_token: str | None = None) -> bool:
        return bool(self._call("mark_index_job_done", job_id=job_id, claim_token=claim_token))

    def accept_index_job_result(
        self,
        job_id: str,
        *,
        claim_token: str,
        result_json: str,
        result_sha256: str,
    ) -> dict[str, Any]:
        return dict(self._call(
            "accept_index_job_result",
            job_id=job_id,
            claim_token=claim_token,
            result_json=result_json,
            result_sha256=result_sha256,
        ))

    def get_index_job_result(self, job_id: str) -> dict[str, Any] | None:
        value = self._call("get_index_job_result", job_id=job_id)
        return None if value is None else dict(value)

    def mark_index_job_failed(
        self,
        job_id: str,
        error: str,
        *,
        final: bool = True,
        claim_token: str | None = None,
    ) -> None:
        self._call(
            "mark_index_job_failed",
            job_id=job_id,
            error=error,
            final=final,
            claim_token=claim_token,
        )

    def bump_retry_and_requeue(
        self,
        job_id: str,
        error: str,
        *,
        next_run_at_seconds: int,
        claim_token: str | None = None,
    ) -> None:
        self._call(
            "bump_retry_and_requeue",
            job_id=job_id,
            error=error,
            next_run_at_seconds=next_run_at_seconds,
            claim_token=claim_token,
        )

    def renew_index_job_lease(
        self, job_id: str, *, claim_token: str, lease_seconds: int
    ) -> bool:
        return bool(
            self._call(
                "renew_index_job_lease",
                job_id=job_id,
                claim_token=claim_token,
                lease_seconds=lease_seconds,
            )
        )

    def requeue_index_job_at_tail(
        self,
        job_id: str,
        *,
        payload_json: str,
        delay_seconds: int = 0,
        claim_token: str | None = None,
    ) -> None:
        self._call(
            "requeue_index_job_at_tail",
            job_id=job_id,
            payload_json=payload_json,
            delay_seconds=delay_seconds,
            claim_token=claim_token,
        )

    def list_index_jobs(
        self,
        *,
        status: str | None = None,
        entity_kind: str | None = None,
        entity_id: str | None = None,
        index_kind: str | None = None,
        namespace: str | None = "default",
        limit: int = 1000,
    ) -> list[IndexJobRow]:
        rows = self._call(
            "list_index_jobs",
            status=status,
            entity_kind=entity_kind,
            entity_id=entity_id,
            index_kind=index_kind,
            namespace=namespace,
            limit=limit,
        )
        return [_index_job_row(row) for row in rows]

    def get_index_applied_fingerprint(
        self, *, namespace: str = "default", coalesce_key: str
    ) -> str | None:
        value = self._call(
            "get_index_applied_fingerprint",
            namespace=namespace,
            coalesce_key=coalesce_key,
        )
        return None if value is None else str(value)

    def set_index_applied_fingerprint(
        self,
        *,
        namespace: str = "default",
        coalesce_key: str,
        applied_fingerprint: str | None,
        last_job_id: str | None = None,
    ) -> None:
        self._call(
            "set_index_applied_fingerprint",
            namespace=namespace,
            coalesce_key=coalesce_key,
            applied_fingerprint=applied_fingerprint,
            last_job_id=last_job_id,
        )

    def alloc_event_seq(self, namespace: str = "default") -> int:
        return int(self._call("alloc_event_seq", namespace=namespace))

    def append_entity_event(self, **values: JsonValue) -> int:
        return int(self._call("raw_append", **values)["seq"])

    def append_entity_event_envelope(self, event: EntityEventEnvelope) -> int:
        """Import one lossless event through the Rust transaction boundary."""
        if not isinstance(event, EntityEventEnvelope):
            raise TypeError("event must be an EntityEventEnvelope")
        result = self._call(
            "raw_restore",
            namespace=event.namespace,
            seq=int(event.seq),
            event_id=event.event_id,
            entity_kind=event.entity_kind,
            entity_id=event.entity_id,
            op=event.op,
            payload_json=event.payload_json,
            created_at=int(event.created_at),
        )
        return int(result["seq"])

    def iter_entity_events(
        self,
        *,
        namespace: str = "default",
        from_seq: int = 1,
        to_seq: int | None = None,
        batch_size: int = 500,
    ) -> Iterator[tuple[int, str, str, str, str]]:
        after_seq = int(from_seq) - 1
        while True:
            rows = self._call(
                "exclusive_raw_replay",
                namespace=namespace,
                after_seq=after_seq,
                limit=batch_size,
            )
            if to_seq is not None:
                rows = [row for row in rows if int(row["seq"]) <= int(to_seq)]
            if not rows:
                return
            for row in rows:
                yield (
                    int(row["seq"]),
                    str(row["entity_kind"]),
                    str(row["entity_id"]),
                    str(row["op"]),
                    str(row["payload_json"]),
                )
            after_seq = int(rows[-1]["seq"])
            if len(rows) < batch_size or (to_seq is not None and after_seq >= to_seq):
                return

    def iter_entity_event_envelopes(
        self,
        *,
        namespace: str = "default",
        from_seq: int = 1,
        to_seq: int | None = None,
        batch_size: int = 500,
    ) -> Iterator[EntityEventEnvelope]:
        """Read the Rust raw replay envelope without changing legacy tuples."""
        after_seq = int(from_seq) - 1
        while True:
            rows = self._call(
                "exclusive_raw_replay",
                namespace=namespace,
                after_seq=after_seq,
                limit=int(batch_size),
            )
            if to_seq is not None:
                rows = [row for row in rows if int(row["seq"]) <= int(to_seq)]
            if not rows:
                return
            for row in rows:
                yield EntityEventEnvelope.from_mapping(row)
            after_seq = int(rows[-1]["seq"])
            if len(rows) < int(batch_size) or (to_seq is not None and after_seq >= int(to_seq)):
                return

    def prune_entity_events_after(self, *, namespace: str = "default", to_seq: int) -> int:
        return int(
            self._call("prune_entity_events_after", namespace=namespace, to_seq=to_seq)
        )

    def cursor_get(self, *, namespace: str, consumer: str) -> int:
        return int(self._call("cursor_get", namespace=namespace, consumer=consumer)["last_seq"])

    def cursor_set(self, *, namespace: str, consumer: str, last_seq: int) -> None:
        self._call(
            "legacy_cursor_set",
            namespace=namespace,
            consumer=consumer,
            last_seq=last_seq,
        )

    def get_latest_entity_event_seq(self, *, namespace: str = "default") -> int:
        return int(self._call("latest_retained_event_seq", namespace=namespace))

    def get_named_projection(self, namespace: str, key: str) -> dict[str, Any] | None:
        return self._call("get_named_projection", namespace=namespace, key=key)

    def replace_named_projection(
        self, namespace: str, key: str, payload: dict[str, Any], **values: JsonValue
    ) -> None:
        self._call(
            "replace_named_projection",
            namespace=namespace,
            key=key,
            payload=payload,
            **values,
        )

    def compare_and_swap_named_projection(
        self, namespace: str, key: str, payload: dict[str, Any], **values: JsonValue
    ) -> bool:
        return bool(
            self._call(
                "compare_and_swap_named_projection",
                namespace=namespace,
                key=key,
                payload=payload,
                **values,
            )
        )

    def compare_and_swap_named_projections(
        self, updates: list[JsonObject]
    ) -> bool:
        """Atomically CAS several named projections in one Rust transaction."""
        updates_payload: JsonValue = cast(JsonValue, updates)
        return bool(
            self._call(
                "compare_and_swap_named_projections",
                updates=updates_payload,
            )
        )

    def list_named_projections(self, namespace: str) -> list[dict[str, Any]]:
        return list(self._call("list_named_projections", namespace=namespace))

    def clear_named_projection(self, namespace: str, key: str) -> None:
        self._call("clear_named_projection", namespace=namespace, key=key)

    def clear_projection_namespace(self, namespace: str) -> None:
        self._call("clear_projection_namespace", namespace=namespace)

    def get_stage1_node_projection(
        self, namespace: str, node_id: str
    ) -> dict[str, Any] | None:
        row = self._call(
            "get_stage1_node_projection", namespace=namespace, key=node_id
        )
        if row is not None:
            return row
        return self._call(
            "get_stage1_node_projection", namespace=namespace, key=f"node:{node_id}"
        )

    def list_stage1_node_projections(self, namespace: str) -> list[dict[str, Any]]:
        return list(
            self._call("list_stage1_node_projections", namespace=namespace)
        )

    def replace_stage1_node_projection(
        self,
        namespace: str,
        node_id: str,
        payload: dict[str, Any],
        **values: JsonValue,
    ) -> None:
        self._call(
            "replace_stage1_node_projection",
            namespace=namespace,
            key=node_id,
            payload=payload,
            **values,
        )

    def clear_stage1_node_projection(self, namespace: str, node_id: str) -> None:
        self._call(
            "clear_stage1_node_projection", namespace=namespace, key=node_id
        )
        if not node_id.startswith(("node:", "edge:")):
            self._call(
                "clear_stage1_node_projection", namespace=namespace, key=f"node:{node_id}"
            )

    def clear_stage1_node_projection_if_current(
        self, namespace: str, node_id: str, expected_last_authoritative_seq: int
    ) -> bool:
        return bool(
            self._call(
                "clear_stage1_node_projection_if_current",
                namespace=namespace,
                key=node_id,
                expected_last_authoritative_seq=int(expected_last_authoritative_seq),
            )
        )

    def query_stage1_node_projections(
        self,
        namespace: str,
        *,
        ids: list[str] | None = None,
        entity_kind: str | None = None,
        metadata: dict[str, Any] | None = None,
        limit: int | None = 200,
    ) -> list[dict[str, Any]]:
        wanted_metadata, impossible_filter = _stage1_equality_filter(metadata)
        if impossible_filter:
            return []
        if limit is not None and int(limit) <= 0:
            return []
        wanted_ids = {str(value) for value in ids} if ids is not None else None
        result: list[dict[str, Any]] = []
        for row in self.list_stage1_node_projections(namespace):
            payload = row.get("payload")
            if not isinstance(payload, dict):
                continue
            if entity_kind is not None and payload.get("entity_kind") != entity_kind:
                continue
            payload_id = str(payload.get("id") or row["key"])
            if wanted_ids is not None and payload_id not in wanted_ids:
                continue
            row_metadata = payload.get("metadata") if isinstance(payload, dict) else None
            if not isinstance(row_metadata, dict):
                row_metadata = {}
            if any(row_metadata.get(key) != value for key, value in wanted_metadata.items()):
                continue
            result.append(row)
            if limit is not None and len(result) >= int(limit):
                break
        return result

    def get_workflow_design_projection(self, *, workflow_id: str) -> dict[str, Any] | None:
        projection = self.get_named_projection("workflow_design", workflow_id)
        if projection is None:
            return None
        payload = projection.get("payload") or {}
        return {
            "workflow_id": workflow_id,
            "current_version": int(payload.get("current_version") or 0),
            "active_tip_version": int(payload.get("active_tip_version") or 0),
            "last_authoritative_seq": int(projection.get("last_authoritative_seq") or 0),
            "last_materialized_seq": int(projection.get("last_materialized_seq") or 0),
            "projection_schema_version": int(projection.get("projection_schema_version") or 1),
            "snapshot_schema_version": int(payload.get("snapshot_schema_version") or 1),
            "materialization_status": str(projection.get("materialization_status") or "ready"),
            "versions": list(payload.get("versions") or []),
            "dropped_ranges": list(payload.get("dropped_ranges") or []),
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
            "workflow_id": workflow_id,
            "current_version": int(head.get("current_version") or 0),
            "active_tip_version": int(head.get("active_tip_version") or 0),
            "snapshot_schema_version": int(head.get("snapshot_schema_version") or 1),
            "versions": versions,
            "dropped_ranges": dropped_ranges,
        }
        self.replace_named_projection(
            "workflow_design",
            workflow_id,
            payload,
            last_authoritative_seq=int(head.get("last_authoritative_seq") or 0),
            last_materialized_seq=int(head.get("last_materialized_seq") or 0),
            projection_schema_version=int(head.get("projection_schema_version") or 1),
            materialization_status=str(head.get("materialization_status") or "ready"),
        )

    def clear_workflow_design_projection(self, *, workflow_id: str) -> None:
        self.clear_named_projection("workflow_design", workflow_id)

    def put_workflow_design_snapshot(self, **values: JsonValue) -> None:
        self._call("put_workflow_design_snapshot", **values)

    def get_workflow_design_snapshot(self, **values: JsonValue) -> dict[str, Any] | None:
        return self._call("get_workflow_design_snapshot", **values)

    def clear_workflow_design_snapshots(self, *, workflow_id: str) -> None:
        self._call("clear_workflow_design_snapshots", workflow_id=workflow_id)

    def put_workflow_design_delta(self, **values: JsonValue) -> None:
        self._call("put_workflow_design_delta", **values)

    def get_workflow_design_delta(self, **values: JsonValue) -> dict[str, Any] | None:
        return self._call("get_workflow_design_delta", **values)

    def clear_workflow_design_deltas(self, *, workflow_id: str) -> None:
        self._call("clear_workflow_design_deltas", workflow_id=workflow_id)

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
        self._call(
            "create_server_run",
            run_id=run_id,
            conversation_id=conversation_id,
            workflow_id=workflow_id,
            user_id=user_id,
            user_turn_node_id=user_turn_node_id,
            status=status,
        )

    def get_server_run(self, run_id: str) -> JsonObject | None:
        return self._call("get_server_run", run_id=run_id)

    def list_server_runs(
        self,
        *,
        status: str | None = None,
        workflow_id: str | None = None,
        conversation_id: str | None = None,
        limit: int = 100,
    ) -> list[JsonObject]:
        return list(
            self._call(
                "list_server_runs",
                status=status,
                workflow_id=workflow_id,
                conversation_id=conversation_id,
                limit=limit,
            )
        )

    def list_server_run_events(
        self, run_id: str, *, after_seq: int = 0, limit: int = 500
    ) -> list[JsonObject]:
        return list(
            self._call(
                "list_server_run_events",
                run_id=run_id,
                after_seq=after_seq,
                limit=limit,
            )
        )

    def append_server_run_event(
        self, run_id: str, event_type: str, payload_json: str
    ) -> JsonObject:
        return dict(
            self._call(
                "append_server_run_event",
                run_id=run_id,
                event_type=event_type,
                payload_json=payload_json,
            )
        )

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
        self._call(
            "update_server_run",
            run_id=run_id,
            status=status,
            assistant_turn_node_id=assistant_turn_node_id,
            result_json=result_json,
            error_json=error_json,
            started_at_ms=started_at_ms,
            finished_at_ms=finished_at_ms,
            cancel_requested=cancel_requested,
        )

    def request_server_run_cancel(self, *, run_id: str) -> None:
        self._call("request_server_run_cancel", run_id=run_id)

    def project_lane_message(self, **values: JsonValue) -> None:
        self._call("project_lane_message", **values)

    def _lane_message_get_row(
        self, *, message_id: str
    ) -> ProjectedLaneMessageSqlRow | None:
        """Provide the metastore mixin's private row lookup over Rust SQLite."""
        value = self._call("get_projected_lane_message", message_id=message_id)
        if value is None:
            return None
        return _lane_message_row(value)

    def update_projected_lane_message_status(self, **values: JsonValue) -> None:
        self._call("update_projected_lane_message_status", **values)

    def update_projected_lane_message_links(self, **values: JsonValue) -> None:
        self._call("update_projected_lane_message_links", **values)

    def claim_projected_lane_messages(self, **values: JsonValue) -> list[ProjectedLaneMessageSqlRow]:
        return [
            _lane_message_row(row)
            for row in self._call("claim_projected_lane_messages", **values)
        ]

    def ack_projected_lane_message(self, **values: JsonValue) -> None:
        self._call("ack_projected_lane_message", **values)

    def requeue_projected_lane_message(self, **values: JsonValue) -> None:
        self._call("requeue_projected_lane_message", **values)

    def clear_projected_lane_messages(self, namespace: str) -> int:
        return int(self._call("clear_projected_lane_messages", namespace=namespace))

    def list_projected_lane_messages(self, **values: JsonValue) -> list[ProjectedLaneMessageSqlRow]:
        return [
            _lane_message_row(row)
            for row in self._call("list_projected_lane_messages", **values)
        ]


def build_sqlite_meta_store(
    persistent_directory: Path, filename: str = "engine.db"
) -> RustEngineSQLite | EngineSQLite:
    from kogwistar._rust_bridge import meta_store_implementation_mode
    from kogwistar.engine_core.engine_sqlite import EngineSQLite

    mode = meta_store_implementation_mode()
    if mode == "rust":
        return RustEngineSQLite(persistent_directory, filename)
    return EngineSQLite(persistent_directory, filename)


__all__ = ["RustEngineSQLite", "RustSQLiteConnectionUnavailable", "build_sqlite_meta_store"]

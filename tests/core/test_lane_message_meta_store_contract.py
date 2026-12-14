from __future__ import annotations

from pathlib import Path

import pytest

from kogwistar.engine_core.engine_postgres_meta import EnginePostgresMetaStore
from kogwistar.engine_core.engine_sqlite import EngineSQLite
from kogwistar.engine_core.in_memory_meta import InMemoryMetaStore
from kogwistar.engine_core.meta_lane_messages import LaneMessageMetaStoreMixin
from kogwistar.messaging.models import ProjectedLaneMessageRow

pytestmark = pytest.mark.core


def _assert_lane_message_projection_contract(meta) -> None:
    meta.project_lane_message(
        message_id="msg-1",
        namespace="ns-a",
        inbox_id="inbox:worker:index",
        conversation_id="conv-1",
        recipient_id="lane:worker:index",
        sender_id="lane:foreground",
        msg_type="request.index",
        status="pending",
        created_at=1,
        available_at=1,
        run_id=None,
        step_id=None,
        correlation_id="corr-1",
        payload_json='{"entity_id":"n-1"}',
    )
    meta.project_lane_message(
        message_id="msg-2",
        namespace="ns-a",
        inbox_id="inbox:worker:index",
        conversation_id="conv-1",
        recipient_id="lane:worker:index",
        sender_id="lane:foreground",
        msg_type="request.index",
        status="pending",
        created_at=2,
        available_at=2,
        run_id=None,
        step_id=None,
        correlation_id="corr-2",
        payload_json='{"entity_id":"n-2"}',
    )

    primitive_row = meta._lane_message_get_row(message_id="msg-1")
    assert primitive_row is not None
    assert primitive_row.message_id == "msg-1"
    primitive_rows = meta._lane_message_list_rows(
        namespace="ns-a",
        inbox_id="inbox:worker:index",
    )
    assert [row.message_id for row in primitive_rows] == ["msg-1", "msg-2"]

    listed = meta.list_projected_lane_messages(namespace="ns-a", inbox_id="inbox:worker:index")
    assert [row.seq for row in listed] == [1, 2]
    assert [row.conversation_seq for row in listed] == [1, 2]
    assert all(row.purpose == "user_visible" for row in listed)

    claimed = meta.claim_projected_lane_messages(
        namespace="ns-a",
        inbox_id="inbox:worker:index",
        claimed_by="worker-1",
        limit=1,
        lease_seconds=30,
    )
    assert [row.message_id for row in claimed] == ["msg-1"]

    meta.ack_projected_lane_message(message_id="msg-1", claimed_by="worker-1")
    meta.requeue_projected_lane_message(
        message_id="msg-2",
        claimed_by="worker-1",
        error_json='{"reason":"retry"}',
        delay_seconds=0,
    )

    listed_after = meta.list_projected_lane_messages(namespace="ns-a", inbox_id="inbox:worker:index")
    status_by_id = {row.message_id: row.status for row in listed_after}
    retry_by_id = {row.message_id: row.retry_count for row in listed_after}
    assert status_by_id["msg-1"] == "completed"
    assert status_by_id["msg-2"] == "pending"
    assert retry_by_id["msg-2"] == 1


@pytest.mark.parametrize(
    "meta_factory",
    [
        lambda tmp_path: InMemoryMetaStore(),
        lambda tmp_path: _sqlite_meta(tmp_path),
    ],
    ids=["in-memory", "sqlite"],
)
def test_lane_message_projection_contract(meta_factory, tmp_path):
    meta = meta_factory(tmp_path)
    _assert_lane_message_projection_contract(meta)


def test_postgres_lane_message_projection_contract(
    sa_engine,
    pg_dsn: str | None,
    pg_schema: str | None,
) -> None:
    if sa_engine is None or pg_dsn is None or pg_schema is None:
        pytest.skip("PostgreSQL fixture/DSN unavailable")
    meta = EnginePostgresMetaStore(engine=sa_engine, schema=pg_schema)
    meta.ensure_initialized()
    _assert_lane_message_projection_contract(meta)


def test_lane_message_projection_rebuild_is_backend_parity(tmp_path):
    in_memory = InMemoryMetaStore()
    sqlite = _sqlite_meta(tmp_path)
    for meta in (in_memory, sqlite):
        meta.project_lane_message(
            message_id="msg-1",
            namespace="ns-a",
            inbox_id="inbox:worker:index",
            conversation_id="conv-1",
            recipient_id="lane:worker:index",
            sender_id="lane:foreground",
            msg_type="request.index",
            status="pending",
            created_at=1,
            available_at=1,
            run_id=None,
            step_id=None,
            correlation_id="corr-1",
            payload_json='{"entity_id":"n-1"}',
        )
        meta.project_lane_message(
            message_id="msg-2",
            namespace="ns-a",
            inbox_id="inbox:worker:index",
            conversation_id="conv-1",
            recipient_id="lane:worker:index",
            sender_id="lane:foreground",
            msg_type="request.index",
            status="pending",
            created_at=2,
            available_at=2,
            run_id=None,
            step_id=None,
            correlation_id="corr-2",
            payload_json='{"entity_id":"n-2"}',
        )

        rows = meta.list_projected_lane_messages(namespace="ns-a", inbox_id="inbox:worker:index")
        assert [row.message_id for row in rows] == ["msg-1", "msg-2"]
        assert all(isinstance(row, ProjectedLaneMessageRow) for row in rows)


@pytest.mark.parametrize(
    "meta_factory",
    [
        lambda tmp_path: InMemoryMetaStore(),
        lambda tmp_path: _sqlite_meta(tmp_path),
    ],
    ids=["in-memory", "sqlite"],
)
def test_lane_message_claim_filters_target_before_lease(meta_factory, tmp_path):
    meta = meta_factory(tmp_path)
    common = {
        "namespace": "ns-a",
        "inbox_id": "inbox:agent",
        "conversation_id": "conv-1",
        "sender_id": "user",
        "status": "pending",
        "created_at": 1,
        "available_at": 1,
        "step_id": None,
    }
    meta.project_lane_message(
        message_id="good",
        recipient_id="agent-1",
        msg_type="agent.steer",
        run_id="run-1",
        correlation_id="corr-good",
        payload_json='{"ok":true}',
        **common,
    )
    meta.project_lane_message(
        message_id="wrong-run",
        recipient_id="agent-1",
        msg_type="agent.steer",
        run_id="run-2",
        correlation_id="corr-wrong-run",
        payload_json='{"ok":false}',
        **common,
    )
    meta.project_lane_message(
        message_id="wrong-kind",
        recipient_id="agent-1",
        msg_type="agent.queue",
        run_id="run-1",
        correlation_id="corr-wrong-kind",
        payload_json='{"ok":false}',
        **common,
    )

    claimed = meta.claim_projected_lane_messages(
        namespace="ns-a",
        inbox_id="inbox:agent",
        claimed_by="worker-1",
        limit=10,
        lease_seconds=30,
        message_ids=["good", "wrong-run", "wrong-kind"],
        run_id="run-1",
        msg_type="agent.steer",
        recipient_id="agent-1",
    )
    assert [row.message_id for row in claimed] == ["good"]
    assert meta.list_projected_lane_messages(
        namespace="ns-a", inbox_id="inbox:agent", run_id="run-2"
    )[0].status == "pending"


@pytest.mark.parametrize(
    ("meta_factory", "operation"),
    [
        (lambda tmp_path: InMemoryMetaStore(), "ack"),
        (lambda tmp_path: InMemoryMetaStore(), "requeue"),
        (lambda tmp_path: InMemoryMetaStore(), "dead_letter"),
        (lambda tmp_path: _sqlite_meta(tmp_path), "ack"),
        (lambda tmp_path: _sqlite_meta(tmp_path), "requeue"),
        (lambda tmp_path: _sqlite_meta(tmp_path), "dead_letter"),
    ],
    ids=[
        "memory-ack", "memory-requeue", "memory-dead-letter",
        "sqlite-ack", "sqlite-requeue", "sqlite-dead-letter",
    ],
)
def test_expired_lane_claim_cannot_be_finalized_before_reclaim(
    meta_factory, operation: str, tmp_path
) -> None:
    meta = meta_factory(tmp_path)
    meta.project_lane_message(
        message_id="expired",
        namespace="ns-a",
        inbox_id="inbox:worker",
        conversation_id="conv-1",
        recipient_id="worker",
        sender_id="agent",
        msg_type="work",
        status="pending",
        created_at=1,
        available_at=1,
        run_id=None,
        step_id=None,
        correlation_id=None,
    )
    claim = meta.claim_projected_lane_messages(
        namespace="ns-a",
        inbox_id="inbox:worker",
        claimed_by="attempt-1",
        lease_seconds=-1,
        limit=1,
    )[0]
    assert claim.lease_until is not None
    assert claim.lease_until < meta._lane_message_now_epoch()

    if operation == "ack":
        meta.ack_projected_lane_message(
            message_id="expired", claimed_by="attempt-1"
        )
    elif operation == "requeue":
        meta.requeue_projected_lane_message(
            message_id="expired", claimed_by="attempt-1", delay_seconds=0
        )
    else:
        meta.dead_letter_projected_lane_message(
            message_id="expired", claimed_by="attempt-1"
        )

    row = meta.list_projected_lane_messages(namespace="ns-a", inbox_id="inbox:worker")[0]
    assert row.status == "claimed"
    assert row.claimed_by == "attempt-1"
    assert row.retry_count == 0


@pytest.mark.parametrize(
    "meta_factory",
    [
        lambda tmp_path: InMemoryMetaStore(),
        lambda tmp_path: _sqlite_meta(tmp_path),
    ],
    ids=["in-memory", "sqlite"],
)
def test_dead_letter_claimed_lane_message_is_durable_and_terminal(
    meta_factory, tmp_path
) -> None:
    meta = meta_factory(tmp_path)
    meta.project_lane_message(
        message_id="dead-letter",
        namespace="ns-a",
        inbox_id="inbox:worker",
        conversation_id="conv-1",
        recipient_id="worker",
        sender_id="agent",
        msg_type="work",
        status="pending",
        created_at=1,
        available_at=1,
        run_id=None,
        step_id=None,
        correlation_id=None,
    )
    claim = meta.claim_projected_lane_messages(
        namespace="ns-a",
        inbox_id="inbox:worker",
        claimed_by="attempt-1",
        lease_seconds=30,
        limit=1,
    )[0]
    meta.dead_letter_projected_lane_message(
        message_id="dead-letter",
        claimed_by=claim.claimed_by or "",
        error_json='{"reason":"unrecoverable"}',
    )
    meta.dead_letter_projected_lane_message(
        message_id="dead-letter",
        claimed_by="another-attempt",
        error_json='{"reason":"must-not-overwrite"}',
    )

    row = meta.list_projected_lane_messages(namespace="ns-a", inbox_id="inbox:worker")[0]
    assert row.status == "dead-letter"
    assert row.claimed_by is None and row.lease_until is None
    assert row.error_json == '{"reason":"unrecoverable"}'


def test_clear_projected_lane_messages_is_lane_specific_and_namespace_scoped(tmp_path):
    in_memory = InMemoryMetaStore()
    sqlite = _sqlite_meta(tmp_path)
    for meta in (in_memory, sqlite):
        meta.project_lane_message(
            message_id="msg-a",
            namespace="ns-a",
            inbox_id="inbox:worker:index",
            conversation_id="conv-1",
            recipient_id="lane:worker:index",
            sender_id="lane:foreground",
            msg_type="request.index",
            status="pending",
            created_at=1,
            available_at=1,
            run_id=None,
            step_id=None,
            correlation_id="corr-a",
            payload_json='{"entity_id":"n-a"}',
        )
        meta.project_lane_message(
            message_id="msg-b",
            namespace="ns-b",
            inbox_id="inbox:worker:index",
            conversation_id="conv-1",
            recipient_id="lane:worker:index",
            sender_id="lane:foreground",
            msg_type="request.index",
            status="pending",
            created_at=1,
            available_at=1,
            run_id=None,
            step_id=None,
            correlation_id="corr-b",
            payload_json='{"entity_id":"n-b"}',
        )

        assert meta.clear_projected_lane_messages("ns-a") == 1
        assert meta.list_projected_lane_messages(namespace="ns-a") == []
        rows_b = meta.list_projected_lane_messages(namespace="ns-b")
        assert [row.message_id for row in rows_b] == ["msg-b"]


def test_lane_message_metastore_classes_share_common_mixin():
    assert issubclass(InMemoryMetaStore, LaneMessageMetaStoreMixin)
    assert issubclass(EngineSQLite, LaneMessageMetaStoreMixin)
    assert issubclass(EnginePostgresMetaStore, LaneMessageMetaStoreMixin)


def test_lane_message_contract_sample_fixture_is_compliant(
    lane_message_contract_sample,
):
    send_result = lane_message_contract_sample["send_result"]
    projected_row = lane_message_contract_sample["projected_row"]
    assert send_result.message_id == projected_row.message_id
    assert projected_row.status == "pending"
    assert projected_row.seq == 1
    assert projected_row.conversation_seq == 1
    assert projected_row.purpose == "user_visible"
    assert projected_row.correlation_id == "corr-sample"
    assert projected_row.payload_json == '{"sample":true}'


def _sqlite_meta(tmp_path: Path) -> EngineSQLite:
    meta = EngineSQLite(tmp_path / "sqlite_meta")
    meta.ensure_initialized()
    return meta

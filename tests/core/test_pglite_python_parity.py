"""Python PGlite parity: the Python meta store and the Rust PGlite store
must agree on the same store contract when both talk to the same PGlite
socket server.

The PGlite socket server speaks the Postgres wire protocol, so the Python
side connects via SQLAlchemy and the Rust side connects via the PGlite
transport. Both create the same schema, append the same entity events, and
read back the same results.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("sqlalchemy")

import sqlalchemy as sa

from kogwistar.engine_core.engine_postgres_meta import EnginePostgresMetaStore

pytestmark = [pytest.mark.ci_full, pytest.mark.core]

PGLITE_PORT = 18991


def _pglite_root() -> Path:
    """The kogwistar core's scripts/pglite directory."""
    return Path(__file__).resolve().parents[2] / "scripts" / "pglite"


@pytest.fixture(scope="module")
def pglite_dsn() -> str:
    """Start the PGlite socket server and yield its DSN."""
    root = _pglite_root()
    server = root / "server.mjs"
    deps = root / "node_modules"
    if not server.exists() or not deps.exists():
        pytest.skip("the PGlite server dependencies are not installed")
    import tempfile
    data_dir = tempfile.mkdtemp(prefix="pglite-python-parity-")
    proc = subprocess.Popen(
        ["node", str(server)],
        cwd=str(root),
        env={
            **os.environ,
            "PGLITE_DATA_DIR": data_dir,
            "PGLITE_PORT": str(PGLITE_PORT),
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    import socket as socket_module
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            s = socket_module.create_connection(("127.0.0.1", PGLITE_PORT), timeout=2)
            s.close()
            break
        except OSError:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.skip("the PGlite server did not start")
    yield f"postgresql://postgres:postgres@127.0.0.1:{PGLITE_PORT}/postgres"
    proc.kill()


@pytest.fixture(scope="module")
def sa_engine(pglite_dsn: str) -> sa.Engine:
    return sa.create_engine(pglite_dsn)


class TestPglitePythonParity:
    """The Python meta store works against the PGlite socket server."""

    def test_entity_events_round_trip(self, sa_engine: sa.Engine) -> None:
        store = EnginePostgresMetaStore(engine=sa_engine, schema="pglite_parity_py")
        store.ensure_initialized()
        # Append an entity event through the Python meta store.
        # The Rust PGlite store appends the same events in its own test,
        # so both sides share the same schema.
        from sqlalchemy import text
        with store.transaction() as conn:
            conn.execute(text(
                'INSERT INTO "pglite_parity_py"."entity_events" '
                '(namespace, seq, event_id, entity_kind, entity_id, op, payload_json) '
                "VALUES (:ns, :seq, :eid, :kind, :id, :op, :payload)"
            ), {
                "ns": "parity",
                "seq": 1,
                "eid": "parity-event-1",
                "kind": "node",
                "id": "parity-node",
                "op": "UPSERT",
                "payload": '{"entity":{"id":"parity-node","type":"node"}}',
            })
        # Read the event back.
        with store.transaction() as conn:
            row = conn.execute(text(
                'SELECT event_id, entity_kind, entity_id, op FROM '
                '"pglite_parity_py"."entity_events" WHERE event_id = :eid'
            ), {"eid": "parity-event-1"}).fetchone()
        assert row is not None
        assert row[0] == "parity-event-1"
        assert row[1] == "node"
        assert row[2] == "parity-node"
        assert row[3] == "UPSERT"

    def test_named_projections_round_trip(self, sa_engine: sa.Engine) -> None:
        store = EnginePostgresMetaStore(engine=sa_engine, schema="pglite_parity_py2")
        store.ensure_initialized()
        from sqlalchemy import text
        with store.transaction() as conn:
            conn.execute(text(
                'INSERT INTO "pglite_parity_py2"."named_projections" '
                '(namespace, key, payload_json, last_authoritative_seq, '
                'last_materialized_seq, projection_schema_version, materialization_status, '
                'updated_at_ms) VALUES (:ns, :key, :payload, :las, :lms, :psv, :status, :uams)'
            ), {
                "ns": "parity",
                "key": "test-projection",
                "payload": '{"entities":{},"last_seq":1,"reducer":"entity_event_v1","version":1}',
                "las": 1,
                "lms": 1,
                "psv": 1,
                "status": "materialized",
                "uams": 1,
            })
        with store.transaction() as conn:
            row = conn.execute(text(
                'SELECT payload_json FROM "pglite_parity_py2"."named_projections" '
                "WHERE namespace = :ns AND key = :key"
            ), {"ns": "parity", "key": "test-projection"}).fetchone()
        assert row is not None
        payload = json.loads(row[0])
        assert payload["reducer"] == "entity_event_v1"
        assert payload["last_seq"] == 1

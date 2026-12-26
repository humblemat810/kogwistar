from __future__ import annotations

import threading

import pytest

from kogwistar.engine_core.rust_meta_sqlite import RustEngineSQLite

pytestmark = [pytest.mark.ci, pytest.mark.core]


@pytest.fixture()
def rust_extension() -> object:
    return pytest.importorskip("kogwistar._rust")


def test_concurrent_index_job_writers_and_reader_share_one_facade(
    tmp_path, rust_extension: object
) -> None:
    """Concurrent RustEngineSQLite native calls must serialize without errors.

    Downstream regression: on Windows a poller thread listing index jobs
    while a submitter thread reconciled index jobs entered ``store_sqlite``
    concurrently and the process died with an access violation.  The facade
    serializes every native boundary call behind one lock; this test hammers
    that boundary from multiple threads and requires zero errors, no hung
    threads, and no lost writes.
    """
    store = RustEngineSQLite(tmp_path, "concurrent-meta.sqlite")
    store.ensure_initialized()

    namespace = "concurrent-index-jobs"
    rounds = 150
    errors: list[BaseException] = []
    stop = threading.Event()

    def writer(worker: int) -> None:
        try:
            for index in range(rounds):
                store.enqueue_index_job(
                    job_id=f"writer-{worker}-job-{index}",
                    namespace=namespace,
                    entity_kind="node",
                    entity_id=f"node-{worker}-{index}",
                    index_kind="doc",
                    op="UPSERT",
                )
                for row in store.claim_index_jobs(
                    namespace=namespace, limit=1, lease_seconds=30
                ):
                    store.mark_index_job_done(row.job_id, claim_token=row.claim_token)
        except BaseException as exc:  # noqa: BLE001 - regression test collects every failure mode
            errors.append(exc)
            stop.set()

    def reader() -> None:
        try:
            while not stop.is_set():
                store.list_index_jobs(namespace=namespace)
        except BaseException as exc:  # noqa: BLE001 - regression test collects every failure mode
            errors.append(exc)
            stop.set()

    writers = [
        threading.Thread(target=writer, args=(worker,), name=f"writer-{worker}")
        for worker in range(2)
    ]
    poller = threading.Thread(target=reader, name="index-job-poller")
    poller.start()
    for thread in writers:
        thread.start()
    for thread in writers:
        thread.join(timeout=60)
    stop.set()
    poller.join(timeout=10)

    assert not any(thread.is_alive() for thread in writers), "writer thread hung"
    assert not poller.is_alive(), "reader thread hung"
    assert not errors, f"concurrent native calls failed: {errors[0]!r}"

    remaining = store.list_index_jobs(namespace=namespace)
    assert remaining, "expected enqueued jobs to remain observable"
    assert all(row.job_id.startswith("writer-") for row in remaining)

from __future__ import annotations

import base64
from contextlib import closing
import hashlib
import hmac
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sysconfig
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
RUST_ROOT = ROOT / "rust"
SERVER = RUST_ROOT / "target" / "debug" / (
    "kogwistar-server.exe" if os.name == "nt" else "kogwistar-server"
)
SERVER_SOURCES = tuple(
    path
    for path in RUST_ROOT.rglob("*")
    if path.is_file()
    and "target" not in path.parts
    and "tests" not in path.parts
    and (path.suffix == ".rs" or path.name in {"Cargo.toml", "Cargo.lock"})
)


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _token(secret: str, claims: dict[str, object]) -> str:
    def encode(value: object) -> str:
        raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    signing_input = f'{encode({"alg": "HS256", "typ": "JWT"})}.{encode(claims)}'
    signature = hmac.new(secret.encode(), signing_input.encode(), hashlib.sha256).digest()
    return f"{signing_input}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode()}"


def _server_is_current() -> bool:
    return SERVER.exists() and not any(
        source.stat().st_mtime > SERVER.stat().st_mtime for source in SERVER_SOURCES
    )


def _wait_for_http_process(
    process: subprocess.Popen[bytes], endpoint: str, label: str
) -> None:
    for _ in range(120):
        if process.poll() is not None:
            raise AssertionError(f"{label} exited before readiness with {process.returncode}")
        try:
            response = httpx.get(endpoint, timeout=0.5)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.1)
    raise AssertionError(f"{label} did not become ready at {endpoint}")


def _rust_graph_tool(
    *,
    base: str,
    secret: str,
    namespace: str,
    tool_name: str,
    arguments: dict[str, object],
    namespaces: list[str] | None = None,
) -> dict[str, object]:
    now = int(time.time())
    claims = {
        "sub": "interop-reader",
        "ns": namespaces or ["knowledge"],
        "storage_ns": namespace,
        "capabilities": ["read_graph"],
        "roles": ["reader"],
        "exp": now + 300,
    }
    response = httpx.post(
        f"{base}/mcp",
        headers={
            "Authorization": f"Bearer {_token(secret, claims)}",
            "Accept": "application/json, text/event-stream",
        },
        json={
            "jsonrpc": "2.0",
            "id": f"interop-{tool_name}-{uuid.uuid4().hex}",
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        },
        timeout=10,
    )
    assert response.status_code == 200, response.text
    assert response.headers.get("content-type", "").startswith("text/event-stream")
    response_data = next(
        (line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")),
        None,
    )
    assert response_data is not None, response.text
    payload = json.loads(response_data)
    result = payload.get("result")
    assert isinstance(result, dict), payload
    structured_content = result.get("structuredContent")
    assert isinstance(structured_content, dict), result
    result = structured_content
    assert result.get("implementation_authority") == "rust", result
    assert result.get("seam_crossings") == [], result
    return result


@pytest.mark.manual
@pytest.mark.integration
@pytest.mark.e2e
def test_python_chroma_projection_is_read_and_reconciled_by_rust_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise sequential Python-write/Rust-read recovery over shared stores."""
    script_name = "chroma.exe" if os.name == "nt" else "chroma"
    interpreter_chroma = Path(sysconfig.get_path("scripts")) / script_name
    chroma_command = (
        str(interpreter_chroma)
        if interpreter_chroma.is_file()
        else shutil.which("chroma")
    )
    if chroma_command is None:
        pytest.skip("install the Chroma extra and CLI to run this manual integration")
    if not _server_is_current():
        pytest.skip("build the current Rust kogwistar-server binary first")

    chroma_port = _port()
    chroma_endpoint = f"http://127.0.0.1:{chroma_port}"
    chroma_process = subprocess.Popen(
        [
            chroma_command,
            "run",
            "--path",
            str(tmp_path / "chroma-data"),
            "--host",
            "127.0.0.1",
            "--port",
            str(chroma_port),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    embedding_requests: list[list[str]] = []

    class EmbeddingHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/api/embed":
                self.send_error(404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(size))
            texts = request.get("input")
            if not isinstance(texts, list):
                self.send_error(400)
                return
            embedding_requests.append([str(text) for text in texts])
            body = json.dumps({"embeddings": [[0.01, 0.01] for _ in texts]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    embedding_server = ThreadingHTTPServer(("127.0.0.1", 0), EmbeddingHandler)
    embedding_thread = threading.Thread(target=embedding_server.serve_forever, daemon=True)
    embedding_thread.start()
    embedding_endpoint = f"http://127.0.0.1:{embedding_server.server_port}"
    rust_log_path = tmp_path / "rust-semantic-chroma.log"
    rust_log = rust_log_path.open("wb")
    try:
        _wait_for_http_process(
            chroma_process, f"{chroma_endpoint}/api/v2/heartbeat", "Chroma"
        )

        import chromadb

        import kogwistar.engine_core.engine as engine_module
        from kogwistar.engine_core.engine import GraphKnowledgeEngine
        from kogwistar.graph_query import GraphQuery
        from kogwistar.server.auth_middleware import claims_ctx
        from tests._helpers.graph_builders import (
            build_entity_node,
            build_relationship_edge,
        )

        monkeypatch.setattr(
            engine_module,
            "_import_chroma_client",
            lambda: (
                lambda _settings: chromadb.HttpClient(
                    host="127.0.0.1", port=chroma_port
                ),
                chromadb.config.Settings,
            ),
        )

        namespace = f"interop-{uuid.uuid4().hex}"
        data_path = tmp_path / "shared-meta"
        source_id = f"{namespace}-source"
        target_id = f"{namespace}-target"
        private_target_id = f"{namespace}-private-target"
        edge_id = f"{namespace}-edge"
        private_endpoint_edge_id = f"{namespace}-private-endpoint-edge"
        owner = {
            "agent_id": "interop-owner",
            "sub": "interop-owner",
            "role": "rw",
            "ns": "knowledge",
            "storage_ns": namespace,
        }

        def open_engine() -> GraphKnowledgeEngine:
            return GraphKnowledgeEngine(
                persist_directory=str(data_path),
                namespace=namespace,
                kg_graph_type="knowledge",
                persistence_mode="two_stage",
                embedding_profile_mode="inspect",
                embedding_function=lambda texts: [[0.01, 0.01] for _ in texts],
                acl_enabled=True,
            )

        writer = open_engine()
        owner_token = claims_ctx.set(owner)
        try:
            writer.write.add_node(
                build_entity_node(
                    node_id=source_id,
                    doc_id="interop-doc",
                    label="Source concept",
                    metadata={"visibility": "public"},
                )
            )
            writer.write.add_node(
                build_entity_node(
                    node_id=target_id,
                    doc_id="interop-doc",
                    label="Target concept",
                    metadata={"visibility": "public"},
                )
            )
            writer.write.add_node(
                build_entity_node(
                    node_id=private_target_id,
                    doc_id="interop-doc",
                    label="Target secret concept",
                    metadata={
                        "visibility": "private",
                        "owner_agent_id": owner["agent_id"],
                    },
                )
            )
            writer.write.add_edge(
                build_relationship_edge(
                    edge_id=edge_id,
                    src=source_id,
                    tgt=target_id,
                    doc_id="interop-doc",
                    metadata={"visibility": "public"},
                )
            )
            writer.write.add_edge(
                build_relationship_edge(
                    edge_id=private_endpoint_edge_id,
                    src=source_id,
                    tgt=private_target_id,
                    doc_id="interop-doc",
                    relation="related_to",
                    metadata={"visibility": "public"},
                )
            )
            worker = writer.indexing.make_index_job_worker(max_jobs_per_tick=20)
            metrics = worker.tick()
            jobs = writer.meta_sqlite.list_index_jobs(namespace=namespace)
            assert metrics.done >= 5, [
                (job.entity_kind, job.entity_id, job.index_kind, job.status, job.last_error)
                for job in jobs
            ]
            assert writer.meta_sqlite.get_stage1_node_projection(namespace, source_id) is None
            projected_nodes = writer.backend.node_get(
                ids=[source_id, target_id, private_target_id], include=["metadatas"]
            )
            assert set(projected_nodes["ids"]) == {
                source_id,
                target_id,
                private_target_id,
            }, projected_nodes
            assert all(
                metadata.get("_kogwistar_stage2_ready") is True
                and metadata.get("namespace") == namespace
                for metadata in projected_nodes["metadatas"]
            ), projected_nodes
            projected_acl = writer.backend.node_get(
                where={"entity_type": "acl_record"},
                include=["metadatas"],
            )
            assert any(
                metadata.get("acl_truth_graph") == "knowledge"
                for metadata in projected_acl["metadatas"]
            ), projected_acl
            python_graph = GraphQuery(writer)
            reader_claims = {
                "sub": "interop-reader",
                "role": "ro",
                "roles": ["reader"],
                "ns": ["knowledge"],
                "storage_ns": namespace,
                "capabilities": ["read_graph"],
            }
            reader_token = claims_ctx.set(reader_claims)
            try:
                python_node_neighbors = python_graph.neighbors(source_id)
                python_edge_neighbors = python_graph.neighbors(edge_id)
                python_private_edge_neighbors = python_graph.neighbors(
                    private_endpoint_edge_id
                )
                python_find_edges = python_graph.find_edges(
                    relation="related_to",
                    src_label_contains="source",
                    tgt_label_contains="target",
                )
                python_path = python_graph.shortest_path(source_id, target_id)
                python_private_path = python_graph.shortest_path(
                    source_id, private_target_id
                )
                python_layers = python_graph.k_hop([source_id], k=1)
                python_semantic = python_graph.semantic_seed_then_expand_text(
                    "source concept", top_k=10, hops=0
                )
                assert not writer.read.get_nodes(ids=[private_target_id])
                assert not writer.read.get_edges(ids=[private_endpoint_edge_id])
            finally:
                claims_ctx.reset(reader_token)
        finally:
            claims_ctx.reset(owner_token)
            writer.close()

        def start_rust_server() -> tuple[subprocess.Popen[bytes], str, str]:
            rust_port = _port()
            secret = uuid.uuid4().hex
            env = os.environ.copy()
            for name in ("JWT_SECRET", "JWT_ALG", "JWT_ISS", "JWT_AUD"):
                env.pop(name, None)
            env.update(
                {
                    "AUTH_MODE": "jwt",
                    "JWT_SECRET": secret,
                    "JWT_ALG": "HS256",
                    "KOGWISTAR_BACKEND": "sqlite",
                    "KOGWISTAR_META_SQLITE_PATH": str(data_path / "meta.sqlite"),
                    "KOGWISTAR_CHROMA_ENDPOINT": chroma_endpoint,
                    "KOGWISTAR_EMBEDDING_PROVIDER": "ollama",
                    "KOGWISTAR_EMBEDDING_MODEL": "fixture-embedding-v1",
                    "KOGWISTAR_EMBEDDING_DIMENSION": "2",
                    "KOGWISTAR_EMBEDDING_ENDPOINT": embedding_endpoint,
                    "KOGWISTAR_SERVER_HOST": "127.0.0.1",
                    "KOGWISTAR_SERVER_PORT": str(rust_port),
                    "KOGWISTAR_SERVER_REQUIRED_ROLES": "reader",
                    "RUST_LOG": "debug",
                }
            )
            process = subprocess.Popen(
                [str(SERVER)],
                cwd=ROOT,
                env=env,
                stdout=rust_log,
                stderr=subprocess.STDOUT,
            )
            base = f"http://127.0.0.1:{rust_port}"
            _wait_for_http_process(process, f"{base}/health", "Rust API")
            return process, base, secret

        def stop(process: subprocess.Popen[bytes]) -> None:
            process.terminate()
            process.wait(timeout=10)

        rust_process, rust_base, rust_secret = start_rust_server()
        try:
            initial = _rust_graph_tool(
                base=rust_base,
                secret=rust_secret,
                namespace=namespace,
                tool_name="kg_neighbors",
                arguments={"rid": source_id},
            )
            assert initial["nodes"] == sorted(python_node_neighbors["nodes"]), initial
            assert initial["edges"] == sorted(python_node_neighbors["edges"]), initial
            assert initial["nodes"] == [target_id], initial
            assert initial["edges"] == [edge_id], initial
            assert private_endpoint_edge_id not in initial["edges"], initial
            rust_edge_neighbors = _rust_graph_tool(
                base=rust_base,
                secret=rust_secret,
                namespace=namespace,
                tool_name="kg_neighbors",
                arguments={"rid": edge_id},
            )
            assert rust_edge_neighbors["nodes"] == sorted(
                python_edge_neighbors["nodes"]
            ), rust_edge_neighbors
            assert rust_edge_neighbors["edges"] == sorted(
                python_edge_neighbors["edges"]
            ), rust_edge_neighbors
            assert rust_edge_neighbors["nodes"] == sorted([source_id, target_id])
            rust_private_edge_neighbors = _rust_graph_tool(
                base=rust_base,
                secret=rust_secret,
                namespace=namespace,
                tool_name="kg_neighbors",
                arguments={"rid": private_endpoint_edge_id},
            )
            assert rust_private_edge_neighbors["nodes"] == sorted(
                python_private_edge_neighbors["nodes"]
            ), rust_private_edge_neighbors
            assert rust_private_edge_neighbors["edges"] == sorted(
                python_private_edge_neighbors["edges"]
            ), rust_private_edge_neighbors
            assert rust_private_edge_neighbors["nodes"] == []
            assert rust_private_edge_neighbors["edges"] == []
            rust_find_edges = _rust_graph_tool(
                base=rust_base,
                secret=rust_secret,
                namespace=namespace,
                tool_name="kg_find_edges",
                arguments={
                    "relation": "related_to",
                    "src_label_contains": "source",
                    "tgt_label_contains": "target",
                },
            )
            assert rust_find_edges["edges"] == python_find_edges == [edge_id]
            rust_path = _rust_graph_tool(
                base=rust_base,
                secret=rust_secret,
                namespace=namespace,
                tool_name="kg_shortest_path",
                arguments={
                    "src_id": source_id,
                    "dst_id": target_id,
                    "max_depth": 8,
                },
            )
            assert rust_path["path"] == python_path == [source_id, edge_id, target_id]
            rust_private_path = _rust_graph_tool(
                base=rust_base,
                secret=rust_secret,
                namespace=namespace,
                tool_name="kg_shortest_path",
                arguments={
                    "src_id": source_id,
                    "dst_id": private_target_id,
                    "max_depth": 8,
                },
            )
            assert rust_private_path["path"] == python_private_path == []
            rust_layers = _rust_graph_tool(
                base=rust_base,
                secret=rust_secret,
                namespace=namespace,
                tool_name="kg_k_hop",
                arguments={"start_ids": [source_id], "k": 1},
            )
            assert rust_layers["layers"] == [
                {
                    "nodes": sorted(python_layers[0]["nodes"]),
                    "edges": sorted(python_layers[0]["edges"]),
                }
            ]
            try:
                rust_semantic = _rust_graph_tool(
                    base=rust_base,
                    secret=rust_secret,
                    namespace=namespace,
                    tool_name="kg_semantic_seed_then_expand_text",
                    arguments={"text": "source concept", "top_k": 10, "hops": 0},
                        namespaces=["docs"],
                )
            except AssertionError as error:
                rust_log.flush()
                details = rust_log_path.read_text(encoding="utf-8", errors="replace")
                raise AssertionError(f"Rust semantic Chroma request failed: {details[-8000:]}") from error
            python_semantic_ids = {
                json.loads(document)["id"] for document in python_semantic["seeds"]
            }
            rust_semantic_ids = {
                json.loads(document)["id"] for document in rust_semantic["seeds"]
            }
            assert rust_semantic_ids == python_semantic_ids == {source_id, target_id}
            assert private_target_id not in rust_semantic_ids
            assert embedding_requests == [["source concept"]]
        finally:
            stop(rust_process)

        writer = open_engine()
        owner_token = claims_ctx.set(owner)
        try:
            stale_projection = writer.backend.edge_get(
                ids=[edge_id], include=["documents", "metadatas", "embeddings"]
            )
            assert stale_projection["ids"] == [edge_id], stale_projection
            assert writer.lifecycle.tombstone_edge(edge_id, reason="interop-recovery")
            # Model an already-in-flight projection write completing after the
            # canonical tombstone. Chroma does not order these writes; this is
            # deliberately sequential test setup, not concurrent-writer support.
            writer.backend.edge_upsert(
                ids=[edge_id],
                documents=stale_projection["documents"],
                metadatas=stale_projection["metadatas"],
                embeddings=[
                    [float(value) for value in stale_projection["embeddings"][0]]
                ],
            )
            stale = writer.backend.edge_get(
                ids=[edge_id], include=["documents", "metadatas", "embeddings"]
            )
            assert stale["ids"] == [edge_id], stale
            assert stale["metadatas"][0]["_kogwistar_stage2_ready"] is True
        finally:
            claims_ctx.reset(owner_token)
            writer.close()

        rust_process, rust_base, rust_secret = start_rust_server()
        try:
            after_tombstone = _rust_graph_tool(
                base=rust_base,
                secret=rust_secret,
                namespace=namespace,
                tool_name="kg_neighbors",
                arguments={"rid": source_id},
            )
            assert after_tombstone["nodes"] == [], after_tombstone
            assert after_tombstone["edges"] == [], after_tombstone
        finally:
            stop(rust_process)

        writer = open_engine()
        try:
            # Re-admit the canonical DELETE intent to model retry/recovery of a
            # stale projection write after its earlier acknowledgement.
            writer.enqueue_index_jobs_for_edge(edge_id, op="DELETE")
            worker = writer.indexing.make_index_job_worker(max_jobs_per_tick=20)
            assert worker.tick().done >= 1
            assert writer.backend.edge_get(ids=[edge_id], include=["metadatas"])["ids"] == []
        finally:
            writer.close()
    finally:
        rust_log.close()
        embedding_server.shutdown()
        embedding_server.server_close()
        embedding_thread.join(timeout=5)
        chroma_process.terminate()
        chroma_process.wait(timeout=10)


@pytest.mark.manual
@pytest.mark.integration
@pytest.mark.e2e
def test_rust_graph_mutation_is_readable_by_python_over_chroma(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rust commits graph data and Python reopens its Chroma projection."""
    script_name = "chroma.exe" if os.name == "nt" else "chroma"
    interpreter_chroma = Path(sysconfig.get_path("scripts")) / script_name
    chroma_command = (
        str(interpreter_chroma)
        if interpreter_chroma.is_file()
        else shutil.which("chroma")
    )
    if chroma_command is None:
        pytest.skip("install the Chroma extra and CLI to run this manual integration")
    if not _server_is_current():
        pytest.skip("build the current Rust kogwistar-server binary first")

    class EmbeddingHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/api/embed":
                self.send_error(404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(size))
            texts = request.get("input")
            if not isinstance(texts, list):
                self.send_error(400)
                return
            body = json.dumps({"embeddings": [[0.6, 0.8] for _ in texts]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *_args: object) -> None:
            return

    chroma_port = _port()
    chroma_endpoint = f"http://127.0.0.1:{chroma_port}"
    chroma_process = subprocess.Popen(
        [
            chroma_command,
            "run",
            "--path",
            str(tmp_path / "chroma-data"),
            "--host",
            "127.0.0.1",
            "--port",
            str(chroma_port),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    embedding_server = ThreadingHTTPServer(("127.0.0.1", 0), EmbeddingHandler)
    embedding_thread = threading.Thread(
        target=embedding_server.serve_forever, daemon=True
    )
    embedding_thread.start()
    embedding_endpoint = f"http://127.0.0.1:{embedding_server.server_port}"
    rust_process: subprocess.Popen[bytes] | None = None
    rust_log_path = tmp_path / "rust-graph-mutation.log"
    rust_log = rust_log_path.open("wb")
    try:
        _wait_for_http_process(
            chroma_process, f"{chroma_endpoint}/api/v2/heartbeat", "Chroma"
        )

        import chromadb
        from chromadb.config import Settings

        import kogwistar.engine_core.engine as engine_module
        from kogwistar.engine_core.engine import GraphKnowledgeEngine
        from kogwistar.engine_core.graph_contracts import build_graph_model_envelope
        from kogwistar.engine_core.models import Edge, Node
        from tests._helpers.graph_builders import (
            build_entity_node,
            build_relationship_edge,
        )

        monkeypatch.setattr(
            engine_module,
            "_import_chroma_client",
            lambda: (
                lambda _settings: chromadb.HttpClient(host="127.0.0.1", port=chroma_port),
                Settings,
            ),
        )
        monkeypatch.setenv("KOGWISTAR_IMPL_META_STORE", "python")
        namespace = f"rust-python-chroma-{uuid.uuid4().hex}"
        data_path = tmp_path / "shared-meta"
        source_id, target_id, edge_id = (
            f"{namespace}-source",
            f"{namespace}-target",
            f"{namespace}-edge",
        )
        preparer = GraphKnowledgeEngine(
            persist_directory=str(data_path),
            namespace=namespace,
            persistence_mode="two_stage",
            embedding_profile_mode="inspect",
            embedding_function=lambda documents_or_texts: [
                [0.6, 0.8] for _ in documents_or_texts
            ],
        )
        try:
            source = build_entity_node(
                node_id=source_id,
                doc_id="rust-chroma-write",
                label="Rust source",
                embedding=[0.6, 0.8],
                metadata={"visibility": "public"},
            )
            target = build_entity_node(
                node_id=target_id,
                doc_id="rust-chroma-write",
                label="Rust target",
                embedding=[0.6, 0.8],
                metadata={"visibility": "public"},
            )
            edge = build_relationship_edge(
                edge_id=edge_id,
                src=source_id,
                tgt=target_id,
                doc_id="rust-chroma-write",
                label="Rust relation",
                embedding=[0.6, 0.8],
                metadata={"visibility": "public"},
            )

            def mutation_for(entity: Node | Edge) -> dict[str, object]:
                if isinstance(entity, Node):
                    document, metadata = preparer.write.node_doc_and_meta(entity)
                    table = "gke_nodes"
                    kind = "node"
                else:
                    document = entity.model_dump_json(field_mode="backend")
                    metadata = preparer.write.enrich_edge_meta(entity)
                    table = "gke_edges"
                    kind = "edge"
                return {
                    "scope": {"namespace": namespace},
                    "table": table,
                    "entity_kind": kind,
                    "event_id": f"{entity.id}-rust-chroma-event",
                    "op": "ADD",
                    "payload": entity.model_dump(
                        field_mode="backend", exclude=["embedding"], dump_format="json"
                    ),
                    "record": {
                        "id": entity.id,
                        "document": document,
                        "metadata": metadata,
                        "embedding": list(entity.embedding or []),
                    },
                    "embedding_dim": 2,
                    "model_envelope": build_graph_model_envelope(
                        entity, exclude=["embedding"]
                    ),
                }

            batch = {
                "contract_version": 1,
                "atomic": True,
                "mutations": [
                    mutation_for(source),
                    mutation_for(target),
                    mutation_for(edge),
                ],
            }
        finally:
            preparer.close()

        rust_port = _port()
        secret = uuid.uuid4().hex
        env = os.environ.copy()
        for name in ("JWT_SECRET", "JWT_ALG", "JWT_ISS", "JWT_AUD"):
            env.pop(name, None)
        env.update(
            {
                "AUTH_MODE": "jwt",
                "JWT_SECRET": secret,
                "JWT_ALG": "HS256",
                "KOGWISTAR_BACKEND": "sqlite",
                "KOGWISTAR_META_SQLITE_PATH": str(data_path / "meta.sqlite"),
                "KOGWISTAR_CHROMA_ENDPOINT": chroma_endpoint,
                "KOGWISTAR_CHROMA_NODE_COLLECTION": "nodes",
                "KOGWISTAR_CHROMA_EDGE_COLLECTION": "edges",
                "KOGWISTAR_EMBEDDING_WORKER_INLINE": "true",
                "KOGWISTAR_EMBEDDING_PROVIDER": "ollama",
                "KOGWISTAR_EMBEDDING_MODEL": "interop-fixture-v1",
                "KOGWISTAR_EMBEDDING_DIMENSION": "2",
                "KOGWISTAR_EMBEDDING_ENDPOINT": embedding_endpoint,
                "KOGWISTAR_SERVER_HOST": "127.0.0.1",
                "KOGWISTAR_SERVER_PORT": str(rust_port),
                "RUST_LOG": "warn",
            }
        )
        rust_process = subprocess.Popen(
            [str(SERVER)], cwd=ROOT, env=env, stdout=rust_log, stderr=subprocess.STDOUT
        )
        base = f"http://127.0.0.1:{rust_port}"
        _wait_for_http_process(rust_process, f"{base}/health", "Rust API")
        claims = {
            "sub": "rust-chroma-writer",
            "role": "rw",
            "ns": ["knowledge"],
            "storage_ns": namespace,
            "capabilities": ["write_graph"],
            "exp": int(time.time()) + 300,
        }
        response = httpx.post(
            f"{base}/internal/graph/mutations",
            headers={"Authorization": f"Bearer {_token(secret, claims)}"},
            json=batch,
            timeout=20,
        )
        assert response.status_code == 200, response.text
        assert response.json().get("projection_consistency") == "eventual"
        assert all(item["mutated"] for item in response.json()["results"])
        retry = httpx.post(
            f"{base}/internal/graph/mutations",
            headers={"Authorization": f"Bearer {_token(secret, claims)}"},
            json=batch,
            timeout=20,
        )
        assert retry.status_code == 200, retry.text
        assert all(item["mutated"] is False for item in retry.json()["results"])

        client = chromadb.HttpClient(host="127.0.0.1", port=chroma_port)
        deadline = time.monotonic() + 30
        expected = {"nodes": {source_id, target_id}, "edges": {edge_id}}
        observed: dict[str, set[str]] = {}
        while time.monotonic() < deadline:
            try:
                observed = {
                    name: set(client.get_collection(name).get(ids=sorted(ids))["ids"])
                    for name, ids in expected.items()
                }
            except chromadb.errors.InternalError:
                # Transient mid-write segment state; keep polling to deadline.
                pass
            if observed == expected:
                break
            if rust_process.poll() is not None:
                raise AssertionError("Rust server exited before Chroma projection")
            time.sleep(0.1)
        assert observed == expected, observed

        rust_process.terminate()
        rust_process.wait(timeout=10)
        rust_process = None
        verifier = GraphKnowledgeEngine(
            persist_directory=str(data_path),
            namespace=namespace,
            persistence_mode="two_stage",
            embedding_profile_mode="inspect",
            embedding_function=lambda documents_or_texts: [
                [0.6, 0.8] for _ in documents_or_texts
            ],
        )
        try:
            events = list(verifier.meta_sqlite.iter_entity_events(namespace=namespace))
            assert len(events) == 3
            assert {
                (event[1], event[2], event[3])
                for event in events
            } == {
                ("node", source_id, "ADD"),
                ("node", target_id, "ADD"),
                ("edge", edge_id, "ADD"),
            }
            python_nodes = verifier.read.get_nodes(ids=[source_id, target_id])
            python_edges = verifier.read.get_edges(ids=[edge_id])
            assert {node.id for node in python_nodes} == {source_id, target_id}
            assert len(python_edges) == 1
            assert python_edges[0].source_ids == [source_id]
            assert python_edges[0].target_ids == [target_id]
        finally:
            verifier.close()
    finally:
        if rust_process is not None:
            rust_process.terminate()
            rust_process.wait(timeout=10)
        embedding_server.shutdown()
        embedding_server.server_close()
        embedding_thread.join(timeout=5)
        rust_log.close()
        chroma_process.terminate()
        chroma_process.wait(timeout=10)


@pytest.mark.manual
@pytest.mark.integration
@pytest.mark.e2e
def test_python_stage1_is_promoted_by_rust_native_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Rust-only server resumes Python's closed SQLite Stage-1 work."""
    script_name = "chroma.exe" if os.name == "nt" else "chroma"
    interpreter_chroma = Path(sysconfig.get_path("scripts")) / script_name
    chroma_command = (
        str(interpreter_chroma)
        if interpreter_chroma.is_file()
        else shutil.which("chroma")
    )
    if chroma_command is None:
        pytest.skip("install the Chroma extra and CLI to run this manual integration")
    if not _server_is_current():
        pytest.skip("build the current Rust kogwistar-server binary first")

    embedding_requests: list[list[str]] = []

    class OllamaEmbedHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if self.path != "/api/embed":
                self.send_error(404)
                return
            size = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(size))
            texts = request.get("input")
            if not isinstance(texts, list):
                self.send_error(400)
                return
            embedding_requests.append([str(text) for text in texts])
            body = json.dumps({"embeddings": [[0.6, 0.8] for _ in texts]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            return

    chroma_port = _port()
    chroma_endpoint = f"http://127.0.0.1:{chroma_port}"
    chroma_process = subprocess.Popen(
        [
            chroma_command,
            "run",
            "--path",
            str(tmp_path / "chroma-data"),
            "--host",
            "127.0.0.1",
            "--port",
            str(chroma_port),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    embedding_server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaEmbedHandler)
    embedding_thread = threading.Thread(target=embedding_server.serve_forever, daemon=True)
    embedding_thread.start()
    embedding_endpoint = f"http://127.0.0.1:{embedding_server.server_port}"
    rust_process: subprocess.Popen[bytes] | None = None
    rust_log_path = tmp_path / "rust-server.log"
    rust_log = rust_log_path.open("wb")
    try:
        _wait_for_http_process(
            chroma_process, f"{chroma_endpoint}/api/v2/heartbeat", "Chroma"
        )

        import chromadb

        import kogwistar.engine_core.engine as engine_module
        from kogwistar.engine_core.engine import GraphKnowledgeEngine
        from tests._helpers.graph_builders import build_entity_node, build_relationship_edge

        monkeypatch.setattr(
            engine_module,
            "_import_chroma_client",
            lambda: (
                lambda _settings: chromadb.HttpClient(
                    host="127.0.0.1", port=chroma_port
                ),
                chromadb.config.Settings,
            ),
        )
        monkeypatch.setenv("KOGWISTAR_IMPL_META_STORE", "python")
        namespace = f"python-rust-worker-{uuid.uuid4().hex}"
        source_id = f"{namespace}-source"
        target_id = f"{namespace}-target"
        edge_id = f"{namespace}-edge"
        data_path = tmp_path / "shared-meta"
        writer = GraphKnowledgeEngine(
            persist_directory=str(data_path),
            namespace=namespace,
            persistence_mode="two_stage",
            embedding_profile_mode="inspect",
            embedding_function=lambda texts: [[0.01, 0.01] for _ in texts],
        )
        try:
            writer.write.add_node(
                build_entity_node(
                    node_id=source_id,
                    doc_id="cross-language-worker-doc",
                    label="Python staged source node",
                )
            )
            writer.write.add_node(
                build_entity_node(
                    node_id=target_id,
                    doc_id="cross-language-worker-doc",
                    label="Python staged target node",
                )
            )
            writer.write.add_edge(
                build_relationship_edge(
                    edge_id=edge_id,
                    src=source_id,
                    tgt=target_id,
                    doc_id="cross-language-worker-doc",
                    label="Python staged relationship",
                )
            )
            assert all(
                writer.meta_sqlite.get_stage1_node_projection(namespace, node_id)
                is not None
                for node_id in (source_id, target_id)
            )
            assert writer.meta_sqlite.get_stage1_node_projection(
                namespace, f"edge:{edge_id}"
            )
            pending = writer.meta_sqlite.list_index_jobs(namespace=namespace)
            assert {job.entity_id for job in pending if job.status == "PENDING"} >= {
                source_id,
                target_id,
                edge_id,
            }
        finally:
            writer.close()

        rust_port = _port()
        secret = uuid.uuid4().hex
        env = os.environ.copy()
        for name in (
            "JWT_SECRET",
            "JWT_ALG",
            "JWT_ISS",
            "JWT_AUD",
            "KOGWISTAR_PROJECTION_RECONCILE_INTERVAL_S",
            "KOGWISTAR_PROJECTION_RECONCILE_NAMESPACE",
        ):
            env.pop(name, None)
        env.update(
            {
                "AUTH_MODE": "jwt",
                "JWT_SECRET": secret,
                "JWT_ALG": "HS256",
                "KOGWISTAR_BACKEND": "sqlite",
                "KOGWISTAR_META_SQLITE_PATH": str(data_path / "meta.sqlite"),
                "KOGWISTAR_CHROMA_ENDPOINT": chroma_endpoint,
                "KOGWISTAR_CHROMA_NODE_COLLECTION": "nodes",
                "KOGWISTAR_CHROMA_EDGE_COLLECTION": "edges",
                "KOGWISTAR_EMBEDDING_WORKER_INLINE": "true",
                "KOGWISTAR_EMBEDDING_PROVIDER": "ollama",
                "KOGWISTAR_EMBEDDING_MODEL": "fixture-embedding-v1",
                "KOGWISTAR_EMBEDDING_DIMENSION": "2",
                "KOGWISTAR_EMBEDDING_ENDPOINT": embedding_endpoint,
                "KOGWISTAR_SERVER_HOST": "127.0.0.1",
                "KOGWISTAR_SERVER_PORT": str(rust_port),
            }
        )
        rust_process = subprocess.Popen(
            [str(SERVER)],
            cwd=ROOT,
            env=env,
            stdout=rust_log,
            stderr=subprocess.STDOUT,
        )
        base = f"http://127.0.0.1:{rust_port}"
        _wait_for_http_process(rust_process, f"{base}/health", "Rust API")
        health = httpx.get(f"{base}/health", timeout=2).json()
        assert health.get("embedding_inline_worker_enabled") is True, health
        deadline = time.monotonic() + 30
        client = chromadb.HttpClient(host="127.0.0.1", port=chroma_port)
        expected_projection = {
            "nodes": {source_id, target_id},
            "edges": {edge_id},
        }
        expected_entity_ids = {source_id, target_id, edge_id}
        projected: dict[str, dict[str, object]] = {}

        def all_projection_jobs_done() -> bool:
            database_uri = (data_path / "meta.sqlite").resolve().as_uri() + "?mode=ro"
            try:
                with closing(
                    sqlite3.connect(database_uri, uri=True, timeout=0.2)
                ) as connection:
                    rows = connection.execute(
                        "SELECT entity_id, status FROM index_jobs "
                        "WHERE namespace = ? AND entity_id IN (?, ?, ?)",
                        (namespace, source_id, target_id, edge_id),
                    ).fetchall()
            except sqlite3.OperationalError:
                return False
            statuses_by_entity: dict[str, list[str]] = {}
            for entity_id, status in rows:
                statuses_by_entity.setdefault(entity_id, []).append(status)
            return expected_entity_ids <= statuses_by_entity.keys() and all(
                all(status == "DONE" for status in statuses_by_entity[entity_id])
                for entity_id in expected_entity_ids
            )

        while time.monotonic() < deadline:
            for collection_name, entity_ids in expected_projection.items():
                try:
                    result = client.get_collection(collection_name).get(
                        ids=sorted(entity_ids), include=["embeddings", "metadatas"]
                    )
                except chromadb.errors.InternalError:
                    # Transient mid-write segment state; keep polling to deadline.
                    continue
                if set(result["ids"]) == entity_ids:
                    projected[collection_name] = result
            if set(projected) == set(expected_projection) and all_projection_jobs_done():
                break
            if rust_process.poll() is not None:
                raise AssertionError(
                    f"Rust API exited before projection: {rust_process.returncode}"
                )
            time.sleep(0.1)
        if set(projected) != set(expected_projection):
            rust_log.flush()
            details = rust_log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise AssertionError(
                "Rust inline worker did not promote Python Stage-1 nodes and edge; "
                f"embedding_requests={embedding_requests!r}; server_log_tail={details!r}"
            )
        if not all_projection_jobs_done():
            raise AssertionError(
                "Rust worker projected records but did not durably acknowledge every job"
            )
        for collection_name in ("nodes", "edges"):
            for metadata, embedding in zip(
                projected[collection_name]["metadatas"],
                projected[collection_name]["embeddings"],
                strict=True,
            ):
                assert metadata["_kogwistar_stage2_ready"] is True
                assert metadata["namespace"] == namespace
                assert embedding == pytest.approx([0.6, 0.8])

        rust_process.terminate()
        rust_process.wait(timeout=10)
        rust_process = None

        verifier = GraphKnowledgeEngine(
            persist_directory=str(data_path),
            namespace=namespace,
            persistence_mode="two_stage",
            embedding_profile_mode="inspect",
            embedding_function=lambda texts: [[0.01, 0.01] for _ in texts],
        )
        try:
            assert all(
                verifier.meta_sqlite.get_stage1_node_projection(namespace, node_id)
                is None
                for node_id in (source_id, target_id)
            )
            assert (
                verifier.meta_sqlite.get_stage1_node_projection(
                    namespace, f"edge:{edge_id}"
                )
                is None
            )
            for entity_kind, entity_ids in (
                ("node", (source_id, target_id)),
                ("edge", (edge_id,)),
            ):
                for entity_id in entity_ids:
                    completed = verifier.meta_sqlite.list_index_jobs(
                        namespace=namespace,
                        entity_kind=entity_kind,
                        entity_id=entity_id,
                    )
                    assert completed and completed[0].status == "DONE"
            python_edge = verifier.backend.edge_get(
                ids=[edge_id], include=["embeddings", "metadatas"]
            )
            assert python_edge["ids"] == [edge_id]
            assert python_edge["embeddings"][0] == pytest.approx([0.6, 0.8])
            python_nodes = verifier.read.get_nodes(ids=[source_id, target_id])
            python_edges = verifier.read.get_edges(ids=[edge_id])
            assert {node.id for node in python_nodes} == {source_id, target_id}
            assert {edge.id for edge in python_edges} == {edge_id}
            assert python_edges[0].source_ids == [source_id]
            assert python_edges[0].target_ids == [target_id]
        finally:
            verifier.close()
    finally:
        if rust_process is not None:
            rust_process.terminate()
            rust_process.wait(timeout=10)
        embedding_server.shutdown()
        embedding_server.server_close()
        embedding_thread.join(timeout=5)
        rust_log.close()
        chroma_process.terminate()
        chroma_process.wait(timeout=10)


@pytest.mark.manual
@pytest.mark.integration
@pytest.mark.e2e
def test_rust_metadata_stage1_is_promoted_by_python_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Python's worker consumes Rust-owned Stage-1 node and edge records."""
    script_name = "chroma.exe" if os.name == "nt" else "chroma"
    interpreter_chroma = Path(sysconfig.get_path("scripts")) / script_name
    chroma_command = (
        str(interpreter_chroma)
        if interpreter_chroma.is_file()
        else shutil.which("chroma")
    )
    if chroma_command is None:
        pytest.skip("install the Chroma extra and CLI to run this manual integration")

    chroma_port = _port()
    chroma_endpoint = f"http://127.0.0.1:{chroma_port}"
    chroma_process = subprocess.Popen(
        [
            chroma_command,
            "run",
            "--path",
            str(tmp_path / "chroma-data"),
            "--host",
            "127.0.0.1",
            "--port",
            str(chroma_port),
        ],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_http_process(
            chroma_process, f"{chroma_endpoint}/api/v2/heartbeat", "Chroma"
        )

        import chromadb

        import kogwistar.engine_core.engine as engine_module
        from kogwistar.engine_core.engine import GraphKnowledgeEngine
        from tests._helpers.graph_builders import (
            build_entity_node,
            build_relationship_edge,
        )

        monkeypatch.setattr(
            engine_module,
            "_import_chroma_client",
            lambda: (
                lambda _settings: chromadb.HttpClient(
                    host="127.0.0.1", port=chroma_port
                ),
                chromadb.config.Settings,
            ),
        )
        monkeypatch.setenv("KOGWISTAR_IMPL_META_STORE", "rust")
        namespace = f"rust-python-worker-{uuid.uuid4().hex}"
        source_id = f"{namespace}-source"
        target_id = f"{namespace}-target"
        edge_id = f"{namespace}-edge"
        data_path = tmp_path / "shared-meta"
        rust_meta_writer = GraphKnowledgeEngine(
            persist_directory=str(data_path),
            namespace=namespace,
            persistence_mode="two_stage",
            embedding_profile_mode="inspect",
            embedding_function=lambda texts: [[0.01, 0.01] for _ in texts],
        )
        try:
            rust_meta_writer.write.add_node(
                build_entity_node(
                    node_id=source_id,
                    doc_id="rust-stage1-chroma-doc",
                    label="Rust metadata source node",
                )
            )
            rust_meta_writer.write.add_node(
                build_entity_node(
                    node_id=target_id,
                    doc_id="rust-stage1-chroma-doc",
                    label="Rust metadata target node",
                )
            )
            rust_meta_writer.write.add_edge(
                build_relationship_edge(
                    edge_id=edge_id,
                    src=source_id,
                    tgt=target_id,
                    doc_id="rust-stage1-chroma-doc",
                    label="Rust metadata relationship",
                )
            )
            assert (
                rust_meta_writer.meta_sqlite.sqlite_implementation == "rust"
            )
            pending = rust_meta_writer.meta_sqlite.list_index_jobs(namespace=namespace)
            assert {job.entity_id for job in pending if job.status == "PENDING"} >= {
                source_id,
                target_id,
                edge_id,
            }
        finally:
            rust_meta_writer.close()

        monkeypatch.setenv("KOGWISTAR_IMPL_META_STORE", "python")
        python_worker_engine = GraphKnowledgeEngine(
            persist_directory=str(data_path),
            namespace=namespace,
            persistence_mode="two_stage",
            embedding_profile_mode="inspect",
            embedding_function=lambda texts: [[0.6, 0.8] for _ in texts],
        )
        try:
            worker = python_worker_engine.indexing.make_index_job_worker(
                max_jobs_per_tick=20
            )
            metrics = worker.tick()
            assert metrics.done >= 3, metrics
            client = chromadb.HttpClient(host="127.0.0.1", port=chroma_port)
            for collection_name, expected_ids in (
                ("nodes", {source_id, target_id}),
                ("edges", {edge_id}),
            ):
                projected = client.get_collection(collection_name).get(
                    ids=sorted(expected_ids), include=["embeddings", "metadatas"]
                )
                assert set(projected["ids"]) == expected_ids
                for metadata, embedding in zip(
                    projected["metadatas"], projected["embeddings"], strict=True
                ):
                    assert metadata["_kogwistar_stage2_ready"] is True
                    assert metadata["namespace"] == namespace
                    assert embedding == pytest.approx([0.6, 0.8])
            for entity_kind, entity_ids in (
                ("node", (source_id, target_id)),
                ("edge", (edge_id,)),
            ):
                for entity_id in entity_ids:
                    jobs = python_worker_engine.meta_sqlite.list_index_jobs(
                        namespace=namespace,
                        entity_kind=entity_kind,
                        entity_id=entity_id,
                    )
                    assert jobs and jobs[0].status == "DONE"
        finally:
            python_worker_engine.close()
    finally:
        chroma_process.terminate()
        chroma_process.wait(timeout=10)

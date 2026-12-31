from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from graphlib import TopologicalSorter
from pydantic import BaseModel
from typing import TYPE_CHECKING, Any, cast

from ..async_compat import run_awaitable_blocking
from ..models import (
    Document,
    Edge,
    GraphExtractionWithIDs,
    Grounding,
    LLMGraphExtraction,
    LLMEdge,
    LLMNode,
    Node,
    PureChromaEdge,
    PureChromaNode,
    PureGraph,
    Span,
)
from ..types import (
    PersistedDocumentGraphResult,
    PersistedGraphResult,
    ToposortIngestResult,
)
from ...json_types import JsonObject, JsonValue
from ...implementation_selection import (
    ImplementationSelectionSnapshot,
    implementation_selection_bound,
)
from ..utils.aliasing import AliasBook, _is_alias, _is_new_edge, _is_new_node, _is_uuid
from .base import NamespaceProxy
from .read import stage1_row_is_current

if TYPE_CHECKING:
    from ..engine import GraphKnowledgeEngine


def _backend_mapping(value: object) -> dict[str, Any]:
    """Narrow optional backend responses before consuming JSON-like fields."""
    if not isinstance(value, Mapping):
        return {}
    return dict(value)


class PersistSubsystem(NamespaceProxy["GraphKnowledgeEngine"]):
    def __init__(self, engine: GraphKnowledgeEngine) -> None:
        super().__init__(engine)

    @property
    def _implementation_selection_snapshot(self) -> ImplementationSelectionSnapshot | None:
        return getattr(self._e, "_implementation_selection_snapshot", None)

    @staticmethod
    def _merge_groundings(
        prior_json: str | None, incoming: list[Grounding]
    ) -> tuple[Grounding, str]:
        prior: list[Any] = []
        if prior_json:
            try:
                decoded = json.loads(prior_json)
                if isinstance(decoded, list):
                    prior = decoded
            except Exception:
                prior = []

        spans: list[Span] = []
        for value in prior:
            candidates = value.get("spans", []) if isinstance(value, dict) else []
            for candidate in candidates:
                spans.append(Span.model_validate(candidate))
        for grounding in incoming:
            spans.extend(grounding.spans)

        def identity(span: Span) -> tuple[Any, ...]:
            return (
                span.doc_id,
                span.document_page_url,
                getattr(span, "start_page", None),
                span.start_char,
                getattr(span, "end_page", None),
                span.end_char,
            )

        unique: dict[tuple[Any, ...], Span] = {}
        for span in spans:
            unique[identity(span)] = span
        merged = Grounding(spans=list(unique.values()))
        payload = json.dumps(
            [merged.model_dump(field_mode="backend")],
            ensure_ascii=False,
        )
        return merged, payload

    @staticmethod
    def _promote_llm_entity_payload(
        obj: BaseModel, *, insertion_method: str
    ) -> dict[str, Any]:
        model_dump = cast(Callable[..., dict[str, Any]], obj.model_dump)
        payload = model_dump(field_mode="llm")
        payload["mentions"] = [
            grounding.model_dump(field_mode="backend")
            for grounding in (getattr(obj, "mentions", None) or [])
        ]
        for grounding in payload.get("mentions") or []:
            for span in grounding.get("spans") or []:
                if span.get("insertion_method") is None:
                    span["insertion_method"] = insertion_method
        return payload

    @staticmethod
    def _alloc_real_ids(
        parsed: LLMGraphExtraction | PureGraph | GraphExtractionWithIDs,
    ) -> tuple[dict[str, str], dict[str, str]]:
        nn2id: dict[str, str] = {}
        ne2id: dict[str, str] = {}

        def map_id(x: str) -> str:
            if x.startswith("nn:"):
                nn2id.setdefault(x, str(uuid.uuid4()))
                return nn2id[x]
            if x.startswith("ne:"):
                ne2id.setdefault(x, str(uuid.uuid4()))
                return ne2id[x]
            return x

        for n in parsed.nodes or []:
            if n.id:
                n.id = map_id(n.id)
        for e in parsed.edges or []:
            if e.id:
                e.id = map_id(e.id)
            e.source_ids = [map_id(x) for x in (e.source_ids or [])]
            e.target_ids = [map_id(x) for x in (e.target_ids or [])]
            if hasattr(e, "source_edge_ids"):
                e.source_edge_ids = [map_id(x) for x in (e.source_edge_ids or [])]
            if hasattr(e, "target_edge_ids"):
                e.target_edge_ids = [map_id(x) for x in (e.target_edge_ids or [])]
        return nn2id, ne2id

    def preflight_validate(
        self,
        parsed: LLMGraphExtraction | PureGraph | GraphExtractionWithIDs,
        alias_key: str,
        alias_book: AliasBook | None = None,
    ) -> tuple[set[str], set[str]]:
        self.resolve_llm_ids(alias_key, parsed, alias_book=alias_book)

        batch_node_ids = {str(n.id) for n in parsed.nodes if n.id is not None}
        batch_edge_ids = {str(e.id) for e in parsed.edges if e.id is not None}

        need_nodes, need_edges = set(), set()
        for e in parsed.edges:
            need_nodes.update(str(x) for x in (e.source_ids or []) if x is not None)
            need_nodes.update(str(x) for x in (e.target_ids or []) if x is not None)
            if getattr(e, "source_edge_ids", None):
                need_edges.update(
                    str(x) for x in (e.source_edge_ids or []) if x is not None
                )
            if getattr(e, "target_edge_ids", None):
                need_edges.update(
                    str(x) for x in (e.target_edge_ids or []) if x is not None
                )

        need_nodes -= batch_node_ids
        need_edges -= batch_edge_ids

        missing_nodes, missing_edges = set(), set()
        if need_nodes:
            got = set(
                _backend_mapping(
                    run_awaitable_blocking(
                        self._e.backend.node_get(ids=list(need_nodes))
                    )
                ).get("ids")
                or []
            )
            got = {str(x) for x in got if x is not None}
            missing_nodes = need_nodes - got
        if need_edges:
            got = set(
                _backend_mapping(
                    run_awaitable_blocking(
                        self._e.backend.edge_get(ids=list(need_edges))
                    )
                ).get("ids")
                or []
            )
            got = {str(x) for x in got if x is not None}
            missing_edges = need_edges - got

        if missing_nodes or missing_edges:
            raise ValueError(
                f"Dangling references: nodes={sorted(missing_nodes)}, edges={sorted(missing_edges)}"
            )
        return batch_node_ids, batch_edge_ids

    def resolve_llm_ids(
        self,
        doc_id: str,
        parsed: LLMGraphExtraction | PureGraph | GraphExtractionWithIDs,
        alias_book: AliasBook | None = None,
    ) -> None:
        """Resolve graph-extraction identifiers into persisted backend IDs.

        This resolver is meant for newly parsed extraction payloads. It accepts
        batch-local `nn:<slug>` / `ne:<slug>` tokens, resolvable aliases,
        canonical UUIDs, and the limited node-label fallback already used by the
        extraction pipeline.

        Same-batch `nn:*` tokens are rewritten to a shared backend ID so that
        edges may point to nodes created in the same payload.
        """
        if alias_book is None:
            book = self._e._alias_book(doc_id)
        else:
            book = alias_book
        def _looks_like_batch_local_node(token: str | None) -> bool:
            return bool(token) and (
                _is_new_node(token) or str(token).startswith("ne:")
            )

        def de_alias(x: str, *, kind: str) -> str:
            if not x:
                return x
            if _is_uuid(x):
                return x
            if kind == "node":
                return book.resolve_node(x)
            return book.resolve_edge(x)

        nn2uuid: dict[str, str] = {}
        batch_node_ids: dict[str, str] = {}
        for n in parsed.nodes:
            token = cast(str | None, getattr(n, "local_id", None)) or n.id
            
            if token is None or token == "":
                n.id = str(uuid.uuid4())
                batch_node_ids[token or n.id] = n.id
                continue

            if _looks_like_batch_local_node(token):
                rid = nn2uuid.get(token)
                if rid is None:
                    rid = str(uuid.uuid4())
                    nn2uuid[token] = rid
                n.id = rid
            else:
                n.id = de_alias(token, kind="node")
            batch_node_ids[token] = n.id
            batch_node_ids[n.id] = n.id

        ne2uuid: dict[str, str] = {}
        for e in parsed.edges:
            tok = getattr(e, "local_id", None) or e.id
            if (
                (not tok)
                or _is_new_edge(tok)
                or _is_new_edge(getattr(e, "local_id", None))
            ):
                rid = ne2uuid.get(tok or "") or str(uuid.uuid4())
                if tok:
                    ne2uuid[tok] = rid
                e.id = rid
            else:
                e.id = de_alias(tok, kind="edge")

        def _res(xs: list[str] | None, kind: str) -> list[str] | None:
            if not xs:
                return None
            out: list[str] = []
            for x in xs:
                if kind == "node":
                    if _looks_like_batch_local_node(x):
                        rid = nn2uuid.get(x)
                        if not rid:
                            raise ValueError(f"Unknown temp node id: {x}")
                        out.append(rid)
                    elif x in batch_node_ids:
                        out.append(batch_node_ids[x])
                    elif _is_alias(x) or _is_uuid(x):
                        out.append(de_alias(x, kind="node"))
                    else:
                        key = (x or "").strip().lower()
                        rid = next(
                            (
                                n.id
                                for n in parsed.nodes
                                if (n.label or "").strip().lower() == key
                            ),
                            None,
                        )
                        if not rid:
                            raise ValueError(f"Unresolvable node endpoint token: {x}")
                        out.append(rid)
                else:
                    if _is_new_edge(x):
                        rid = ne2uuid.get(x)
                        if not rid:
                            raise ValueError(f"Unknown temp edge id: {x}")
                        out.append(rid)
                    elif _is_alias(x) or _is_uuid(x):
                        out.append(de_alias(x, kind="edge"))
                    else:
                        raise ValueError(f"Unresolvable edge endpoint token: {x}")
            return out

        for e in parsed.edges:
            e.source_ids = _res(e.source_ids, kind="node") or []
            e.target_ids = _res(e.target_ids, kind="node") or []
            e.source_edge_ids = _res(getattr(e, "source_edge_ids", None), kind="edge")
            e.target_edge_ids = _res(getattr(e, "target_edge_ids", None), kind="edge")

    def build_deps(
        self, parsed: LLMGraphExtraction | PureGraph | GraphExtractionWithIDs
    ) -> tuple[
        list[str],
        dict[str, str],
        dict[str, Node | Edge | LLMNode | LLMEdge | PureChromaNode | PureChromaEdge],
    ]:
        ts = TopologicalSorter()
        id2kind: dict[str, str] = {}
        id2obj: dict[
            str, Node | Edge | LLMNode | LLMEdge | PureChromaNode | PureChromaEdge
        ] = {}

        for n in parsed.nodes or []:
            rid = n.id or str(uuid.uuid4())
            id2kind[rid], id2obj[rid] = "node", n
            ts.add(rid)

        new_ids = set(id2obj.keys())

        def deps_for_edge(e: BaseModel) -> set[str]:
            deps: set[str] = set()
            for x in (getattr(e, "source_ids", None) or []) + (
                getattr(e, "target_ids", None) or []
            ):
                if x in new_ids and not self.exists_any(x):
                    deps.add(x)
            for x in getattr(e, "source_edge_ids", []) or []:
                if x in new_ids and not self.exists_any(x):
                    deps.add(x)
            for x in getattr(e, "target_edge_ids", []) or []:
                if x in new_ids and not self.exists_any(x):
                    deps.add(x)
            return deps

        for e in parsed.edges or []:
            rid = e.id or str(uuid.uuid4())
            id2kind[rid], id2obj[rid] = "edge", e
            ts.add(rid, *deps_for_edge(e))

        order = list(ts.static_order())
        return order, id2kind, id2obj

    def _stage1_endpoint_exists(self, entity_kind: str, entity_id: str) -> bool:
        if getattr(self._e, "persistence_mode", "single_stage") != "two_stage":
            return False
        adapter = getattr(self._e, "two_stage_projection_adapter", None)
        getter = getattr(getattr(self._e, "backend", None), "stage1_projection_get", None)
        row = None
        if adapter is not None and callable(getter):
            row = getter(
                namespace=str(getattr(self._e, "namespace", "default")),
                entity_kind=entity_kind,
                entity_id=entity_id,
            )
        if row is None:
            meta = getattr(self._e, "metadata", None)
            getter = getattr(meta, "get_stage1_node_projection", None)
            if callable(getter):
                row = getter(
                    str(getattr(self._e, "namespace", "default")),
                    f"{entity_kind}:{entity_id}",
                )
        if row is None:
            return False
        if not isinstance(row, Mapping):
            return False
        payload_value = row.get("payload")
        payload = payload_value if isinstance(payload_value, Mapping) else row
        row_id = payload.get("id") or row.get("entity_id") or entity_id
        if str(row_id) != str(entity_id):
            return False
        normalized_payload = dict(payload)
        normalized_payload.setdefault("id", entity_id)
        if "source_fingerprint" not in normalized_payload and row.get(
            "source_fingerprint"
        ) is not None:
            normalized_payload["source_fingerprint"] = row["source_fingerprint"]
        return stage1_row_is_current(
            self._e,
            entity_kind=entity_kind,
            row={"payload": normalized_payload},
        )

    def assert_endpoints_exist(self, edge: Edge | PureChromaEdge) -> None:
        """Enforce the structural ingest contract for edge writes.

        All referenced node and edge endpoints must already exist in the backend
        before the base edge row is accepted. Derived-index retries do not rescue
        edge-before-node ingest ordering, so callers that receive out-of-order
        events must retry or stage those edges outside this write path.
        """
        from ..rust_postgres_session import RustEnginePostgresMetaStore

        metadata = getattr(self._e, "metadata", None)

        def existing_endpoint_ids(
            *, entity_kind: str, entity_ids: set[str]
        ) -> set[str]:
            if not entity_ids:
                return set()

            def backend_existing_ids(ids: set[str]) -> set[str]:
                if not ids:
                    return set()
                getter = (
                    self._e.backend.node_get
                    if entity_kind == "node"
                    else self._e.backend.edge_get
                )
                return set(
                    _backend_mapping(
                        run_awaitable_blocking(getter(ids=sorted(ids)))
                    ).get("ids")
                    or []
                )

            if isinstance(metadata, RustEnginePostgresMetaStore):
                table_attr = "nodes" if entity_kind == "node" else "edges"
                table = getattr(self._e.backend, table_attr).name
                records = metadata.graph_projection_records(
                    namespace=str(getattr(self._e, "namespace", "default")),
                    workspace_id=None,
                    graph_space=None,
                    table=table,
                    ids=cast(JsonValue, sorted(entity_ids)),
                    metadata={},
                    limit=len(entity_ids),
                    for_update=metadata.transaction_active,
                )
                found = {str(record["id"]) for record in records}
                missing = entity_ids - found
                if not missing:
                    return found
                # PYTHON_PARITY_NOTE_V1: the structural endpoint contract is
                # namespace-agnostic, mirroring
                # ``adjudicate.AdjudicateSubsystem._backend_entity_exists``.
                # An endpoint id may legitimately live in another graph-space
                # namespace (cross-namespace grouping edges), which the
                # namespace-scoped projection query above cannot see; confirm
                # those ids at the unscoped backend primitive instead. Fails
                # closed: a backend error leaves ids unresolved and the write
                # is rejected exactly as before. Projection reads remain
                # strictly namespace-isolated; this supplement never widens
                # them.
                try:
                    found |= backend_existing_ids(missing)
                except Exception:
                    pass
                return found
            return backend_existing_ids(entity_ids)

        need_nodes = set((edge.source_ids or []) + (edge.target_ids or []))
        if need_nodes:
            got = existing_endpoint_ids(entity_kind="node", entity_ids=need_nodes)
            if got != need_nodes:
                got.update(
                    node_id for node_id in need_nodes - got
                    if self._stage1_endpoint_exists("node", node_id)
                )
            if got != need_nodes:
                raise ValueError(f"Missing node endpoints: {sorted(need_nodes - got)}")

        for attr in ("source_edge_ids", "target_edge_ids"):
            ids = set(getattr(edge, attr, None) or [])
            if ids:
                got = existing_endpoint_ids(entity_kind="edge", entity_ids=ids)
                if got != ids:
                    got.update(
                        edge_id for edge_id in ids - got
                        if self._stage1_endpoint_exists("edge", edge_id)
                    )
                if got != ids:
                    raise ValueError(
                        f"Missing edge endpoints in {attr}: {sorted(ids - got)}"
                    )

    async def assert_endpoints_exist_async(
        self, edge: Edge | PureChromaEdge
    ) -> None:
        """Async equivalent; consult async Stage-1 reads without sync SQL."""
        import inspect

        backend = self._e.backend
        adapter = getattr(self._e, "async_two_stage_projection_adapter", None)

        def current_stage1_row(
            kind: str, entity_id: str, row: Mapping[str, object]
        ) -> bool:
            payload_value = row.get("payload")
            payload = dict(payload_value) if isinstance(payload_value, Mapping) else dict(row)
            payload.setdefault("id", entity_id)
            if "source_fingerprint" not in payload and row.get("source_fingerprint") is not None:
                payload["source_fingerprint"] = row["source_fingerprint"]
            return stage1_row_is_current(
                self._e,
                entity_kind=kind,
                row={"payload": payload},
            )

        async def existing(kind: str, ids: set[str]) -> set[str]:
            if not ids:
                return set()
            getter = getattr(backend, f"async_{kind}_get", None)
            if not callable(getter):
                getter = getattr(backend, f"{kind}_get")
            result = getter(ids=list(ids))
            if inspect.isawaitable(result):
                result = await result
            if not isinstance(result, Mapping):
                return set()
            got = set(result.get("ids") or [])
            stage1_getter = getattr(backend, "stage1_projection_get_async", None)
            if callable(stage1_getter):
                get_stage1 = cast(
                    Callable[..., Awaitable[Mapping[str, object] | None]],
                    stage1_getter,
                )
                for entity_id in ids - got:
                    row = await get_stage1(
                        namespace=str(getattr(self._e, "namespace", "default")),
                        entity_kind=kind, entity_id=entity_id,
                    )
                    if row is not None and current_stage1_row(kind, entity_id, row):
                        got.add(entity_id)
            else:
                stage1_query = (
                    getattr(adapter, "stage1_query", None)
                    if adapter is not None
                    else None
                )
                if not callable(stage1_query):
                    return got
                query_stage1 = cast(
                    Callable[..., Awaitable[Iterable[Mapping[str, object]]]],
                    stage1_query,
                )
                rows = await query_stage1(entity_kind=kind, ids=list(ids))
                if not isinstance(rows, Iterable):
                    rows = []
                for row in rows:
                    if not isinstance(row, Mapping):
                        continue
                    payload_value = row.get("payload")
                    payload = payload_value if isinstance(payload_value, Mapping) else row
                    row_id = payload.get("id") or row.get("entity_id")
                    if row_id is not None and current_stage1_row(kind, str(row_id), row):
                        got.add(str(row_id))
            return got

        need_nodes = set((edge.source_ids or []) + (edge.target_ids or []))
        got_nodes = await existing("node", need_nodes)
        if got_nodes != need_nodes:
            raise ValueError(f"Missing node endpoints: {sorted(need_nodes - got_nodes)}")
        for attr in ("source_edge_ids", "target_edge_ids"):
            need_edges = set(getattr(edge, attr, None) or [])
            got_edges = await existing("edge", need_edges)
            if got_edges != need_edges:
                raise ValueError(
                    f"Missing edge endpoints in {attr}: {sorted(need_edges - got_edges)}"
                )

    def exists_node(self, rid: str) -> bool:
        # Preserve backend selection; direct backend reads bypass Rust authority.
        return bool(
            self._e.read.get_nodes(
                ids=[rid], limit=1, resolve_mode="include_tombstones"
            )
        )

    def exists_edge(self, rid: str) -> bool:
        return bool(
            self._e.read.get_edges(
                ids=[rid], limit=1, resolve_mode="include_tombstones"
            )
        )

    def exists_any(self, rid: str) -> bool:
        return self.exists_node(rid) or self.exists_edge(rid)

    def dealias_span(
        self, mentions: list[Grounding] | None, real_doc_id: str
    ) -> list[Grounding]:
        return self._e.extract.dealias_span(mentions, real_doc_id)

    def select_doc_context(
        self, doc_id: str, max_nodes: int = 200, max_edges: int = 400
    ) -> tuple[list[JsonObject], list[JsonObject]]:
        nodes = _backend_mapping(run_awaitable_blocking(self._e.backend.node_get(
            where={"doc_id": doc_id}, include=["documents"]
        )))
        edges = _backend_mapping(run_awaitable_blocking(self._e.backend.edge_get(
            where={"doc_id": doc_id}, include=["documents"]
        )))

        node_items: list[JsonObject] = []
        for i, (nid, ndoc) in enumerate(
            zip(nodes.get("ids", []) or [], nodes.get("documents", []) or [])
        ):
            if i >= max_nodes:
                break
            n = Node.model_validate_json(ndoc)
            node_items.append(cast(JsonObject, {
                "id": nid, "label": n.label, "type": n.type, "summary": n.summary
            }))

        edge_items: list[JsonObject] = []
        for i, (eid, edoc) in enumerate(
            zip(edges.get("ids", []) or [], edges.get("documents", []) or [])
        ):
            if i >= max_edges:
                break
            e = Edge.model_validate_json(edoc)
            edge_items.append(cast(JsonObject, {
                    "id": eid,
                    "relation": e.relation,
                    "source_ids": e.source_ids or [],
                    "target_ids": e.target_ids or [],
                }))

        return node_items, edge_items

    @implementation_selection_bound
    def persist_graph(
        self,
        *,
        parsed: PureGraph,
        session_id: str,
        mode: str | None = None,
    ) -> PersistedGraphResult:
        self.preflight_validate(parsed, alias_key=session_id)
        node_ids, edge_ids = [], []
        self._alloc_real_ids(parsed)
        order, id2kind, id2obj = self.build_deps(parsed)
        for rid in order:
            kind, obj = id2kind[rid], id2obj[rid]
            if kind == "node":
                ln = cast(Node, obj)
                if mode == "skip-if-exists":
                    got = _backend_mapping(
                        run_awaitable_blocking(self._e.backend.node_get(ids=[ln.id]))
                    )
                    if got.get("ids"):
                        node_ids.append(ln.id)
                        continue

                n = PureChromaNode(
                    id=ln.id,
                    label=ln.label,
                    type=ln.type,
                    summary=ln.summary,
                    domain_id=ln.domain_id,
                    canonical_entity_id=ln.canonical_entity_id,
                    properties=ln.properties,
                    doc_id=None,
                    embedding=None,
                    metadata={},
                )
                emb_text = f"{n.label}: {n.summary}"
                n.embedding = self._e._ef([emb_text])[0]
                self._e.write.add_pure_node(n)
                node_ids.append(n.id)
            elif kind == "edge":
                le = cast(Edge, obj)
                if mode == "skip-if-exists":
                    got = _backend_mapping(
                        run_awaitable_blocking(self._e.backend.edge_get(ids=[le.id]))
                    )
                    if got.get("ids"):
                        edge_ids.append(le.id)
                        continue
                e = PureChromaEdge(
                    id=le.id,
                    label=le.label,
                    type=le.type,
                    summary=le.summary,
                    domain_id=le.domain_id,
                    canonical_entity_id=le.canonical_entity_id,
                    properties=le.properties,
                    relation=le.relation,
                    source_ids=le.source_ids,
                    target_ids=le.target_ids,
                    source_edge_ids=getattr(le, "source_edge_ids", None),
                    target_edge_ids=getattr(le, "target_edge_ids", None),
                    doc_id=None,
                    embedding=None,
                    metadata={},
                )
                e.embedding = self._e._ef([f"{le.label}: {le.summary}"])[0]
                self._e.write.add_pure_edge(e)
                edge_ids.append(e.id)

        return {
            "node_ids": node_ids,
            "edge_ids": edge_ids,
            "nodes_added": len(node_ids),
            "edges_added": len(edge_ids),
        }

    @implementation_selection_bound
    def persist_graph_extraction(
        self,
        *,
        document: Document,
        parsed: LLMGraphExtraction,
        mode: str = "append",
        assign_real_id_in_place: bool = True,
    ) -> PersistedDocumentGraphResult:
        doc_id = document.id
        if not assign_real_id_in_place:
            parsed = parsed.model_copy(deep=True)
        if mode == "replace":
            self._e.rollback.rollback_document(doc_id)

        self._e.write.add_document(document)
        self.preflight_validate(parsed, doc_id)

        node_ids, edge_ids = [], []
        self._alloc_real_ids(parsed)
        order, id2kind, id2obj = self.build_deps(parsed)
        span_validator = self._e.get_span_validator_of_doc_type(document=document)
        nl = "\n"
        for rid in order:
            kind, obj = id2kind[rid], id2obj[rid]
            if kind == "node":
                ln: Node = Node.model_validate(
                    self._promote_llm_entity_payload(
                        obj,
                        insertion_method="llm_graph_extraction",
                    ),
                    context={"insertion_method": "llm_graph_extraction"},
                )
                ln.mentions = self.dealias_span(ln.mentions, document.id)
                if mode == "skip-if-exists":
                    got = _backend_mapping(
                        run_awaitable_blocking(self._e.backend.node_get(ids=[ln.id]))
                    )
                    if got.get("ids"):
                        node_ids.append(ln.id)
                        continue

                for g in ln.mentions:
                    for sp in g.spans:
                        result = span_validator.validate_span(
                            doc_id=doc_id,
                            span=sp,
                            engine=self._e,
                            doc=document
                            if document.id == sp.doc_id
                            else self._e.get_document(sp.doc_id),
                        )
                        if result["correctness"] is not True:
                            raise Exception(
                                f"Incorrect span occur in grounding {str(g)} span {str(sp)}"
                            )
                n = ln.model_copy(deep=True)
                emb_text = f"{n.label}: {n.summary} : {nl.join(i['context'] for i in self._e.extract_reference_contexts(ln)[:1])}"
                n.embedding = self._e._ef([emb_text])[0]
                self._e.write.add_node(n, doc_id=doc_id)
                node_ids.append(n.id)
            elif kind == "edge":
                le: Edge = Edge.model_validate(
                    self._promote_llm_entity_payload(
                        obj,
                        insertion_method="llm_graph_extraction",
                    ),
                    context={"insertion_method": "llm_graph_extraction"},
                )
                le.mentions = self.dealias_span(le.mentions, document.id)
                if mode == "skip-if-exists":
                    got = _backend_mapping(
                        run_awaitable_blocking(self._e.backend.edge_get(ids=[le.id]))
                    )
                    if got.get("ids"):
                        edge_ids.append(le.id)
                        continue
                for g in le.mentions:
                    for sp in g.spans:
                        result = span_validator.validate_span(
                            doc_id=doc_id,
                            span=sp,
                            engine=self._e,
                            doc=document
                            if document.id == sp.doc_id
                            else self._e.get_document(sp.doc_id),
                        )
                        if result["correctness"] is not True:
                            raise Exception(
                                f"Incorrect span occur in grounding {str(g)} span {str(sp)}"
                            )
                e = le.model_copy(deep=True)
                emb_text = f"{le.label}: {le.summary} : {nl.join(i['context'] for i in self._e.extract_reference_contexts(le)[:1])}"
                e.embedding = self._e._ef([emb_text])[0]
                self._e.write.add_edge(e, doc_id=doc_id)
                edge_ids.append(e.id)

        return {
            "document_id": doc_id,
            "node_ids": node_ids,
            "edge_ids": edge_ids,
            "nodes_added": len(node_ids),
            "edges_added": len(edge_ids),
        }

    @implementation_selection_bound
    def persist_document_graph_extraction(
        self,
        *,
        doc_id: str,
        parsed: GraphExtractionWithIDs | LLMGraphExtraction,
        mode: str = "append",
    ) -> PersistedDocumentGraphResult:
        self.preflight_validate(parsed, doc_id)

        node_ids, edge_ids = [], []
        self._alloc_real_ids(parsed)
        order, id2kind, id2obj = self.build_deps(parsed)

        document = self._e.read.get_document(doc_id)
        span_validator = self._e.get_span_validator_of_doc_type(doc_id=doc_id)
        nl = "\n"
        for rid in order:
            kind, obj = id2kind[rid], id2obj[rid]
            if kind == "node":
                ln = cast(Node, obj)
                ln.mentions = self.dealias_span(ln.mentions, doc_id)
                for g in ln.mentions:
                    for sp in g.spans:
                        result = span_validator.validate_span(
                            doc_id=doc_id,
                            span=sp,
                            engine=self._e,
                            doc=document
                            if document.id == sp.doc_id
                            else self._e.get_document(sp.doc_id),
                        )
                        if result["correctness"] is not True:
                            raise Exception(
                                f"Incorrect span occur in grounding {str(g)} span {str(sp)}"
                            )
                if mode == "skip-if-exists":
                    got = _backend_mapping(
                        run_awaitable_blocking(self._e.backend.node_get(ids=[ln.id]))
                    )
                    if got.get("ids"):
                        node_ids.append(ln.id)
                        continue
                n = ln
                emb_text = f"{n.label}: {n.summary} : {nl.join(i['context'] for i in self._e.extract_reference_contexts(ln)[:1])}"
                n.embedding = self._e._ef([emb_text])[0]
                self._e.write.add_node(n, doc_id=doc_id)
                node_ids.append(n.id)
            elif kind == "edge":
                le = cast(Edge, obj)
                le.mentions = self.dealias_span(le.mentions, doc_id)
                for g in le.mentions:
                    for sp in g.spans:
                        result = span_validator.validate_span(
                            doc_id=doc_id,
                            span=sp,
                            engine=self._e,
                            doc=document
                            if document.id == sp.doc_id
                            else self._e.get_document(sp.doc_id),
                        )
                        if result["correctness"] is not True:
                            raise Exception(
                                f"Incorrect span occur in grounding {str(g)} span {str(sp)}"
                            )
                if mode == "skip-if-exists":
                    got = _backend_mapping(
                        run_awaitable_blocking(self._e.backend.edge_get(ids=[le.id]))
                    )
                    if got.get("ids"):
                        edge_ids.append(le.id)
                        continue
                e = le
                emb_text = f"{le.label}: {le.summary} : {nl.join(i['context'] for i in self._e.extract_reference_contexts(le)[:1])}"
                e.embedding = self._e._ef([emb_text])[0]
                self._e.write.add_edge(e, doc_id=doc_id)
                edge_ids.append(e.id)

        return {
            "document_id": doc_id,
            "node_ids": node_ids,
            "edge_ids": edge_ids,
            "nodes_added": len(node_ids),
            "edges_added": len(edge_ids),
        }

    @implementation_selection_bound
    def ingest_with_toposort(
        self,
        parsed: LLMGraphExtraction | PureGraph | GraphExtractionWithIDs,
        *,
        doc_id: str,
    ) -> ToposortIngestResult:
        self._alloc_real_ids(parsed)
        order, id2kind, id2obj = self.build_deps(parsed)
        node_ids_added = set()
        edge_ids_added = set()
        nodes_added = edges_added = 0
        span_validator = self._e.get_span_validator_of_doc_type(doc_id=doc_id)
        for rid in order:
            kind, obj = id2kind[rid], id2obj[rid]

            if kind == "node":
                ln = cast(Node, obj)
                if self.exists_node(rid):
                    if ln.mentions:
                        prior = _backend_mapping(
                            run_awaitable_blocking(self._e.backend.node_get(
                                ids=[rid], include=["documents", "metadatas"]
                            ))
                        )
                        prior_meta = (prior.get("metadatas") or [None])[0] or {}
                        prior_mentions = cast(str, prior_meta.get("mentions"))
                        mentions, merged_json = self._merge_groundings(
                            prior_mentions, ln.mentions
                        )
                        doc = prior["documents"]
                        if not doc:
                            raise Exception("missing documents")
                        n = Node.model_validate_json(doc[0])
                        for sp in mentions.spans:
                            span_validator.validate_span(
                                span=sp, doc=self._e.read.get_document(sp.doc_id)
                            )
                        n.mentions = [mentions]
                        document = n.model_dump_json(field_mode="backend")
                        metadata = {
                            **{k: v for k, v in prior_meta.items() if v is not None},
                            "mentions": merged_json,
                        }
                        native_replaced = self._e.write.rust_postgres_replace_existing(
                            entity_kind="node",
                            entity_id=rid,
                            document=document,
                            metadata_patch=metadata,
                            payload=n.model_dump(field_mode="backend", exclude=["embedding"]),
                        )
                        if not native_replaced:
                            run_awaitable_blocking(self._e.backend.node_update(
                                ids=[rid],
                                documents=[document],
                                metadatas=[metadata],
                            ))
                            self._e.write.index_node_docs(n)
                    continue

                ln.mentions = self.dealias_span(ln.mentions, doc_id)
                node = ln
                self._e.write.add_node(node, doc_id=doc_id)
                nodes_added += 1
                node_ids_added.add(node.id)
            else:
                le = cast(Edge, obj)
                if self.exists_edge(rid):
                    if le.mentions:
                        prior = _backend_mapping(
                            run_awaitable_blocking(self._e.backend.edge_get(
                                ids=[rid], include=["documents", "metadatas"]
                            ))
                        )
                        prior_meta = (prior.get("metadatas") or [None])[0] or {}
                        prior_mentions = cast(str, prior_meta.get("references"))
                        mentions, merged_json = self._merge_groundings(
                            prior_mentions, le.mentions
                        )
                        doc = prior["documents"]
                        if not doc:
                            raise Exception("missing documents")
                        e = Edge.model_validate_json(doc[0])
                        for sp in mentions.spans:
                            span_validator.validate_span(
                                span=sp, doc=self._e.read.get_document(sp.doc_id)
                            )
                        e.mentions = [mentions]
                        document = e.model_dump_json(field_mode="backend")
                        metadata = {
                            **{k: v for k, v in prior_meta.items() if v is not None},
                            "references": merged_json,
                        }
                        native_replaced = self._e.write.rust_postgres_replace_existing(
                            entity_kind="edge",
                            entity_id=rid,
                            document=document,
                            metadata_patch=metadata,
                            payload=e.model_dump(field_mode="backend", exclude=["embedding"]),
                        )
                        if not native_replaced:
                            run_awaitable_blocking(self._e.backend.edge_update(
                                ids=[rid],
                                documents=[document],
                                metadatas=[metadata],
                            ))
                            self._e.write.maybe_reindex_edge_refs(e)
                    continue

                edge = le
                self._e.write.add_edge(edge, doc_id=doc_id)
                edge_ids_added.add(edge.id)
                edges_added += 1
        return {
            "document_id": doc_id,
            "node_ids": nodes_added,
            "edge_ids": edges_added,
            "nodes_added": len(node_ids_added),
            "edges_added": len(edge_ids_added),
        }

    @implementation_selection_bound
    def replay_namespace(
        self,
        *,
        namespace: str = "default",
        from_seq: int = 1,
        to_seq: int | None = None,
        apply_indexes: bool = False,
        repair_backend: bool = False,
    ) -> int:
        """Replay entity events back into one namespace's backend state.

        Replay suppresses event re-append to avoid recursive logging and can disable
        index-job enqueueing so base entities are restored first. If apply_indexes is
        enabled, a reconcile pass runs after replay; repair_backend additionally
        deletes current backend rows before reapplying ADD/REPLACE events.
        """
        iter_events = getattr(self._e.metadata, "iter_entity_events", None)
        if iter_events is None:
            return 0

        from .. import models

        last_seq = 0
        prev_log = getattr(self._e, "_disable_event_log", False)
        prev_idx = getattr(self._e, "_phase1_enable_index_jobs", False)

        self._e._disable_event_log = True
        if not apply_indexes:
            self._e._phase1_enable_index_jobs = False

        try:
            for seq, ek, eid, op, payload_json in iter_events(
                namespace=namespace,
                from_seq=int(from_seq),
                to_seq=(int(to_seq) if to_seq is not None else None),
            ):
                payload = {}
                try:
                    payload = json.loads(payload_json)
                except Exception:
                    payload = {}

                lifecycle_patch = payload.get("lifecycle_patch")
                if isinstance(lifecycle_patch, dict) and ek in {"node", "edge"}:
                    self._e.lifecycle.apply_replayed_lifecycle_patch(
                        entity_kind=ek,
                        entity_id=str(eid),
                        lifecycle_patch=lifecycle_patch,
                    )
                    last_seq = int(seq)
                    continue

                if (
                    repair_backend
                    and op in ("ADD", "REPLACE")
                    and not self._e.write.uses_rust_postgres_authority()
                ):
                    try:
                        if ek == "node":
                            run_awaitable_blocking(self._e.backend.node_delete(ids=[str(eid)]))
                        elif ek == "edge":
                            run_awaitable_blocking(self._e.backend.edge_delete(ids=[str(eid)]))
                    except Exception:
                        pass

                if ek == "node":
                    if op in ("ADD", "REPLACE"):
                        try:
                            node = models.Node.model_validate(payload)
                        except Exception:
                            node = models.Node.model_validate_json(json.dumps(payload))
                        self._e.write.add_node(node)
                    elif op in ("TOMBSTONE", "DELETE"):
                        self._e.lifecycle.tombstone_node(str(eid))

                elif ek == "edge":
                    if op in ("ADD", "REPLACE"):
                        try:
                            edge = models.Edge.model_validate(payload)
                        except Exception:
                            edge = models.Edge.model_validate_json(json.dumps(payload))
                        self._e.write.add_edge(edge)
                    elif op in ("TOMBSTONE", "DELETE"):
                        self._e.lifecycle.tombstone_edge(str(eid))

                elif ek == "document" and op in ("TOMBSTONE", "DELETE"):
                    run_awaitable_blocking(
                        self._e.backend.document_delete(ids=[str(eid)])
                    )

                elif ek == "search_index":
                    if op == "search_index.upsert":
                        from ..search_index.models import IndexingItem

                        try:
                            item = IndexingItem.model_validate(payload)
                        except Exception:
                            item = IndexingItem.model_validate_json(json.dumps(payload))
                        if hasattr(self._e, "search_index"):
                            self._e.search_index.upsert_entries([item])

                last_seq = int(seq)
        finally:
            self._e._disable_event_log = prev_log
            self._e._phase1_enable_index_jobs = prev_idx

        if apply_indexes and getattr(self._e, "_phase1_enable_index_jobs", False):
            try:
                self._e.reconcile_indexes(max_jobs=200)
            except Exception:
                pass

        return last_seq

    @implementation_selection_bound
    def replay_repair_namespace(
        self,
        *,
        namespace: str = "default",
        from_seq: int = 1,
        to_seq: int | None = None,
        apply_indexes: bool = False,
    ) -> int:
        """Replay a namespace in overwrite-first repair mode.

        This is the destructive variant of replay_namespace: current backend rows for
        replayed ADD/REPLACE events are cleared first so the event log can repair
        backend drift instead of layering on top of possibly corrupt state.
        """
        return self.replay_namespace(
            namespace=namespace,
            from_seq=from_seq,
            to_seq=to_seq,
            apply_indexes=apply_indexes,
            repair_backend=True,
        )

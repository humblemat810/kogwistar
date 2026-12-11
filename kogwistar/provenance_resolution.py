"""Read-side provenance references, bounded lineage, and safe projections.

These DTOs never create graph history. Existing nodes, edges, source maps, and
append-only ACL/redaction events remain the authority.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Annotated, Literal, cast
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .json_types import JsonValue


ReferenceKind = Literal["graph_node", "graph_edge", "document", "collection", "external_resource", "opaque"]
LifecycleKind = Literal["active", "redirected", "tombstoned", "missing", "unknown"]
ResolutionStatus = Literal["resolved", "unresolved", "not_locatable", "cycle", "cross_workspace", "truncated", "redacted"]
ViewKind = Literal["internal", "external"]
ALLOWED_LINEAGE_RELATIONS = frozenset({"references", "summarizes", "derived_from", "has_source_evidence", "generated_from"})
DEFAULT_EXTERNAL_POLICY = "redact"


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CharacterSpanLocatorV1(FrozenModel):
    kind: Literal["character_span"] = "character_span"
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    end_mode: Literal["exclusive"] = "exclusive"
    page_number: int | None = Field(default=None, ge=1)
    source_cluster_id: str | None = None
    excerpt: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> "CharacterSpanLocatorV1":
        if self.end_char <= self.start_char:
            raise ValueError("character span end_char must be greater than start_char")
        return self


class PageRegionLocatorV1(FrozenModel):
    kind: Literal["page_region"] = "page_region"
    page_number: int = Field(ge=1)
    printed_page_label: str | None = None
    bbox: dict[str, JsonValue] | None = None


class TemporalIntervalLocatorV1(FrozenModel):
    kind: Literal["temporal_interval"] = "temporal_interval"
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> "TemporalIntervalLocatorV1":
        if self.end_ms <= self.start_ms:
            raise ValueError("temporal interval end_ms must be greater than start_ms")
        return self


class StructuralPathLocatorV1(FrozenModel):
    kind: Literal["structural_path"] = "structural_path"
    path: str = Field(min_length=1)


class OpaqueLocatorV1(FrozenModel):
    kind: Literal["opaque"] = "opaque"
    payload: dict[str, JsonValue] = Field(default_factory=dict)


ProvenanceLocatorV1 = Annotated[
    CharacterSpanLocatorV1 | PageRegionLocatorV1 | TemporalIntervalLocatorV1 | StructuralPathLocatorV1 | OpaqueLocatorV1,
    Field(discriminator="kind"),
]


def _safe_external_uri(value: str) -> str | None:
    parsed = urlsplit(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        return None
    return value


class ProvenanceReferenceV1(FrozenModel):
    kind: ReferenceKind
    id: str = Field(min_length=1)
    workspace_id: str | None = None
    graph_space: str | None = None
    source_revision_id: str | None = None
    revision_document_id: str | None = None
    source_digest: str | None = None
    source_cluster_id: str | None = None
    fragment: str | None = None
    locator: ProvenanceLocatorV1 | None = None
    raw_ref: str | None = None

    @classmethod
    def graph_node(
        cls,
        node_id: str,
        *,
        workspace_id: str | None = None,
        graph_space: str | None = None,
        source_revision_id: str | None = None,
        revision_document_id: str | None = None,
        source_digest: str | None = None,
        source_cluster_id: str | None = None,
        fragment: str | None = None,
        locator: ProvenanceLocatorV1 | None = None,
        raw_ref: str | None = None,
    ) -> "ProvenanceReferenceV1":
        return cls(
            kind="graph_node",
            id=node_id,
            workspace_id=workspace_id,
            graph_space=graph_space,
            source_revision_id=source_revision_id,
            revision_document_id=revision_document_id,
            source_digest=source_digest,
            source_cluster_id=source_cluster_id,
            fragment=fragment,
            locator=locator,
            raw_ref=raw_ref,
        )

    def public_uri(self) -> str | None:
        if self.kind != "external_resource":
            return None
        return _safe_external_uri(self.id)

    def identity_key(self, *, include_locator: bool = False) -> str:
        payload: dict[str, JsonValue] = {
            "kind": self.kind,
            "id": self.id,
            "workspace_id": self.workspace_id,
            "graph_space": self.graph_space,
            "source_revision_id": self.source_revision_id,
            "revision_document_id": self.revision_document_id,
            "source_cluster_id": self.source_cluster_id,
        }
        if include_locator and self.locator is not None:
            payload["locator"] = cast(JsonValue, self.locator.model_dump(mode="json"))
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def external_copy(self) -> "ProvenanceReferenceV1":
        locator = self.locator
        if isinstance(locator, CharacterSpanLocatorV1):
            locator = locator.model_copy(update={"excerpt": None})
        return self.model_copy(update={"raw_ref": None, "locator": locator})


class ProvenanceRecordV1(FrozenModel):
    reference: ProvenanceReferenceV1
    label: str | None = None
    metadata: dict[str, JsonValue] = Field(default_factory=dict)
    lifecycle: LifecycleKind = "unknown"


class ProvenanceDocumentV1(FrozenModel):
    reference: ProvenanceReferenceV1
    text: str
    source_uri: str | None = None


class ProvenanceStepV1(FrozenModel):
    from_ref: ProvenanceReferenceV1
    to_ref: ProvenanceReferenceV1
    relation: str = Field(min_length=1)
    direct: bool = True


class RedactionEventV1(FrozenModel):
    event_id: str = Field(min_length=1)
    target: ProvenanceReferenceV1


class ProvenancePrincipal(FrozenModel):
    principal_id: str = Field(min_length=1)
    groups: tuple[str, ...] = ()
    security_scope: str | None = None

    def __init__(self, principal_id: str | None = None, **data: JsonValue) -> None:
        if principal_id is not None:
            data["principal_id"] = principal_id
        super().__init__(**data)


class ProvenanceItemV1(FrozenModel):
    reference: ProvenanceReferenceV1 | None = None
    path: list[ProvenanceStepV1] = Field(default_factory=list)
    status: ResolutionStatus = "resolved"
    lifecycle: LifecycleKind = "unknown"
    resolution_detail: str | None = None
    safe_label: str | None = None
    public_uri: str | None = None
    redaction_token: str | None = None
    direct: bool = False
    is_root: bool = False


class ProvenanceViewV1(FrozenModel):
    view: ViewKind
    root: ProvenanceReferenceV1
    items: list[ProvenanceItemV1] = Field(default_factory=list)
    visible_source_count: int = Field(default=0, ge=0)
    redacted_source_count: int = Field(default=0, ge=0)
    unresolved_source_count: int = Field(default=0, ge=0)
    truncated: bool = False
    complete: bool
    policy_version: str = "1"
    view_digest: str


class ProvenanceSnapshot(FrozenModel):
    records: list[ProvenanceRecordV1] = Field(default_factory=list)
    steps: list[ProvenanceStepV1] = Field(default_factory=list)
    documents: list[ProvenanceDocumentV1] = Field(default_factory=list)
    redaction_events: list[RedactionEventV1] = Field(default_factory=list)

    @classmethod
    def from_graph(
        cls,
        *,
        nodes: Iterable[object] = (),
        edges: Iterable[object] = (),
        documents: Iterable[ProvenanceDocumentV1] = (),
        redaction_events: Iterable[RedactionEventV1] = (),
    ) -> "ProvenanceSnapshot":
        records: list[ProvenanceRecordV1] = []
        steps: list[ProvenanceStepV1] = []
        for node in nodes:
            node_id = str(getattr(node, "id", "") or "")
            if not node_id:
                continue
            metadata = _metadata(node)
            records.append(
                ProvenanceRecordV1(
                    reference=parse_provenance_reference(node_id),
                    label=str(getattr(node, "label", "") or node_id),
                    metadata=metadata,
                    lifecycle=_lifecycle(metadata),
                )
            )
            referred = (getattr(node, "properties", {}) or {}).get("refers_to_id")
            if isinstance(referred, str) and referred:
                steps.append(ProvenanceStepV1(from_ref=_ref(node_id), to_ref=_ref(referred), relation="references"))
            for target in _metadata_ids(metadata, "derived_from_ids"):
                steps.append(ProvenanceStepV1(from_ref=_ref(node_id), to_ref=_ref(target), relation="derived_from"))
            if str(metadata.get("artifact_kind") or "") == "derived_knowledge":
                for target in _metadata_ids(metadata, "source_node_ids"):
                    steps.append(ProvenanceStepV1(from_ref=_ref(node_id), to_ref=_ref(target), relation="derived_from"))
            for target in _metadata_ids(metadata, "source_document_ids") + _metadata_ids(metadata, "source_document_id"):
                steps.append(ProvenanceStepV1(from_ref=_ref(node_id), to_ref=_ref(target), relation="has_source_evidence"))
        for edge in edges:
            edge_id = str(getattr(edge, "id", "") or "")
            metadata = _metadata(edge)
            if edge_id:
                records.append(
                    ProvenanceRecordV1(
                        reference=ProvenanceReferenceV1(kind="graph_edge", id=edge_id, raw_ref=edge_id),
                        label=str(getattr(edge, "label", "") or edge_id),
                        metadata=metadata,
                        lifecycle=_lifecycle(metadata),
                    )
                )
            relation = str(getattr(edge, "relation", "") or getattr(edge, "label", "") or "").strip().lower()
            if relation not in ALLOWED_LINEAGE_RELATIONS:
                continue
            sources = [str(value) for value in getattr(edge, "source_ids", ()) or () if str(value)]
            targets = [str(value) for value in getattr(edge, "target_ids", ()) or () if str(value)]
            for source in sources:
                for target in targets:
                    steps.append(ProvenanceStepV1(from_ref=_ref(source), to_ref=_ref(target), relation=relation))
        return cls(
            records=records,
            steps=steps,
            documents=list(documents),
            redaction_events=list(redaction_events),
        )


class ProvenanceIncompleteError(ValueError):
    def __init__(self, view: ProvenanceViewV1) -> None:
        super().__init__("provenance is incomplete for a strict external export")
        self.view = view


def _ref(value: str) -> ProvenanceReferenceV1:
    return parse_provenance_reference(value)


def _metadata(value: object) -> dict[str, JsonValue]:
    raw = getattr(value, "metadata", {}) or {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def _metadata_ids(metadata: Mapping[str, JsonValue], key: str) -> list[str]:
    value = metadata.get(key)
    if isinstance(value, str) and value:
        return [value]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [str(item) for item in value if str(item)]
    return []


def _lifecycle(metadata: Mapping[str, JsonValue]) -> LifecycleKind:
    value = str(metadata.get("lifecycle_status") or "active").lower()
    return cast(LifecycleKind, value if value in {"active", "redirected", "tombstoned", "missing", "unknown"} else "unknown")


def parse_provenance_reference(value: str, *, kind: ReferenceKind | None = None) -> ProvenanceReferenceV1:
    text = str(value or "")
    if not text or text in {"N/A", "UNKNOWN"} or any(char.isspace() for char in text):
        return ProvenanceReferenceV1(kind="opaque", id=text or "N/A", raw_ref=text)
    if text.startswith("node_id://"):
        return ProvenanceReferenceV1(kind="opaque", id=text, raw_ref=text)
    if text.startswith("node-id://"):
        parts = urlsplit(text)
        path_parts = [part for part in parts.path.split("/") if part]
        if parts.netloc and len(path_parts) >= 3 and path_parts[-2] == "node":
            return ProvenanceReferenceV1(
                kind="graph_node",
                id=path_parts[-1],
                workspace_id=parts.netloc,
                graph_space=path_parts[0],
                raw_ref=text,
            )
        return ProvenanceReferenceV1(kind="opaque", id=text, raw_ref=text)
    if text.startswith("document_collection/"):
        return ProvenanceReferenceV1(kind="collection", id=text.removeprefix("document_collection/"), raw_ref=text)
    if text.startswith("document/"):
        return ProvenanceReferenceV1(kind="document", id=text.removeprefix("document/"), raw_ref=text)
    if text.startswith("conversation/"):
        remainder = text.removeprefix("conversation/")
        document_id, separator, fragment = remainder.partition("#")
        return ProvenanceReferenceV1(
            kind="document",
            id=document_id,
            graph_space="conversation",
            fragment=fragment if separator else None,
            raw_ref=text,
        )
    if text.startswith("workflow/"):
        return ProvenanceReferenceV1(
            kind="document",
            id=text.removeprefix("workflow/"),
            graph_space="workflow",
            raw_ref=text,
        )
    if text.startswith("doc://"):
        parsed = urlsplit(text)
        fragment = parsed.fragment or None
        if fragment in {"UNKNOWN", "synthetic"}:
            return ProvenanceReferenceV1(kind="opaque", id=text, raw_ref=text)
        document_id = f"{parsed.netloc}{parsed.path}" if parsed.netloc else parsed.path.lstrip("/")
        return ProvenanceReferenceV1(
            kind="document",
            id=document_id,
            source_cluster_id=fragment,
            fragment=fragment,
            raw_ref=text,
        )
    parsed = urlsplit(text)
    if parsed.scheme:
        return ProvenanceReferenceV1(
            kind="external_resource",
            id=text,
            fragment=parsed.fragment or None,
            raw_ref=text,
        )
    return ProvenanceReferenceV1(kind=kind or "graph_node", id=text, raw_ref=text)


def parser_pointer_reference(
    pointer: object,
    *,
    document_id: str,
    workspace_id: str | None = None,
    source_revision_id: str | None = None,
    revision_document_id: str | None = None,
    source_digest: str | None = None,
    end_inclusive: bool = True,
) -> ProvenanceReferenceV1:
    def field(name: str) -> object:
        return pointer.get(name) if isinstance(pointer, Mapping) else getattr(pointer, name, None)

    cluster = str(field("source_cluster_id") or "")
    start = int(cast(int, field("start_char")))
    original_end = int(cast(int, field("end_char")))
    end = original_end + 1 if end_inclusive else original_end
    excerpt_value = field("verbatim_text") if field("verbatim_text") is not None else field("excerpt")
    return ProvenanceReferenceV1(
        kind="document",
        id=document_id,
        workspace_id=workspace_id,
        source_revision_id=source_revision_id,
        revision_document_id=revision_document_id,
        source_digest=source_digest,
        source_cluster_id=cluster,
        fragment=cluster,
        locator=CharacterSpanLocatorV1(
            start_char=start,
            end_char=end,
            source_cluster_id=cluster,
            excerpt=str(excerpt_value) if excerpt_value is not None else None,
        ),
        raw_ref=f"doc://{document_id}#{cluster}",
    )


class ProvenanceResolver:
    def __init__(self, snapshot: ProvenanceSnapshot, *, max_depth: int = 8, max_steps: int = 64, policy_version: str = "1") -> None:
        self.snapshot = snapshot
        self.max_depth = max(0, max_depth)
        self.max_steps = max(1, max_steps)
        self.policy_version = policy_version
        self._records = {record.reference.identity_key(): record for record in snapshot.records}
        self._documents = {document.reference.identity_key(): document for document in snapshot.documents}
        self._redactions = {event.target.identity_key(): event for event in snapshot.redaction_events}
        self._steps: dict[str, list[ProvenanceStepV1]] = {}
        for step in snapshot.steps:
            if step.relation in ALLOWED_LINEAGE_RELATIONS:
                self._steps.setdefault(step.from_ref.identity_key(), []).append(step)
        for steps in self._steps.values():
            steps.sort(key=lambda step: (step.relation, step.to_ref.id, step.to_ref.identity_key(include_locator=True)))

    def resolve(
        self,
        root: str | ProvenanceReferenceV1,
        *,
        principal: ProvenancePrincipal,
        view: ViewKind = "internal",
        require_complete: bool = False,
    ) -> ProvenanceViewV1:
        reference = parse_provenance_reference(root) if isinstance(root, str) else root
        items: list[ProvenanceItemV1] = []
        state = {"truncated": False, "step_count": 0, "redactions": 0}
        seen = {reference.identity_key()}
        self._append_item(reference, principal=principal, view=view, path=[], direct=True, is_root=True, items=items, state=state)
        if items[0].status == "resolved":
            self._walk(reference, principal=principal, view=view, path=[], seen=seen, items=items, state=state)
        visible = sum(1 for item in items if not item.is_root and item.status == "resolved")
        redacted = sum(1 for item in items if not item.is_root and item.status == "redacted")
        unresolved = sum(1 for item in items if not item.is_root and item.status in {"unresolved", "not_locatable", "cycle", "cross_workspace", "truncated"})
        complete = not state["truncated"] and redacted == 0 and unresolved == 0 and items[0].status == "resolved"
        projected_root = reference
        if view == "external":
            projected_root = items[0].reference or ProvenanceReferenceV1(kind="opaque", id="redacted")
        result = ProvenanceViewV1(
            view=view,
            root=projected_root,
            items=items,
            visible_source_count=visible,
            redacted_source_count=redacted,
            unresolved_source_count=unresolved,
            truncated=state["truncated"],
            complete=complete,
            policy_version=self.policy_version,
            view_digest="",
        )
        digest_payload = {
            "view": result.model_dump(mode="json"),
            "principal": principal.model_dump(mode="json"),
        }
        digest = hashlib.sha256(json.dumps(digest_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()
        result = result.model_copy(update={"view_digest": digest})
        if require_complete and not complete:
            raise ProvenanceIncompleteError(result)
        return result

    def _walk(
        self,
        source: ProvenanceReferenceV1,
        *,
        principal: ProvenancePrincipal,
        view: ViewKind,
        path: list[ProvenanceStepV1],
        seen: set[str],
        items: list[ProvenanceItemV1],
        state: dict[str, int | bool],
    ) -> None:
        depth = len(path)
        if depth >= self.max_depth:
            if self._steps.get(source.identity_key()):
                state["truncated"] = True
            return
        for step in self._steps.get(source.identity_key(), []):
            if int(state["step_count"]) >= self.max_steps:
                state["truncated"] = True
                return
            target = step.to_ref
            direct = depth == 0
            projected_step = step.model_copy(update={"direct": direct})
            next_path = [*path, projected_step]
            target_key = target.identity_key()
            if target_key in seen:
                items.append(self._item(target, principal=principal, view=view, path=next_path, direct=direct, forced_status="cycle", state=state))
                continue
            if any(item.reference and item.reference.identity_key(include_locator=True) == target.identity_key(include_locator=True) for item in items):
                continue
            state["step_count"] = int(state["step_count"]) + 1
            item = self._append_item(target, principal=principal, view=view, path=next_path, direct=direct, is_root=False, items=items, state=state)
            if item.status == "resolved":
                self._walk(target, principal=principal, view=view, path=next_path, seen={*seen, target_key}, items=items, state=state)

    def _append_item(
        self,
        reference: ProvenanceReferenceV1,
        *,
        principal: ProvenancePrincipal,
        view: ViewKind,
        path: list[ProvenanceStepV1],
        direct: bool,
        is_root: bool,
        items: list[ProvenanceItemV1],
        state: dict[str, int | bool],
    ) -> ProvenanceItemV1:
        item = self._item(reference, principal=principal, view=view, path=path, direct=direct, is_root=is_root, forced_status=None, state=state)
        items.append(item)
        return item

    def _item(
        self,
        reference: ProvenanceReferenceV1,
        *,
        principal: ProvenancePrincipal,
        view: ViewKind,
        path: list[ProvenanceStepV1],
        direct: bool,
        is_root: bool = False,
        forced_status: ResolutionStatus | None,
        state: dict[str, int | bool],
    ) -> ProvenanceItemV1:
        record = self._records.get(reference.identity_key())
        if record is not None and not self._visible(record, principal):
            state["redactions"] = int(state["redactions"]) + 1
            event = self._redactions.get(reference.identity_key())
            token = event.event_id if event is not None else f"redacted-{state['redactions']}"
            return ProvenanceItemV1(status="redacted", redaction_token=token, direct=direct, is_root=is_root)
        if forced_status == "cycle":
            return ProvenanceItemV1(reference=reference if view == "internal" else reference.external_copy(), path=path, status="cycle", direct=direct, is_root=is_root)
        if reference.kind == "opaque":
            return ProvenanceItemV1(reference=reference if view == "internal" else None, path=path, status="not_locatable", direct=direct, is_root=is_root)
        if reference.workspace_id and self._records:
            workspaces = {record.reference.workspace_id for record in self.snapshot.records}
            if reference.workspace_id not in workspaces:
                return ProvenanceItemV1(reference=reference if view == "internal" else None, path=path, status="cross_workspace", direct=direct, is_root=is_root)
        if record is None and reference.kind in {"graph_node", "graph_edge"}:
            return ProvenanceItemV1(reference=reference if view == "internal" else None, path=path, status="unresolved", lifecycle="missing", resolution_detail="reference_missing", direct=direct, is_root=is_root)
        locator_status, detail, projected_reference = self._validate_locator(reference)
        if locator_status is not None:
            return ProvenanceItemV1(reference=projected_reference if view == "internal" else projected_reference.external_copy(), path=path, status=locator_status, resolution_detail=detail, direct=direct, is_root=is_root)
        lifecycle = record.lifecycle if record is not None else "unknown"
        if view == "internal":
            return ProvenanceItemV1(reference=projected_reference, path=path, lifecycle=lifecycle, safe_label=record.label if record else None, direct=direct, is_root=is_root)
        return ProvenanceItemV1(
            reference=projected_reference.external_copy(),
            lifecycle=lifecycle,
            safe_label=record.label if record else None,
            public_uri=projected_reference.public_uri(),
            direct=direct,
            is_root=is_root,
        )

    def _visible(self, record: ProvenanceRecordV1, principal: ProvenancePrincipal) -> bool:
        metadata = record.metadata
        if metadata.get("owner_id") and metadata.get("owner_id") == principal.principal_id:
            return True
        if metadata.get("projection_visible") is True:
            return True
        visibility = str(metadata.get("visibility") or metadata.get("acl_mode") or "").lower()
        if visibility in {"public", "projection"}:
            return True
        if visibility == "scope":
            return bool(principal.security_scope) and principal.security_scope == metadata.get("security_scope")
        if visibility == "shared":
            return principal.principal_id in set(_metadata_ids(metadata, "shared_with_principals"))
        if visibility == "group":
            return bool(set(principal.groups) & set(_metadata_ids(metadata, "shared_with_groups")))
        return False

    def _validate_locator(self, reference: ProvenanceReferenceV1) -> tuple[ResolutionStatus | None, str | None, ProvenanceReferenceV1]:
        locator = reference.locator
        if not isinstance(locator, CharacterSpanLocatorV1):
            return None, None, reference
        document = self._documents.get(reference.identity_key())
        if document is None:
            detail = "source_revision_missing" if reference.source_revision_id else "source_document_missing"
            return "unresolved", detail, reference
        if reference.revision_document_id and document.reference.revision_document_id != reference.revision_document_id:
            return "unresolved", "source_revision_mismatch", reference
        if reference.source_cluster_id and document.reference.source_cluster_id != reference.source_cluster_id:
            return "unresolved", "source_cluster_mismatch", reference
        if reference.source_digest:
            actual = hashlib.sha256(document.text.encode("utf-8")).hexdigest()
            if actual != reference.source_digest:
                return "unresolved", "source_digest_mismatch", reference
        if locator.end_char > len(document.text):
            return "unresolved", "invalid_span", reference
        expected = document.text[locator.start_char:locator.end_char]
        if locator.excerpt is not None and locator.excerpt != expected:
            return "unresolved", "excerpt_mismatch", reference
        projected = reference.model_copy(update={"locator": locator.model_copy(update={"excerpt": expected})})
        return None, None, projected


__all__ = [
    "ALLOWED_LINEAGE_RELATIONS",
    "CharacterSpanLocatorV1",
    "DEFAULT_EXTERNAL_POLICY",
    "OpaqueLocatorV1",
    "PageRegionLocatorV1",
    "ProvenanceDocumentV1",
    "ProvenanceIncompleteError",
    "ProvenanceItemV1",
    "ProvenanceLocatorV1",
    "ProvenancePrincipal",
    "ProvenanceRecordV1",
    "ProvenanceReferenceV1",
    "ProvenanceResolver",
    "ProvenanceSnapshot",
    "ProvenanceStepV1",
    "ProvenanceViewV1",
    "RedactionEventV1",
    "StructuralPathLocatorV1",
    "TemporalIntervalLocatorV1",
    "parse_provenance_reference",
    "parser_pointer_reference",
]

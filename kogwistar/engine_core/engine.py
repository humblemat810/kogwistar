from __future__ import annotations

import contextvars
import hashlib
import pathlib
import threading
import time
import uuid
from collections.abc import Awaitable, Sequence
from contextlib import (
    AbstractContextManager,
    AbstractAsyncContextManager,
    asynccontextmanager,
    contextmanager,
)
from types import TracebackType
from typing import Protocol, cast

from ..acl.graph import (
    ACLDecision,
    ACLGrain,
    ACLNodeReadDecision,
    ACLRecord,
    ACLUsageDecision,
)
from ..acl.graph import ACLGraph
from ..graph_kinds import normalize_graph_kind
from ..json_types import JsonObject
from ..implementation_selection import (
    capture_implementation_selection,
    implementation_selection_scope,
    transaction_authority_for_selection,
    transaction_authority_scope,
)
from ..utils.log import bind_log_context
from ..workers.index_job_worker import IndexJobWorker
from .acl_protocol import require_acl_protocols
from .async_compat import run_awaitable_blocking, run_sync_or_awaitable
from .backend_payloads import (
    decode_backend_ids_response as _decode_backend_ids_response,
    edge_doc_and_meta as _edge_doc_and_meta,
    node_doc_and_meta as _node_doc_and_meta,
    strip_none as _strip_none,
)
from .chroma_backend import ChromaBackend, ChromaClient, ChromaStorageInspector
from .embedding_profile import (
    EmbeddingProfile,
    EmbeddingProfileRegistry,
    EmbeddingStorageInspector,
)
from .indexing import IndexingSubsystem
from .jobs import JobQueueSubsystem
from .lifecycle_projection import (
    backend_update_record_lifecycle as _backend_update_record_lifecycle,
)
from .recovery import RecoverySubsystem
from .rust_meta_sqlite import build_sqlite_meta_store
from .search_index.service import SearchIndexService
from .service_health import ServiceHealthRegistry
from .storage_backend import (
    AsyncUnitOfWork,
    AtomicMutationCapability,
    NoopUnitOfWork,
    StorageBackend,
    UnitOfWork,
    projection_capability_backend,
    get_async_two_stage_projection_adapter,
    get_atomic_mutation_capability,
    get_two_stage_projection_adapter,
    get_two_stage_projection_capability,
)
from .subsystems import (
    ACLAwareReadSubsystem,
    ACLAwareWriteSubsystem,
    ACLSubsystem,
    AdjudicateSubsystem,
    EmbedSubsystem,
    ExtractSubsystem,
    IngestSubsystem,
    PersistSubsystem,
    ReadSubsystem,
    RollbackSubsystem,
    WriteSubsystem,
)
from .subsystems.rollback import (
    PrunedNodeEdgesResult,
    RollbackDocumentExtractionResult,
    RollbackDocumentResult,
    RollbackManyDocumentsResult,
)
from .types import (
    AddPageResult,
    EdgePreAddHook,
    EngineType,
    ExtractionSchemaMode,
    GraphEntityKind,
    IngestTextResult,
    NodePreAddHook,
    OffsetMismatchPolicy,
    OffsetRepairScorer,
    PersistedDocumentGraphResult,
    PersistedGraphResult,
    ResolvedExtractionSchemaMode,
    ToposortIngestResult,
    ToolCallIdFactory,
)


class CollectionLock(Protocol):
    """Lock behavior required by engine collection-lock consumers."""

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool: ...

    def release(self) -> None: ...

    def __enter__(self) -> object: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> object: ...


class AsyncEntityEventAppender(Protocol):
    """Optional metadata capability for appending events on an async UoW."""

    def append_entity_event_async(
        self,
        *,
        namespace: str,
        event_id: str,
        entity_kind: str,
        entity_id: str,
        op: str,
        payload_json: str,
    ) -> Awaitable[int]: ...


class AsyncTransactionOwner(Protocol):
    """Optional metadata capability for serialized async transactions."""

    def async_transaction(self) -> AbstractAsyncContextManager[object]: ...


class SyncTransactionOwner(Protocol):
    """Metadata transaction capability used by Rust-authority sync UoWs."""

    def transaction(self) -> AbstractContextManager[object]: ...
from .utils import AliasBook
from .utils.aliasing import AliasBookStore
from .vector_search import VectorSearchHit


class _BackendCallBridge:
    def __init__(self, backend: StorageBackend) -> None:
        self._backend = backend

    def __getattr__(self, name: str) -> object:
        attr = getattr(self._backend, name)
        if not callable(attr):
            return attr

        def _call(*args: object, **kwargs: object) -> object:
            return run_awaitable_blocking(attr(*args, **kwargs))

        return _call
    # """_summary_

    # sample usage:
    # from kogwistar.strategies import candidate_proposals as CP
    # from kogwistar.strategies import adjudicators as AJ
    # from kogwistar.strategies import merge_policies as MP
    # from kogwistar.strategies import verifiers as VF
    # from kogwistar.engine_core.engine import GraphKnowledgeEngine

    # engine = GraphKnowledgeEngine(
    #     persist_directory="./chroma_db",
    #     candidate_generator=CP.hybrid,         # or CP.by_vector_similarity
    #     adjudicator=AJ.llm_pair,               # or AJ.rule_first_token / AJ.llm_batch in your batch path
    #     merge_policy=MP.prefer_existing_canonical,
    #     verifier=VF.ensemble_default,          # or VF.coverage_only / VF.strict_with_min_span
    # )
    # """
from collections.abc import Mapping
from typing import (
    TYPE_CHECKING,
    Any,
    Concatenate,
    ParamSpec,
    Protocol,
    TypeGuard,
    TypeVar,
    cast,
    runtime_checkable,
)

try:
    from typing import Self, TypeAlias
except ImportError:  # pragma: no cover - py<3.11 compatibility
    from typing import TypeAlias
import json
import math
import os
import warnings
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from datetime import datetime
from functools import wraps
from typing import (
    Literal,
    Protocol,
)

from dotenv import load_dotenv
from pydantic import BaseModel

from kogwistar.cdc.change_bus import ChangeBus, FastAPIChangeSink
from kogwistar.cdc.change_event import ChangeEvent
from kogwistar.cdc.oplog import OplogWriter
from kogwistar.extraction import BaseDocValidator

from ..cdc.change_event import EntityRefModel, Op
from ..graph_query import GraphQuery
from ..integrations.openai_embeddings import build_azure_embedding_fn_from_env
from ..json_types import JsonValue
from ..llm_tasks import (
    DefaultTaskProviderConfig,
    LLMTaskSet,
    build_default_llm_tasks,
    validate_llm_task_set,
)
from ..strategies.types import IAdjudicator, MergeCandidateProposer, MergePolicy, Verifier
from ..typing_interfaces import EmbeddingFunctionLike, ReadLike, WriteLike
from ..utils.cache_backend import Memory
from .models import (
    AdjudicationCandidate,
    AdjudicationQuestionCode,
    AdjudicationTarget,
    AdjudicationVerdict,
    Document,
    Domain,
    Edge,
    GraphExtractionWithIDs,
    Grounding,
    LLMEdge,
    LLMGraphExtraction,
    LLMNode,
    Node,
    PureChromaEdge,
    PureChromaNode,
    PureGraph,
    Span,
)

if TYPE_CHECKING:
    from ..messaging.models import (
        LaneMessageProjectionRepairResult,
        LaneMessageSendResult,
        ProjectedLaneMessageRow,
    )

# Optional: RapidFuzz
try:

    _HAS_RAPIDFUZZ = True
except Exception:
    _HAS_RAPIDFUZZ = False

NodeOrEdge: TypeAlias = Node | Edge
ParsedExtraction: TypeAlias = LLMGraphExtraction | PureGraph | GraphExtractionWithIDs
PersistedGraphObject: TypeAlias = (
    Node | Edge | LLMNode | LLMEdge | PureChromaNode | PureChromaEdge
)
DocumentContext: TypeAlias = tuple[list[JsonObject], list[JsonObject]]
PageText: TypeAlias = tuple[int, str]


class StorageBackendFactory(Protocol):
    """Build the backend bound to one graph engine instance."""

    def __call__(self, engine: GraphKnowledgeEngine, /) -> StorageBackend: ...

if TYPE_CHECKING:
    from .engine_postgres_meta import EnginePostgresMetaStore
    from .engine_sqlite import EngineSQLite
    from .postgres_backend import PgVectorBackend
    from .rust_meta_sqlite import RustEngineSQLite
    from .rust_postgres_session import RustEnginePostgresMetaStore

    T = TypeVar("T", Node, Edge)
    # TT= TypeVar("TT", Type[Node], Type[Edge])
    TNode = TypeVar("TNode", bound=Node)
    TEdge = TypeVar("TEdge", bound=Edge)



P = ParamSpec("P")
R = TypeVar("R")


class _EngineContextState(Protocol):
    kg_graph_type: str
    engine_id: str | None


SelfT = TypeVar("SelfT", bound=_EngineContextState)


def cached(
    memory: Memory,
    fn: Callable[P, R],
    **options: object,
) -> Callable[P, R]:
    """Apply the configured cache while preserving the callable signature."""

    return cast(Callable[P, R], memory.cache(fn, **options))


def _optional_dependency_error(*, extra: str, detail: str) -> RuntimeError:
    return RuntimeError(
        f"{detail}. Install optional dependency group '{extra}' with: pip install 'kogwistar[{extra}]'"
    )


def _import_chroma_client() -> tuple[
    Callable[..., ChromaClient], Callable[..., object]
]:
    try:
        from chromadb import Client  # type: ignore
        from chromadb.config import Settings  # type: ignore
    except Exception as e:  # pragma: no cover - import errors depend on env
        raise _optional_dependency_error(
            extra="chroma",
            detail="Chroma backend requires the 'chromadb' package",
        ) from e
    return cast(Callable[..., ChromaClient], Client), cast(
        Callable[..., object], Settings
    )


@runtime_checkable
class _AsyncPostgresBackend(StorageBackend, Protocol):
    _is_async_engine: bool
    engine: object
    schema: str


@runtime_checkable
class _AsyncBackendMarker(Protocol):
    is_async_backend: bool


@runtime_checkable
class _BackendTarget(Protocol):
    """Optional wrapper contract for backends that expose their delegate."""

    _target: object


def _is_async_postgres_backend(
    backend: StorageBackend,
) -> TypeGuard[_AsyncPostgresBackend]:
    # Do not use the full runtime Protocol check here.  PgVectorBackend is a
    # deliberately broad adapter and does not need to implement every
    # StorageBackend method just to identify its SQLAlchemy engine mode.  The
    # explicit marker plus the two fields consumed by the async UoW are the
    # stable authority contract.
    return bool(getattr(backend, "_is_async_engine", False)) and all(
        hasattr(backend, name) for name in ("engine", "schema")
    )


def _is_async_storage_backend(backend: StorageBackend) -> bool:
    return _is_async_postgres_backend(backend) or (
        isinstance(backend, _AsyncBackendMarker) and backend.is_async_backend
    )


def _is_pgvector_backend_instance(backend: object) -> bool:
    try:
        from .postgres_backend import PgVectorBackend  # type: ignore
    except Exception:
        return False
    target = backend._target if isinstance(backend, _BackendTarget) else backend
    return isinstance(target, PgVectorBackend)


def _build_postgres_uow_if_needed(backend: StorageBackend) -> UnitOfWork:
    if not _is_pgvector_backend_instance(backend):
        return NoopUnitOfWork()
    if _is_async_postgres_backend(backend):
        # Engine.uow() is a synchronous compatibility surface. Async callers
        # use the separate async UOW installed by GraphKnowledgeEngine.
        return NoopUnitOfWork()
    try:
        from kogwistar.engine_core.postgres_backend import (
            PgVectorBackend,
            PostgresUnitOfWork,
        )  # type: ignore
    except Exception as e:  # pragma: no cover - import errors depend on env
        raise _optional_dependency_error(
            extra="pgvector",
            detail="PgVector backend requires optional PostgreSQL dependencies",
        ) from e
    pg_backend = cast(PgVectorBackend, backend)
    from sqlalchemy.engine import Engine

    if not isinstance(pg_backend.engine, Engine):
        raise TypeError("synchronous PostgreSQL UoW requires a SQLAlchemy Engine")
    return PostgresUnitOfWork(engine=pg_backend.engine)


ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def uuid_to_base62(u: str) -> str:
    n = int(u.replace("-", ""), 16)
    if n == 0:
        return "0"
    out = []
    while n:
        n, r = divmod(n, 62)
        out.append(ALPHABET[r])
    return "".join(reversed(out))


def base62_to_uuid(s: str) -> str:
    n = 0
    for ch in s:
        n = n * 62 + ALPHABET.index(ch)
    hex128 = f"{n:032x}"
    return f"{hex128[0:8]}-{hex128[8:12]}-{hex128[12:16]}-{hex128[16:20]}-{hex128[20:]}"


# strategy toggle
# "session_alias" -> N#/E# with session-stable AliasBook (+ delta legend)
# "base62"        -> N~<22ch> / E~<22ch> (no legend, fully deterministic)
ID_STRATEGY = "session_alias"  # or "base62"
_DOC_ALIAS = "::DOC::"  # short, token-friendly

try:
    from chromadb.api.types import EmbeddingFunction, Embeddings  # type: ignore
except Exception:

    class EmbeddingFunction:  # pragma: no cover - only used when chromadb is absent
        @staticmethod
        def name() -> str:
            return "default"

    Embeddings = list[list[float]]  # type: ignore

# ---------------------------------------------------------------------------
# Embedding providers — now in embedding_factory.py
# ---------------------------------------------------------------------------
from kogwistar.engine_core.embedding_factory import (
    get_embedding_function,  # backwards compat alias → OllamaEmbeddingFunction
)


class _ChromaInputEmbeddingAdapter:
    """Translate Chroma's required ``input`` callback to Kogwistar's embedder API."""

    def __init__(self, delegate: EmbeddingFunctionLike) -> None:
        self._delegate = delegate

    def name(self) -> str:
        delegate_name = getattr(self._delegate, "name", None)
        if callable(delegate_name):
            resolved_name = delegate_name()
            if isinstance(resolved_name, str):
                return resolved_name
        if isinstance(delegate_name, str):
            return delegate_name
        return type(self._delegate).__name__

    def __call__(self, input: Sequence[str]) -> list[list[float]]:
        return self._delegate(list(input))


def engine_context(
    fn: Callable[Concatenate[SelfT, P], R],
) -> Callable[Concatenate[SelfT, P], R]:
    """
    Decorator for engine boundary methods.
    Automatically binds engine_type and common engine attributes.
    Assumes `self` has:
        - self.engine_id (optional)
    And that method may accept:
        - conversation_id / conv_id
        - workflow_run_id / run_id
        - step_id
    """

    @wraps(fn)
    def wrapper(
        self: SelfT, *args: P.args, **kwargs: P.kwargs
    ) -> R:
        ctx_kwargs = {
            "engine_type": self.kg_graph_type,
            "engine_id": self.engine_id,
            "workflow_run_id": kwargs.get("workflow_run_id") or kwargs.get("run_id"),
            "step_id": kwargs.get("step_id"),
            "conversation_id": kwargs.get("conv_id"),
        }

        # Graph boundary methods must use the engine's construction-time
        # authority snapshot, not selectors that may have changed in the
        # surrounding process after construction.
        snapshot = getattr(self, "_implementation_selection_snapshot", None)
        with implementation_selection_scope(snapshot):
            with bind_log_context(**ctx_kwargs):
                return fn(self, *args, **kwargs)

    return wrapper


class _NamespacedEngineProxy:
    """Copy-on-Write namespace view over a ``GraphKnowledgeEngine``."""

    def __init__(self, real_engine: GraphKnowledgeEngine, namespace: str) -> None:
        object.__setattr__(self, "_real", real_engine)
        object.__setattr__(self, "_ns", namespace)

    def __getattribute__(self, name: str) -> object:
        if name in ("_real", "_ns"):
            return object.__getattribute__(self, name)
        if name == "namespace":
            return object.__getattribute__(self, "_ns")
        return getattr(object.__getattribute__(self, "_real"), name)

    def __setattr__(self, name: str, value: object) -> None:
        if name == "namespace":
            object.__setattr__(self, "_ns", value)
        elif name in ("_real", "_ns"):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_real"), name, value)


_ENGINE_NS_LOCKS: dict[int, threading.RLock] = {}
_ENGINE_NS_LOCKS_META = threading.Lock()


def _get_engine_ns_lock(engine: GraphKnowledgeEngine) -> threading.RLock:
    eid = id(engine)
    with _ENGINE_NS_LOCKS_META:
        if eid not in _ENGINE_NS_LOCKS:
            _ENGINE_NS_LOCKS[eid] = threading.RLock()
        return _ENGINE_NS_LOCKS[eid]


_SUBSYSTEMS_WITH_E = (
    "read",
    "write",
    "extract",
    "persist",
    "rollback",
    "adjudicate",
    "ingest",
    "embed",
    "lifecycle",
)


@contextmanager
def scoped_namespace(engine: GraphKnowledgeEngine, namespace: str) -> Iterator[None]:
    """Temporarily scope a graph engine to a namespace without mutating it."""
    proxy = _NamespacedEngineProxy(engine, namespace)
    lock = _get_engine_ns_lock(engine)
    with lock:
        # Capture bindings only after acquiring the lock so a waiting scope
        # cannot save and later restore another scope's temporary proxy.
        rebindings: list[tuple[object, str, object]] = []
        for sub_name in _SUBSYSTEMS_WITH_E:
            sub = getattr(engine, sub_name, None)
            if sub is not None and hasattr(sub, "_e"):
                rebindings.append((sub, "_e", sub._e))

        indexing = getattr(engine, "indexing", None)
        if indexing is not None and hasattr(indexing, "engine"):
            rebindings.append((indexing, "engine", indexing.engine))

        for obj, attr, _ in rebindings:
            setattr(obj, attr, proxy)
        try:
            yield
        finally:
            for obj, attr, old_val in rebindings:
                setattr(obj, attr, old_val)


def effective_namespace(engine: GraphKnowledgeEngine) -> str:
    """Return the namespace ``engine``'s write subsystem will stamp.

    ``scoped_namespace`` rebinds every subsystem's ``_e`` to a
    ``_NamespacedEngineProxy`` instead of mutating the engine, so
    ``engine.namespace`` keeps reporting the base namespace even while the
    subsystems write under a scoped one. ``WriteSubsystem`` persists
    ``_e.namespace`` onto every projection row, which makes that binding the
    authoritative namespace for a caller that has to name where it writes.

    Outside any scope the write subsystem's ``_e`` is the engine itself, so
    this returns ``engine.namespace`` unchanged.
    """

    write = getattr(engine, "write", None)
    candidate = getattr(getattr(write, "_e", None), "namespace", None)
    if isinstance(candidate, str) and candidate:
        return candidate
    return str(getattr(engine, "namespace", "default") or "default")


class GraphKnowledgeEngine:
    """
    The **Base Abstraction** for the knowledge graph/graph database.

    This engine manages the lifecycle of **provenance-heavy primitives** (`Node`, `Edge`).
    Unlike typical graph databases, every primitive here carries rich metadata about its origin
    (source document, span, verification status).

    ### Architectural Pattern: Facade & Subsystems
    This class acts as a **Facade** that orchestrates complex operations by delegating to specialized
    subsystems (e.g., `read`, `write`, `extract`, `persist`). This prevents the core engine from
    becoming a monolithic "God Object" while providing a single, stable entry point for users.
    As functionality matures, logic is moved from this facade into dedicated modules within
    the `subsystems/` directory.

    Key responsibilities:
    - Persisting nodes and edges with full provenance.
    - Managing extensions like chat/workflow node variants.
    - Providing low-level to high-level APIs for extraction, storage, and adjudication.
    - Orchestrating cross-backend consistency (metadata store + vector storage).

    Methods are generally arranged from low-level generic helpers to task-specific calls.
    High-level orchestration for extracting, storing, and adjudicating knowledge graph data.
    """

    @property
    def metadata(
        self,
    ) -> "EngineSQLite | EnginePostgresMetaStore | RustEngineSQLite | RustEnginePostgresMetaStore":
        """Return the engine's metadata store under its backend-neutral name.

        ``meta_sqlite`` is retained as a compatibility alias because existing
        adapters and callers use it, even when the store is PostgreSQL, in-memory,
        or a Rust-backed implementation.
        """
        return self._metadata

    @metadata.setter
    def metadata(
        self,
        value: "EngineSQLite | EnginePostgresMetaStore | RustEngineSQLite | RustEnginePostgresMetaStore",
    ) -> None:
        self._metadata = value

    @property
    def meta_sqlite(
        self,
    ) -> "EngineSQLite | EnginePostgresMetaStore | RustEngineSQLite | RustEnginePostgresMetaStore":
        """Deprecated compatibility alias for :attr:`metadata`."""
        return self.metadata

    @meta_sqlite.setter
    def meta_sqlite(
        self,
        value: "EngineSQLite | EnginePostgresMetaStore | RustEngineSQLite | RustEnginePostgresMetaStore",
    ) -> None:
        self.metadata = value

    # --------------------
    # Puhlic Interface
    # --------------------
    def _filter_items_by_resolve_mode(
        self, items: list[T], resolve_mode: str
    ) -> list[T]:
        return self.lifecycle.filter_items(items, resolve_mode)

    def _resolve_redirect_chain(
        self,
        *,
        initial_items: list[T],
        fetch_by_ids: Callable[[Sequence[str]], list[T]],
        resolve_mode: Literal["active_only", "redirect", "include_tombstones"],
    ) -> list[T]:
        return self.lifecycle.resolve_redirect_chain(
            initial_items=initial_items,
            fetch_by_ids=fetch_by_ids,
            resolve_mode=resolve_mode,
        )

    def tombstone_node(self, node_id: str, **kw: JsonValue) -> bool:
        return self.lifecycle.tombstone_node(node_id, **kw)

    def redirect_node(self, from_id: str, to_id: str, **kw: JsonValue) -> bool:
        return self.lifecycle.redirect_node(from_id, to_id, **kw)

    @engine_context
    def tombstone_edge(self, edge_id: str, **kw: JsonValue) -> bool:
        return self.lifecycle.tombstone_edge(edge_id, **kw)

    def redirect_edge(self, from_id: str, to_id: str, **kw: JsonValue) -> bool:
        return self.lifecycle.redirect_edge(from_id, to_id, **kw)

    def node_ids_by_doc(self, doc_id: str) -> list[str]:

        return self._nodes_by_doc(doc_id)

    def edge_ids_by_doc(self, doc_id: str) -> list[str]:

        return self._edge_ids_by_doc(doc_id)

    @property
    def embedding_function(self) -> EmbeddingFunctionLike:
        return self._ef

    @embedding_function.setter
    def embedding_function(self, val: EmbeddingFunctionLike) -> None:
        self._ef = val

    def _infer_doc_id_from_ref(self, ref: Span) -> str | None:
        """Best-effort: prefer explicit ref.doc_id; else try to parse document_page_url like 'document/<id>'."""
        did = getattr(ref, "doc_id", None)
        if did:
            return did
        url = getattr(ref, "document_page_url", None) or ""
        # simple heuristic: last path token if present
        try:
            tail = url.strip("/").split("/")[-1]
            return tail or None
        except Exception:
            return None

    def extract_reference_contexts(
        self,
        node_or_id: Node | Edge | str,  # also works if you pass an Edge or edge id
        *,
        window_chars: int = 120,
        max_contexts: int | None = None,
        prefer_label_fallback: bool = True,
    ) -> list[dict[str, Any]]:
        return self.read.extract_reference_contexts(
            node_or_id=node_or_id,
            window_chars=window_chars,
            max_contexts=max_contexts,
            prefer_label_fallback=prefer_label_fallback,
        )

    @engine_context
    def replay_namespace(
        self,
        *,
        namespace: str = "default",
        from_seq: int = 1,
        to_seq: int | None = None,
        apply_indexes: bool = False,
        repair_backend: bool = False,
    ) -> int:
        return self.persist.replay_namespace(
            namespace=namespace,
            from_seq=from_seq,
            to_seq=to_seq,
            apply_indexes=apply_indexes,
            repair_backend=repair_backend,
        )

    @engine_context
    def replay_repair_namespace(
        self,
        *,
        namespace: str = "default",
        from_seq: int = 1,
        to_seq: int | None = None,
        apply_indexes: bool = False,
    ) -> int:
        return self.persist.replay_repair_namespace(
            namespace=namespace,
            from_seq=from_seq,
            to_seq=to_seq,
            apply_indexes=apply_indexes,
        )

    ## get
    @engine_context
    def get_nodes(
        self,
        ids: Sequence[str] | None = None,
        node_type: type[Node] | None = None,
        include: None | list[str] = None,
        where: object = None,
        limit: None | int = 200,
        resolve_mode: Literal[
            "active_only", "redirect", "include_tombstones"
        ] = "active_only",
    ) -> list[Node]:
        return list(self.read.get_nodes(
            ids=ids,
            node_type=node_type,
            include=include,
            where=where,
            limit=limit,
            resolve_mode=resolve_mode,
        ))

    @engine_context
    def query_nodes(
        self,
        *args: object,
        query: str | None = None,
        query_embeddings: list[list[float]] | None = None,
        include: Sequence[str] | None = None,
        node_type: type[TNode] = Node,
        **kwargs: object,
    ) -> list[list[TNode]]:
        selected_include = list(
            include if include is not None else ("documents", "embeddings", "metadatas")
        )
        return cast(
            list[list[TNode]],
            self.read.query_nodes(
                *args,
                query=query,
                query_embeddings=query_embeddings,
                include=selected_include,
                node_type=node_type,
                **kwargs,
            ),
        )

    @engine_context
    def search_nodes_as_of(
        self,
        *,
        query: str | None = None,
        query_embeddings: list[list[float]] | None = None,
        as_of_ts: datetime | str,
        where: dict[str, Any] | None = None,
        n_results: int = 20,
        follow_redirects: bool = True,
        node_type: type[Node] = Node,
        include: list[str] | None = None,
        max_redirect_hops: int = 16,
        similarity_threshold: float | None = None,
        **kwargs: object,
    ) -> list[Node]:
        return list(self.read.search_nodes_as_of(
            query=query,
            query_embeddings=query_embeddings,
            as_of_ts=as_of_ts,
            where=where,
            n_results=n_results,
            follow_redirects=follow_redirects,
            node_type=node_type,
            include=include,
            max_redirect_hops=max_redirect_hops,
            similarity_threshold=similarity_threshold,
            **kwargs,
        ))

    @engine_context
    def search_nodes_as_of_scored(
        self,
        *,
        query: str | None = None,
        query_embeddings: Sequence[float] | Sequence[Sequence[float]] | None = None,
        as_of_ts: datetime | str,
        where: dict[str, JsonValue] | None = None,
        n_results: int = 20,
        follow_redirects: bool = True,
        node_type: type[Node] = Node,
        include: list[str] | None = None,
        max_redirect_hops: int = 16,
        similarity_threshold: float | None = None,
        **kwargs: object,
    ) -> list[VectorSearchHit[Node]]:
        return self.read.search_nodes_as_of_scored(
            query=query,
            query_embeddings=query_embeddings,
            as_of_ts=as_of_ts,
            where=where,
            n_results=n_results,
            follow_redirects=follow_redirects,
            node_type=node_type,
            include=include,
            max_redirect_hops=max_redirect_hops,
            similarity_threshold=similarity_threshold,
            **kwargs,
        )

    @engine_context
    def query_edges(
        self,
        *args: object,
        query: str | None = None,
        query_embeddings: list[list[float]] | None = None,
        include: Sequence[str] | None = None,
        edge_type: type[TEdge] = Edge,
        **kwargs: object,
    ) -> list[list[TEdge]]:
        selected_include = list(
            include if include is not None else ("documents", "embeddings", "metadatas")
        )
        return cast(
            list[list[TEdge]],
            self.read.query_edges(
                *args,
                query=query,
                query_embeddings=query_embeddings,
                include=selected_include,
                edge_type=edge_type,
                **kwargs,
            ),
        )

    def nodes_from_single_or_id_query_result(
        self,
        got: Mapping[str, JsonValue],
        node_type: type[TNode] = Node,
    ) -> list[TNode]:
        return cast(
            list[TNode],
            self.read.nodes_from_single_or_id_query_result(got, node_type=node_type),
        )

    def edges_from_single_or_id_query_result(
        self,
        got: Mapping[str, JsonValue],
        edge_type: type[TEdge] = Edge,
        include: Sequence[str] | None = None,
    ) -> list[TEdge]:
        return cast(
            list[TEdge],
            self.read.edges_from_single_or_id_query_result(
                got,
                edge_type=edge_type,
                include=include,
            ),
        )

    def nodes_from_query_result(
        self,
        gots: Mapping[str, JsonValue],
        node_type: type[TNode] = Node,
    ) -> list[list[TNode]]:
        return cast(
            list[list[TNode]],
            self.read.nodes_from_query_result(gots, node_type=node_type),
        )

    def edges_from_query_result(
        self,
        gots: Mapping[str, JsonValue],
        edge_type: type[TEdge] = Edge,
    ) -> list[list[TEdge]]:
        return cast(
            list[list[TEdge]],
            self.read.edges_from_query_result(gots, edge_type=edge_type),
        )

    def _where_update_from_resolve_mode(
        self, resolve_mode: Literal["active_only", "redirect", "include_tombstones"]
    ) -> dict[str, str]:
        return self.read.where_update_from_resolve_mode(resolve_mode)

    def get_edges(
        self,
        ids: Sequence[str] | None = None,
        edge_type: type[Edge] | None = None,
        where: object = None,
        limit: int | None = 400,
        include: None | list[str] = None,
        resolve_mode: Literal[
            "active_only", "redirect", "include_tombstones"
        ] = "active_only",
    ) -> list[Edge]:
        return list(self.read.get_edges(
            ids=ids,
            edge_type=edge_type,
            where=where,
            limit=limit,
            include=include,
            resolve_mode=resolve_mode,
        ))

    def all_nodes_for_doc(self, doc_id: str) -> list[Node]:
        return self.get_nodes(self._nodes_by_doc(doc_id))

    def all_edges_for_doc(self, doc_id: str) -> list[Edge]:
        return self.get_edges(self._edge_ids_by_doc(doc_id))

    def _delete_edge_ref_rows(self, edge_id: str) -> None:
        return self.write.delete_edge_ref_rows(edge_id)

    def _delete_node_ref_rows(self, node_id: str) -> None:
        return self.write.delete_node_ref_rows(node_id)

    # ----------------------------
    # Phase 1: durable index jobs + reconciler
    # ----------------------------

    _PHASE1_JOIN_INDEX_KINDS = ("node_docs", "node_refs", "edge_refs", "edge_endpoints")

    # ------------------------------------------------------------------
    # Phase 2b: event log foundation
    # ------------------------------------------------------------------

    def _append_event_for_entity(
        self,
        *,
        namespace: str,
        entity_kind: str,
        entity_id: str,
        op: str,
        payload: dict,
        required: bool = False,
    ) -> None:
        """
        Append a domain event to the meta event log.

        Ordinary lifecycle telemetry may retain best-effort behavior. Canonical
        admission passes ``required=True`` so a backend projection cannot become
        visible without its replay authority being durable first. Replay suppresses
        all re-append attempts via ``self._disable_event_log``.
        """
        if self._disable_event_log:
            return
        append = getattr(self.metadata, "append_entity_event", None)
        if append is None:
            if required:
                raise RuntimeError("canonical event store does not support append_entity_event")
            return

        event_id = str(uuid.uuid4())
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        append(
            namespace=namespace,
            event_id=event_id,
            entity_kind=entity_kind,
            entity_id=entity_id,
            op=op,
            payload_json=payload_json,
        )

    async def _append_event_for_entity_async(
        self,
        *,
        namespace: str,
        entity_kind: str,
        entity_id: str,
        op: str,
        payload: dict,
        required: bool = False,
    ) -> None:
        """Append a canonical event through an async-capable metadata store."""
        import asyncio
        import json
        import uuid

        if self._disable_event_log:
            return
        append_async = getattr(self.metadata, "append_entity_event_async", None)
        if not callable(append_async):
            await asyncio.to_thread(
                self._append_event_for_entity,
                namespace=namespace,
                entity_kind=entity_kind,
                entity_id=entity_id,
                op=op,
                payload=payload,
                required=required,
            )
            return
        await cast(AsyncEntityEventAppender, self.metadata).append_entity_event_async(
            namespace=namespace,
            event_id=str(uuid.uuid4()),
            entity_kind=entity_kind,
            entity_id=entity_id,
            op=op,
            payload_json=json.dumps(payload, sort_keys=True, separators=(",", ":")),
        )

    def enqueue_index_job(self, *args: object, **kwargs: object) -> str:
        return self.indexing.enqueue_index_job(*args, **kwargs)

    @engine_context
    def send_lane_message(self, *args: object, **kwargs: object) -> LaneMessageSendResult:
        from kogwistar.messaging import LaneMessagingService

        return LaneMessagingService(self).send_message(*args, **kwargs)

    @engine_context
    def update_lane_message_status(self, *args: object, **kwargs: object) -> None:
        from kogwistar.messaging import LaneMessagingService

        return LaneMessagingService(self).update_message_status(*args, **kwargs)

    @engine_context
    def claim_projected_lane_messages(
        self, *args: object, **kwargs: object
    ) -> list[ProjectedLaneMessageRow]:
        from kogwistar.messaging import LaneMessagingService

        return LaneMessagingService(self).claim_pending(*args, **kwargs)

    @engine_context
    def ack_projected_lane_message(self, *args: object, **kwargs: object) -> None:
        from kogwistar.messaging import LaneMessagingService

        return LaneMessagingService(self).ack(*args, **kwargs)

    @engine_context
    def requeue_projected_lane_message(self, *args: object, **kwargs: object) -> None:
        from kogwistar.messaging import LaneMessagingService

        return LaneMessagingService(self).requeue(*args, **kwargs)

    @engine_context
    def dead_letter_projected_lane_message(self, *args: object, **kwargs: object) -> None:
        from kogwistar.messaging import LaneMessagingService

        return LaneMessagingService(self).dead_letter(*args, **kwargs)

    @engine_context
    def list_projected_lane_messages(
        self, *args: object, **kwargs: object
    ) -> list[ProjectedLaneMessageRow]:
        from kogwistar.messaging import LaneMessagingService

        return LaneMessagingService(self).list_projected(*args, **kwargs)

    @engine_context
    def find_lane_messages(self, *args: object, **kwargs: object) -> list[Node]:
        from kogwistar.messaging import LaneMessagingService

        return LaneMessagingService(self).find_messages(*args, **kwargs)

    @engine_context
    def repair_lane_message_projection(
        self, *args: object, **kwargs: object
    ) -> LaneMessageProjectionRepairResult:
        from kogwistar.messaging import LaneMessagingService

        return LaneMessagingService(self).repair_projection(*args, **kwargs)

    def enqueue_index_jobs_for_node(self, node_id: str, *, op: str) -> None:
        return self.indexing.enqueue_index_jobs_for_node(node_id, op=op)

    def enqueue_index_jobs_for_edge(self, edge_id: str, *, op: str) -> None:
        return self.indexing.enqueue_index_jobs_for_edge(edge_id, op=op)

    def reconcile_indexes(
        self,
        *,
        max_jobs: int = 100,
        lease_seconds: int = 60,
        namespace: str | None = None,
        use_validation_cache: bool | None = None,
    ) -> int:
        return self.indexing.reconcile_indexes(
            max_jobs=max_jobs,
            lease_seconds=lease_seconds,
            namespace=namespace,
            use_validation_cache=use_validation_cache,
        )


    def make_index_job_worker(
        self,
        *,
        max_inflight: int = 1,
        batch_size: int = 50,
        lease_seconds: int = 60,
        max_jobs_per_tick: int = 200,
        namespace: str | None = None,
        repair_scan_interval_s: float = 0.0,
    ) -> IndexJobWorker:
        return self.indexing.make_index_job_worker(
            max_inflight=max_inflight,
            batch_size=batch_size,
            lease_seconds=lease_seconds,
            max_jobs_per_tick=max_jobs_per_tick,
            namespace=namespace,
            repair_scan_interval_s=repair_scan_interval_s,
        )

    # ----------------------------
    # Utilities
    # ----------------------------
    # @staticmethod
    # def _default_ref(doc_id: str, excerpt: Optional[str] = None) -> Span:
    #     return _default_ref(doc_id, excerpt)
    #     pass
    @staticmethod
    def chroma_sanitize_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
        """Drop keys whose values are None. ChromaDB metadata rejects None values."""
        return _strip_none(
            metadata
        )  # {k: v for k, v in metadata.items() if v is not None}

    @staticmethod
    def _strip_none(d: dict[str, JsonValue | None]) -> dict[str, JsonValue]:
        return _strip_none(d)

    @staticmethod
    def _json_or_none(obj: object) -> str | None:
        return json.dumps(obj) if obj is not None else None

    def _exists_node(self, rid: str) -> bool:
        return self.persist.exists_node(rid)

    def _exists_edge(self, rid: str) -> bool:
        return self.persist.exists_edge(rid)

    def _exists_any(self, rid: str) -> bool:
        return self.persist.exists_any(rid)

    def _select_doc_context(
        self, doc_id: str, max_nodes: int = 200, max_edges: int = 400
    ) -> DocumentContext:
        return self.persist.select_doc_context(
            doc_id, max_nodes=max_nodes, max_edges=max_edges
        )

    def _preflight_validate(
        self,
        parsed: LLMGraphExtraction | PureGraph | GraphExtractionWithIDs,
        alias_key: str,
        alias_book: AliasBook | None = None,
    ) -> tuple[set[str], set[str]]:
        return self.persist.preflight_validate(parsed, alias_key, alias_book=alias_book)

    def _assert_endpoints_exist(self, edge: Edge | PureChromaEdge) -> None:
        return self.persist.assert_endpoints_exist(edge)

    def _build_deps(
        self, parsed: ParsedExtraction
    ) -> tuple[list[str], dict[str, str], dict[str, PersistedGraphObject]]:
        return self.persist.build_deps(parsed)

    def ingest_with_toposort(
        self, parsed: ParsedExtraction, *, doc_id: str
    ) -> ToposortIngestResult:
        return self.persist.ingest_with_toposort(parsed, doc_id=doc_id)

    def _resolve_llm_ids(
        self,
        doc_id: str,
        parsed: LLMGraphExtraction | PureGraph | GraphExtractionWithIDs,
        alias_book: AliasBook | None = None,
    ) -> None:
        return self.persist.resolve_llm_ids(doc_id, parsed, alias_book=alias_book)

    def _aliasify_for_prompt(
        self,
        doc_id: str,
        ctx_nodes: list[JsonObject],
        ctx_edges: list[JsonObject],
    ) -> tuple[list[JsonObject], list[JsonObject], str, str]:
        return self.extract.aliasify_for_prompt(doc_id, ctx_nodes, ctx_edges)

    def _resolve_extraction_schema_mode(
        self,
        extraction_schema_mode: ExtractionSchemaMode | None = None,
    ) -> ResolvedExtractionSchemaMode:
        return self.extract.resolve_extraction_schema_mode(extraction_schema_mode)

    def _schema_prompt_rules(self, mode: ResolvedExtractionSchemaMode) -> str:
        return self.extract.schema_prompt_rules(mode)

    def _structured_schema_for_mode(
        self, mode: ResolvedExtractionSchemaMode
    ) -> tuple[type[BaseModel], bool]:
        return self.extract.structured_schema_for_mode(mode)

    def _build_structured_output_for_mode(
        self, mode: ResolvedExtractionSchemaMode
    ) -> tuple[type[BaseModel], bool]:
        # Back-compat shim: structured-output construction moved into llm task providers.
        return self.extract.structured_schema_for_mode(mode)

    @staticmethod
    def _offset_repair_threshold(excerpt_len: int) -> float:
        return ExtractSubsystem._offset_repair_threshold(excerpt_len)

    @staticmethod
    def _clip_offset_excerpt(text: str, *, max_chars: int = 80) -> str:
        return ExtractSubsystem._clip_offset_excerpt(text, max_chars=max_chars)

    @staticmethod
    def _find_all_exact_occurrences(content: str, excerpt: str) -> list[int]:
        return ExtractSubsystem._find_all_exact_occurrences(content, excerpt)

    @staticmethod
    def _coerce_offset_score(raw_score: object) -> float:
        return ExtractSubsystem._coerce_offset_score(raw_score)

    def _default_offset_repair_scorer(self, candidate: str, excerpt: str) -> float:
        return self.extract.default_offset_repair_scorer(candidate, excerpt)

    def _resolve_offset_repair_scorer(
        self,
        override: OffsetRepairScorer | None,
    ) -> OffsetRepairScorer:
        return self.extract.resolve_offset_repair_scorer(override)

    def _iter_lean_spans_for_mode(
        self,
        *,
        mode: ResolvedExtractionSchemaMode,
        payload: dict[str, Any],
    ) -> list[tuple[str, dict[str, Any]]]:
        return self.extract._iter_lean_spans_for_mode(mode=mode, payload=payload)

    def _build_offset_failure_detail(
        self,
        *,
        path: str,
        content: str,
        excerpt: str,
        start_char: int,
        end_char: int,
        exact_hits: int,
        best_fuzzy_score: float | None,
    ) -> str:
        return self.extract._build_offset_failure_detail(
            path=path,
            content=content,
            excerpt=excerpt,
            start_char=start_char,
            end_char=end_char,
            exact_hits=exact_hits,
            best_fuzzy_score=best_fuzzy_score,
        )

    def _find_best_fuzzy_span(
        self,
        *,
        content: str,
        excerpt: str,
        origin_start: int,
        scorer: OffsetRepairScorer,
    ) -> tuple[int, int, float] | None:
        return self.extract._find_best_fuzzy_span(
            content=content,
            excerpt=excerpt,
            origin_start=origin_start,
            scorer=scorer,
        )

    def _repair_lean_offsets_for_mode(
        self,
        *,
        mode: ResolvedExtractionSchemaMode,
        payload: dict[str, Any],
        content: str,
        policy: OffsetMismatchPolicy,
        offset_repair_scorer: OffsetRepairScorer | None,
    ) -> dict[str, Any]:
        return self.extract.repair_lean_offsets_for_mode(
            mode=mode,
            payload=payload,
            content=content,
            policy=policy,
            offset_repair_scorer=offset_repair_scorer,
        )

    def _to_canonical_extraction_for_mode(
        self,
        *,
        mode: ResolvedExtractionSchemaMode,
        parsed: object,
        content: str,
        offset_mismatch_policy: OffsetMismatchPolicy = "exact_fuzzy",
        offset_repair_scorer: OffsetRepairScorer | None = None,
    ) -> LLMGraphExtraction:
        return self.extract.to_canonical_extraction_for_mode(
            mode=mode,
            parsed=parsed,
            content=content,
            offset_mismatch_policy=offset_mismatch_policy,
            offset_repair_scorer=offset_repair_scorer,
        )

    def _extract_graph_with_llm_aliases(
        self,
        content: str,
        alias_nodes_str: str,
        alias_edges_str: str,
        instruction_for_node_edge_contents_parsing_inclusion: None | str = None,
        last_iteration_result: dict[str, Any] | None = None,
        extraction_schema_mode: ExtractionSchemaMode | None = None,
        offset_mismatch_policy: OffsetMismatchPolicy = "exact_fuzzy",
        offset_repair_scorer: OffsetRepairScorer | None = None,
    ) -> tuple[object | None, LLMGraphExtraction | None, str | None]:
        return self.extract.extract_graph_with_llm_aliases(
            content=content,
            alias_nodes_str=alias_nodes_str,
            alias_edges_str=alias_edges_str,
            instruction_for_node_edge_contents_parsing_inclusion=instruction_for_node_edge_contents_parsing_inclusion,
            last_iteration_result=last_iteration_result,
            extraction_schema_mode=extraction_schema_mode,
            offset_mismatch_policy=offset_mismatch_policy,
            offset_repair_scorer=offset_repair_scorer,
        )

    def _de_alias_ids_in_result(
        self, doc_id: str, parsed: LLMGraphExtraction
    ) -> LLMGraphExtraction:
        return self.extract.de_alias_ids_in_result(doc_id, parsed)

    def _alias_book(self, key: str) -> AliasBook:
        return self.alias_books.get(key)

    def _coerce_pages(self, content_or_pages: object) -> list[PageText]:
        return self.extract.coerce_pages(content_or_pages)

    # ----------------------------
    # Init
    # ----------------------------

    def __init__(
        self,
        persist_directory: str | None = None,
        embedding_function: EmbeddingFunctionLike | None = None,
        embedding_cache_path: str | None = None,
        proposer: MergeCandidateProposer | None = None,
        adjudicator: IAdjudicator | None = None,
        merge_policy: MergePolicy | None = None,
        verifier: Verifier | None = None,
        kg_graph_type: EngineType = "knowledge",
        debug_dir: pathlib.Path | None = None,
        backend: str | StorageBackend | None = None,
        backend_factory: StorageBackendFactory | None = None,
        namespace: str = "default",
        extraction_schema_mode: ExtractionSchemaMode = "auto",
        offset_repair_scorer: OffsetRepairScorer | None = None,
        llm_tasks: LLMTaskSet | None = None,
        default_task_provider_config: DefaultTaskProviderConfig | None = None,
        cache_dir: os.PathLike[str] | str | None = None,
        acl_enabled: bool = False,
        acl_cache_enabled: bool = True,
        acl_startup_repair_limit: int = 0,
        persistence_mode: str = "single_stage",
        embedding_profile: EmbeddingProfile | None = None,
        embedding_profile_mode: str = "enforce",
    ) -> None:
        """
        embedding_function: callable(texts: List[str]) -> List[List[float]].
          If None, defaults to SentenceTransformerEmbeddingFunction with model:
          - default_st_model argument, or
          - ENV SENTENCE_TRANSFORMERS_MODEL, or
          - "all-MiniLM-L6-v2".
        """
        if persistence_mode not in {"single_stage", "two_stage"}:
            raise ValueError(
                "persistence_mode must be 'single_stage' or 'two_stage', "
                f"got {persistence_mode!r}"
            )
        if embedding_profile_mode not in {"enforce", "inspect", "adopt"}:
            raise ValueError(
                "embedding_profile_mode must be 'enforce', 'inspect', or 'adopt'"
            )

        load_dotenv()
        self._implementation_selection_snapshot = capture_implementation_selection()
        self.persistence_mode = persistence_mode
        self.embedding_profile = embedding_profile
        self.embedding_profile_mode = embedding_profile_mode
        self.embedding_profile_report: JsonObject | None = None
        self.kg_graph_type = normalize_graph_kind(kg_graph_type)
        self.engine_id: str | None = None
        self.persist_directory = persist_directory
        self.namespace = namespace
        self.acl_enabled = acl_enabled
        self.acl_graph = ACLGraph(cache_enabled=acl_cache_enabled)
        self.extraction_schema_mode: ExtractionSchemaMode = extraction_schema_mode
        self.offset_repair_scorer: OffsetRepairScorer | None = offset_repair_scorer
        self.cache_dir = cache_dir or self.persist_directory
        self.indexing = IndexingSubsystem(self)
        self.jobs = JobQueueSubsystem(self)
        self.recovery = RecoverySubsystem(self)
        self.service_health = ServiceHealthRegistry(self)

        self._uow_ctx_conn: contextvars.ContextVar[object | None] = (
            contextvars.ContextVar("gke_uow_conn", default=None)
        )
        self._uow_ctx_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
            "gke_uow_depth", default=0
        )

        self.changes = ChangeBus()
        if cdc_publish_endpoint := os.environ.get("CDC_PUBLISH_ENDPOINT"):
            self.changes.add_sink(
                FastAPIChangeSink(
                    cdc_publish_endpoint, name=f"{self.kg_graph_type}-fastapi-sink"
                )
            )

        # from .debug_producer import DebugEventProducer
        # self._debug_producer = DebugEventProducer("http://127.0.0.1:8000")
        self._oplog = None
        if debug_dir is not None:
            self._oplog = OplogWriter(debug_dir / "changes.jsonl", fsync=False)
        self.tool_call_id_factory: ToolCallIdFactory | None = None

        self._disable_event_log = False
        self.query = GraphQuery(self)

        self.allow_cross_kind_adjudication = True  # can be set by user
        self.cross_kind_strategy = (
            "reifies"  # "reifies" | "equivalent" (default "reifies")
        )
        # to do- refractor via composition. protocol template in strategies.py, strategies helper in ./strategies/
        # strategies now are function objects
        from ..strategies import (
            Adjudicator,
            DefaultVerifier,
            PreferExistingCanonical,
            VectorProposer,
            VerifierConfig,
        )

        # from .strategies.adjudicators import LLMPairAdjudicatorImpl, LLMBatchAdjudicatorImpl
        self.proposer = proposer or VectorProposer(self)
        self.adjudicator: IAdjudicator = adjudicator or Adjudicator(self)
        self.verifier: Verifier = verifier or DefaultVerifier(
            self, VerifierConfig(use_embeddings=False)
        )
        self.merge_policy = merge_policy or PreferExistingCanonical(self)
        self._metadata: EngineSQLite | EnginePostgresMetaStore | RustEngineSQLite | RustEnginePostgresMetaStore

        self.alias_books = AliasBookStore()
        self.pre_add_node_hooks: list[NodePreAddHook] = []
        self.pre_add_edge_hooks: list[EdgePreAddHook] = []
        self.pre_add_pure_edge_hooks: list[EdgePreAddHook] = []
        self.allow_missing_doc_id_on_endpoint_rows_hooks: list[
            Callable[[Edge], bool]
        ] = []
        ef = embedding_function or get_embedding_function()
        self.embedding_length_limit = 512
        # Third-party embedding functions are runtime-compatible, but their
        # stubs often expose a narrower concrete protocol than our adapter.
        self._ef: EmbeddingFunctionLike = cast(EmbeddingFunctionLike, ef)
        # Keep a 1-string convenience to reuse in cosine checks
        # convenience: single-string embed for verifiers
        def _embed_one(text: str) -> list[float] | None:
            vecs = run_sync_or_awaitable(
                self._ef([text])
            )  # DefaultEmbeddingFunction is callable(texts: List[str]) -> List[List[float]]
            return vecs[0] if vecs else None

        self._embed_one = _embed_one
        embedding_profile_checked = False
        postgres_authority_mode: str | None = None
        if backend_factory is not None:
            if backend is not None:
                raise ValueError("Backend factory and backend can only either be specified")
            self.backend = backend_factory(self)
            if not hasattr(self, "_metadata"):
                self.metadata = build_sqlite_meta_store(
                    pathlib.Path(persist_directory or "./chroma_db"), "meta.sqlite"
                )
            self.metadata.ensure_initialized()
            if self.persistence_mode == "two_stage" and _is_async_storage_backend(
                self.backend
            ):
                from .two_stage_async import (
                    AsyncChromaTwoStageProjectionAdapter,
                    AsyncPostgresTwoStageProjectionAdapter,
                    async_transient_two_stage_capability,
                )

                if self.backend.__class__.__name__ == "AsyncChromaBackend":
                    projection_capability_backend(self.backend).two_stage_projection_capability = (
                        async_transient_two_stage_capability(
                            "async SQLite Stage-1 with async Chroma Stage-2"
                        )
                    )
                    projection_capability_backend(self.backend).async_two_stage_projection_adapter = (
                        AsyncChromaTwoStageProjectionAdapter(self)
                    )
                elif _is_async_postgres_backend(self.backend):
                    projection_capability_backend(self.backend).two_stage_projection_capability = (
                        async_transient_two_stage_capability(
                            "async PostgreSQL transient Stage-1 and pgvector Stage-2"
                        )
                    )
                    projection_capability_backend(self.backend).async_two_stage_projection_adapter = (
                        AsyncPostgresTwoStageProjectionAdapter(self)
                    )
        elif backend is None or (type(backend) is str and backend == "chroma"):
            from kogwistar._rust_bridge import (
                graph_store_implementation_mode,
                postgres_authority_implementation_mode,
            )

            graph_mode = graph_store_implementation_mode()
            if graph_mode != "python":
                raise ValueError(
                    "Chroma graph storage is Python-only; "
                    "KOGWISTAR_IMPL_GRAPH_STORE must be 'python'"
                )
            if postgres_authority_implementation_mode() == "rust":
                raise ValueError(
                    "KOGWISTAR_IMPL_POSTGRES_AUTHORITY=rust requires a PostgreSQL backend"
                )
            # 2) Chroma client + collections; inject embedder on vectorized collections
            ChromaClient, ChromaSettings = _import_chroma_client()
            self.chroma_client = ChromaClient(
                ChromaSettings(
                    is_persistent=True,
                    persist_directory=persist_directory or "./chroma_db",
                    anonymized_telemetry=False,
                )
            )
            self.metadata = build_sqlite_meta_store(
                pathlib.Path(persist_directory or "./chroma_db"), "meta.sqlite"
            )
            self.metadata.ensure_initialized()
            if self.embedding_profile is not None:
                inspector = ChromaStorageInspector(
                    self.chroma_client, persist_directory or "./chroma_db"
                )
                registry = EmbeddingProfileRegistry(self.metadata)
                if self.embedding_profile_mode == "inspect":
                    self.embedding_profile_report = registry.inspect(
                        inspector, configured=self.embedding_profile
                    )
                else:
                    self.embedding_profile = registry.ensure_bound(
                        inspector,
                        self.embedding_profile,
                        allow_legacy_adoption=self.embedding_profile_mode == "adopt",
                    )
                    self.embedding_profile_report = registry.inspect(
                        inspector, configured=self.embedding_profile
                    )
                embedding_profile_checked = True
            # IMPORTANT: pass embedding_function to vector collections
            collection_embedding_function = (
                None
                if self.embedding_profile_mode == "inspect"
                else _ChromaInputEmbeddingAdapter(self._ef)
            )
            collection_metric = (
                self.embedding_profile.similarity_metric
                if self.embedding_profile is not None
                else "cosine"
            )
            from threading import Lock

            self.collection_lock: dict[str, CollectionLock] = {
                "node": Lock(),
                "edge": Lock(),
            }

            self.node_index_collection = self.chroma_client.get_or_create_collection(
                "nodes_index",
                embedding_function=collection_embedding_function,
                metadata={"hnsw:space": collection_metric},
            )
            self.node_collection = self.chroma_client.get_or_create_collection(
                "nodes", embedding_function=collection_embedding_function, metadata={"hnsw:space": collection_metric}
            )
            self.edge_collection = self.chroma_client.get_or_create_collection(
                "edges", embedding_function=collection_embedding_function, metadata={"hnsw:space": collection_metric}
            )
            self.edge_endpoints_collection = (
                self.chroma_client.get_or_create_collection(
                    "edge_endpoints",
                    embedding_function=collection_embedding_function,
                    metadata={"hnsw:space": collection_metric},
                )
            )
            self.document_collection = self.chroma_client.get_or_create_collection(
                "documents",
                embedding_function=collection_embedding_function,
                metadata={"hnsw:space": collection_metric},
            )
            self.domain_collection = self.chroma_client.get_or_create_collection(
                "domains",
                embedding_function=collection_embedding_function,
                metadata={"hnsw:space": collection_metric},
            )
            self.node_docs_collection = self.chroma_client.get_or_create_collection(
                "node_docs",
                embedding_function=collection_embedding_function,
                metadata={"hnsw:space": collection_metric},
            )
            self.node_refs_collection = self.chroma_client.get_or_create_collection(
                "node_refs"
            )
            self.edge_refs_collection = self.chroma_client.get_or_create_collection(
                "edge_refs"
            )
            # Backend adapter (Phase 1: Chroma)
            self.backend: StorageBackend = ChromaBackend(
                node_index_collection=self.node_index_collection,
                node_collection=self.node_collection,
                edge_collection=self.edge_collection,
                edge_endpoints_collection=self.edge_endpoints_collection,
                document_collection=self.document_collection,
                domain_collection=self.domain_collection,
                node_docs_collection=self.node_docs_collection,
                node_refs_collection=self.node_refs_collection,
                edge_refs_collection=self.edge_refs_collection,
                persist_directory=persist_directory or "./chroma_db",
                distance_metric=collection_metric,
            )
            if self.persistence_mode == "two_stage" and _is_async_storage_backend(
                self.backend
            ):
                from .postgres_backend import PgVectorBackend
                from .two_stage_async import (
                    AsyncPostgresTwoStageProjectionAdapter,
                    async_transient_two_stage_capability,
                )

                if isinstance(self.backend, PgVectorBackend):
                    projection_capability_backend(self.backend).two_stage_projection_capability = (
                        async_transient_two_stage_capability(
                            "async PostgreSQL transient Stage-1 and pgvector Stage-2"
                        )
                    )
                    projection_capability_backend(self.backend).async_two_stage_projection_adapter = (
                        AsyncPostgresTwoStageProjectionAdapter(self)
                    )
                elif self.backend.__class__.__name__ == "AsyncChromaBackend":
                    from .two_stage_async import AsyncChromaTwoStageProjectionAdapter

                    self.backend.two_stage_projection_capability = (
                        async_transient_two_stage_capability(
                            "async SQLite Stage-1 with async Chroma Stage-2"
                        )
                    )
                    self.backend.async_two_stage_projection_adapter = (
                        AsyncChromaTwoStageProjectionAdapter(self)
                    )
            if self.persistence_mode == "two_stage" and not _is_async_storage_backend(
                self.backend
            ):
                from .two_stage_chroma import (
                    SQLiteChromaTwoStageProjectionAdapter,
                    chroma_two_stage_capability,
                )

                self.backend.two_stage_projection_capability = (
                    chroma_two_stage_capability()
                )
                self.backend.two_stage_projection_adapter = (
                    SQLiteChromaTwoStageProjectionAdapter(self)
                )
        elif _is_pgvector_backend_instance(backend):
            from .postgres_backend import PgVectorBackend

            from kogwistar._rust_bridge import (
                graph_store_implementation_mode,
                meta_store_implementation_mode,
                postgres_authority_implementation_mode,
            )

            from .engine_postgres_meta import EnginePostgresMetaStore
            from .rust_postgres_session import RustEnginePostgresMetaStore
            from kogwistar.implementation_selection import (
                postgres_authority_selectors_aligned,
            )

            if type(backend) is str:
                raise Exception("unreacheable")
            else:
                backend2: PgVectorBackend = cast(PgVectorBackend, backend)
            self.backend: StorageBackend = cast(StorageBackend, backend2)
            meta_mode = meta_store_implementation_mode()
            graph_mode = graph_store_implementation_mode()
            postgres_authority_mode = postgres_authority_implementation_mode()
            sync_postgres = not backend2._is_async_engine
            if postgres_authority_mode == "rust" and (
                meta_mode != "rust" or graph_mode != "rust"
            ):
                raise ValueError(
                    "KOGWISTAR_IMPL_POSTGRES_AUTHORITY=rust requires both "
                    "KOGWISTAR_IMPL_META_STORE=rust and "
                    "KOGWISTAR_IMPL_GRAPH_STORE=rust so graph/event writes share one "
                    "transaction"
                )
            if not postgres_authority_selectors_aligned(
                meta_mode=meta_mode,
                graph_mode=graph_mode,
                authority_mode=postgres_authority_mode,
            ):
                raise ValueError(
                    "PostgreSQL implementation selectors must agree: "
                    "KOGWISTAR_IMPL_META_STORE, KOGWISTAR_IMPL_GRAPH_STORE, and "
                    "KOGWISTAR_IMPL_POSTGRES_AUTHORITY must select the same "
                    "authority; use python for all three until the Rust path is "
                    "ready"
                )
            if postgres_authority_mode == "rust":
                dsn = backend2.engine.url.render_as_string(hide_password=False)
                meta_postgre = RustEnginePostgresMetaStore(
                    dsn=dsn, schema=backend2.schema
                )
            else:
                meta_postgre = EnginePostgresMetaStore(
                    engine=backend2.engine, schema=backend2.schema
                )
            meta_postgre.ensure_initialized()
            self.metadata = meta_postgre
            if self.persistence_mode == "two_stage":
                if postgres_authority_mode == "rust":
                    from .two_stage_rust_postgres import (
                        RustPostgresTwoStageProjectionAdapter,
                        _RustProjectionEngine,
                        _RustProjectionMeta,
                        rust_postgres_two_stage_capability,
                    )

                    projection_capability_backend(self.backend).two_stage_projection_capability = (
                        rust_postgres_two_stage_capability()
                    )
                    projection_capability_backend(self.backend).two_stage_projection_adapter = (
                        RustPostgresTwoStageProjectionAdapter(
                            cast(_RustProjectionEngine, self),
                            cast(_RustProjectionMeta, meta_postgre),
                        )
                    )
                    if not sync_postgres:
                        from .two_stage_async import (
                            AsyncRustPostgresTwoStageProjectionAdapter,
                        )

                        projection_capability_backend(self.backend).async_two_stage_projection_adapter = (
                            AsyncRustPostgresTwoStageProjectionAdapter(self, meta_postgre)
                        )
                elif not sync_postgres:
                    from .two_stage_async import (
                        AsyncPostgresTwoStageProjectionAdapter,
                        async_transient_two_stage_capability,
                    )

                    projection_capability_backend(self.backend).two_stage_projection_capability = (
                        async_transient_two_stage_capability(
                            "async PostgreSQL transient Stage-1 and pgvector Stage-2"
                        )
                    )
                    projection_capability_backend(self.backend).async_two_stage_projection_adapter = (
                        AsyncPostgresTwoStageProjectionAdapter(self)
                    )
                else:
                    from .two_stage_postgres import (
                        PostgresTwoStageProjectionAdapter,
                        postgres_two_stage_capability,
                    )

                    projection_capability_backend(self.backend).two_stage_projection_capability = (
                        postgres_two_stage_capability()
                    )
                    projection_capability_backend(self.backend).two_stage_projection_adapter = (
                        PostgresTwoStageProjectionAdapter(self)
                    )
        else:
            if isinstance(backend, str):
                raise ValueError(
                    f"Unsupported backend string {backend!r}. "
                    "Use backend='chroma' (or None), or pass a PgVectorBackend instance for Postgres."
                )
            raise ValueError(
                "Unrecognised argument for backend. "
                "Expected None/'chroma' or a PgVectorBackend instance."
            )
        if self.embedding_profile is not None and not embedding_profile_checked:
            inspector = cast(EmbeddingStorageInspector, self.backend)
            if not all(
                callable(getattr(inspector, name, None))
                for name in ("embedding_storage_scope", "inspect_embedding_storage")
            ):
                raise ValueError(
                    f"{type(self.backend).__name__} does not implement the embedding "
                    "storage compatibility protocol"
                )
            registry = EmbeddingProfileRegistry(self.metadata)
            if self.embedding_profile_mode == "inspect":
                self.embedding_profile_report = registry.inspect(
                    inspector, configured=self.embedding_profile
                )
            else:
                self.embedding_profile = registry.ensure_bound(
                    inspector,
                    self.embedding_profile,
                    allow_legacy_adoption=self.embedding_profile_mode == "adopt",
                )
                self.embedding_profile_report = registry.inspect(
                    inspector, configured=self.embedding_profile
                )

        # Backend UoW: in Postgres mode this becomes a real SQL transaction.
        selected_transaction_authority = transaction_authority_for_selection(
            self._implementation_selection_snapshot
        )
        metadata_implementation = getattr(
            self.metadata, "sqlite_implementation", "python"
        )
        if metadata_implementation != selected_transaction_authority:
            raise RuntimeError(
                "metadata transaction implementation does not match the selected "
                f"transaction authority ({metadata_implementation!r} != "
                f"{selected_transaction_authority!r})"
            )
        self._backend_uow = _build_postgres_uow_if_needed(self.backend)
        self.atomic_mutation_capability: AtomicMutationCapability = (
            get_atomic_mutation_capability(self.backend)
        )
        self._async_backend_uow = None
        if _is_async_postgres_backend(self.backend):
            from .postgres_backend import AsyncPostgresUnitOfWork

            from sqlalchemy.ext.asyncio import AsyncEngine

            async_engine = self.backend.engine
            if not isinstance(async_engine, AsyncEngine):
                raise TypeError("async PostgreSQL UoW requires an AsyncEngine")
            self._async_backend_uow = AsyncPostgresUnitOfWork(engine=async_engine)
        if (
            _is_pgvector_backend_instance(self.backend)
            and postgres_authority_mode == "rust"
        ):
            # Rust is the sole transaction owner; never compose a Python SQLAlchemy UoW.
            self._backend_uow = self.metadata
            self._async_backend_uow = None
        self.two_stage_projection_capability = get_two_stage_projection_capability(
            self.backend
        )
        self.two_stage_projection_adapter = None
        if (
            self.persistence_mode == "two_stage"
            and not self.two_stage_projection_capability.is_complete()
        ):
            missing = ", ".join(
                self.two_stage_projection_capability.missing_contracts()
            )
            raise ValueError(
                "persistence_mode='two_stage' is unsupported for "
                f"{type(self.backend).__name__}: "
                f"{self.two_stage_projection_capability.reason}; "
                f"missing capability contract: {missing}"
            )
        if self.persistence_mode == "two_stage":
            self.two_stage_projection_adapter = get_two_stage_projection_adapter(
                self.backend
            )
            if self.two_stage_projection_adapter is None:
                # Async arrangements are consumed through explicit async entry
                # points; never silently route them through sync projection IO.
                if get_async_two_stage_projection_adapter(self.backend) is None:
                    raise ValueError(
                        "persistence_mode='two_stage' requires an executable "
                        f"two-stage projection adapter for {type(self.backend).__name__}; "
                        "refusing synchronous single-stage fallback"
                    )
        self.async_two_stage_projection_adapter = (
            get_async_two_stage_projection_adapter(self.backend)
            if self.persistence_mode == "two_stage"
            else None
        )

        from .lifecycle import LifecycleSubsystem

        self._backend_update_record_lifecycle = _backend_update_record_lifecycle
        self.lifecycle = LifecycleSubsystem(self)

        provider_cfg = default_task_provider_config or DefaultTaskProviderConfig()
        self.llm_tasks: LLMTaskSet = validate_llm_task_set(
            llm_tasks or build_default_llm_tasks(provider_cfg)
        )

        # Phase 1 resilience: derived "join indexes" (node_docs/node_refs/edge_refs/edge_endpoints)
        # are converged via a durable outbox-style index job queue (EngineSQLite or EnginePostgresMetaStore).
        # Fast path may attempt to apply immediately; correctness relies on reconciliation.
        self._phase1_enable_index_jobs: bool = True
        self._phase1_enable_validation_cache: bool = True
        self.embeddings: Callable[[str], list[float] | None] | None = (
            build_azure_embedding_fn_from_env()
        )

        cache_location = (
            str(self.cache_dir)
            if self.cache_dir is not None
            else os.path.join(".", ".kg_cache")
        )
        self.memory = Memory(location=cache_location)
        self._cached_extract_graph_with_llm = self.memory.cache( # engine owned, use engine cache
            self.extract_graph_with_llm, ignore=["self"]
        )
        self.cached_embed: Callable[[str], Iterable[float]] | None = None
        if embedding_cache_path:
            # The memoized function accepts only a digest. Joblib persists
            # call arguments in metadata, so passing document text directly
            # would disclose it in cache files and verbose logs.
            self.embedding_cache = Memory(location=embedding_cache_path, verbose=0)
            cache_local = threading.local()

            def compute_embedding(query_digest: str) -> Iterable[float]:
                query = getattr(cache_local, "query", None)
                if not isinstance(query, str):
                    raise RuntimeError("embedding cache query context is missing")
                return self._iterative_defensive_emb(query)

            cached_compute = cached(self.embedding_cache, compute_embedding)

            name_fn = getattr(self._ef, "name", None)
            model_name = str(
                name_fn() if callable(name_fn) else type(self._ef).__name__
            )

            def embedding_cache_key(query: str) -> str:
                identity = f"{model_name}\0{query}".encode("utf-8")
                return hashlib.sha256(identity).hexdigest()

            def cached_embed(query: str) -> Iterable[float]:
                query_digest = embedding_cache_key(query)
                cache_local.query = query
                try:
                    return cached_compute(query_digest)
                finally:
                    del cache_local.query

            def check_embedding_cache(query: str) -> bool:
                checker = getattr(cached_compute, "check_call_in_cache", None)
                if not callable(checker):
                    return False
                return bool(checker(embedding_cache_key(query)))

            setattr(cached_embed, "check_call_in_cache", check_embedding_cache)
            self.cached_embed = cast(Callable[[str], Iterable[float]], cached_embed)

        # Namespaced subsystem APIs (new source-of-truth surface).
        self.raw_read = ReadSubsystem(self)
        self.raw_write = WriteSubsystem(self)
        # Keep the facade contract stable while allowing ACL-aware adapters to
        # wrap the concrete subsystem implementations below.
        self.read: ReadLike = cast(ReadLike, self.raw_read)
        self.write: WriteLike = cast(WriteLike, self.raw_write)

        self.extract = ExtractSubsystem(self)
        self.acl = ACLSubsystem(self)
        if self.acl_enabled:
            self.read = cast(
                ReadLike,
                ACLAwareReadSubsystem(self, cast(ReadLike, self.raw_read)),
            )
            self.write = cast(
                WriteLike,
                ACLAwareWriteSubsystem(self, cast(WriteLike, self.raw_write)),
            )
            require_acl_protocols(policy=self.acl, read=self.read, write=self.write)
        self.persist = PersistSubsystem(self)
        self.rollback = RollbackSubsystem(self)
        self.adjudicate = AdjudicateSubsystem(self)
        self.ingest = IngestSubsystem(self)
        self.embed = EmbedSubsystem(self)
        if self.acl_enabled and int(acl_startup_repair_limit or 0) > 0:
            self.repair_acl_records_from_events(limit=int(acl_startup_repair_limit))

        # Initialize the search index subsystem if persistence directory is set.
        # For pure in-memory or alternative setups you might handle pathing differently,
        # but defaulting to persist_directory/index.db
        idx_db_path = ":memory:"
        if persist_directory:
            idx_db_path = str(pathlib.Path(persist_directory) / "index.db")
        elif getattr(self.metadata, "conn_str", None) not in (None, ":memory:"):
            # PG setup might not have persist_directory in kwargs but might store sqlite locally
            pass  # fall back to memory or consider handling PG specifically if index.db isn't used there

        self.search_index = SearchIndexService(self, index_db_path=idx_db_path)
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        closeables = (
            getattr(self, "changes", None),
            getattr(self, "_oplog", None),
            getattr(self, "search_index", None),
            getattr(self, "backend", None),
            getattr(self, "_metadata", None),
            getattr(self, "chroma_client", None),
        )
        for resource in closeables:
            close = getattr(resource, "close", None)
            if callable(close):
                close()

    def acl_entity_ids_for_target_item(
        self,
        *,
        truth_graph: str,
        grain: str,
        target_item_id: str,
    ) -> tuple[str, ...]:
        return self.acl.acl_entity_ids_for_target_item(
            truth_graph=truth_graph,
            grain=grain,
            target_item_id=target_item_id,
        )

    def record_acl(
        self,
        *,
        grain: str = "node",
        truth_graph: str,
        entity_id: str,
        target_item_id: str | None = None,
        version: int,
        mode: str,
        created_by: str | None = None,
        owner_id: str | None = None,
        security_scope: str | None = None,
        shared_with_principals: Sequence[str] = (),
        shared_with_groups: Sequence[str] = (),
        source_ids: Sequence[str] = (),
        derivation_type: str | None = None,
        derivation_audit: dict[str, JsonValue] | None = None,
        supersedes_version: int | None = None,
        tombstoned: bool = False,
    ) -> ACLRecord:
        return self.acl.record_acl(
            grain=grain,
            truth_graph=truth_graph,
            entity_id=entity_id,
            target_item_id=target_item_id,
            version=version,
            mode=mode,
            created_by=created_by,
            owner_id=owner_id,
            security_scope=security_scope,
            shared_with_principals=shared_with_principals,
            shared_with_groups=shared_with_groups,
            source_ids=source_ids,
            derivation_type=derivation_type,
            derivation_audit=derivation_audit,
            supersedes_version=supersedes_version,
            tombstoned=tombstoned,
        )

    def decide_acl(
        self,
        *,
        grain: str | None = None,
        truth_graph: str,
        entity_id: str,
        target_item_id: str | None = None,
        principal_id: str,
        principal_groups: Sequence[str] = (),
        security_scope: str | None = None,
    ) -> ACLDecision:
        return self.acl.decide_acl(
            grain=grain,
            truth_graph=truth_graph,
            entity_id=entity_id,
            target_item_id=target_item_id,
            principal_id=principal_id,
            principal_groups=principal_groups,
            security_scope=security_scope,
        )

    def decide_acl_usage(
        self,
        *,
        item_grain: str,
        truth_graph: str,
        entity_id: str,
        target_item_id: str,
        principal_id: str,
        principal_groups: Sequence[str] = (),
        security_scope: str | None = None,
    ) -> ACLUsageDecision:
        return self.acl.decide_acl_usage(
            item_grain=item_grain,
            truth_graph=truth_graph,
            entity_id=entity_id,
            target_item_id=target_item_id,
            principal_id=principal_id,
            principal_groups=principal_groups,
            security_scope=security_scope,
        )

    def decide_acl_node_read(
        self,
        *,
        item_grain: str,
        truth_graph: str,
        entity_id: str,
        target_item_ids: Sequence[str],
        principal_id: str,
        grounding_item_ids: Sequence[str] = (),
        principal_groups: Sequence[str] = (),
        security_scope: str | None = None,
    ) -> ACLNodeReadDecision:
        return self.acl.decide_acl_node_read(
            item_grain=item_grain,
            truth_graph=truth_graph,
            entity_id=entity_id,
            target_item_ids=target_item_ids,
            principal_id=principal_id,
            grounding_item_ids=grounding_item_ids,
            principal_groups=principal_groups,
            security_scope=security_scope,
        )

    def get_node_acl_checked(
        self,
        node_id: str,
        *,
        grounding_item_ids: Sequence[str] = (),
        target_item_ids: Sequence[str] = (),
        principal_id: str,
        principal_groups: Sequence[str] = (),
        security_scope: str | None = None,
        node_type: type[Node] | None = None,
        include: list[str] | None = None,
        resolve_mode: Literal["active_only", "redirect", "include_tombstones"] = "active_only",
    ) -> Node:
        return self.acl.get_node_acl_checked(
            node_id,
            grounding_item_ids=grounding_item_ids,
            target_item_ids=target_item_ids,
            principal_id=principal_id,
            principal_groups=principal_groups,
            security_scope=security_scope,
            node_type=node_type,
            include=include,
            resolve_mode=resolve_mode,
        )

    def get_edge_acl_checked(
        self,
        edge_id: str,
        *,
        principal_id: str,
        principal_groups: Sequence[str] = (),
        security_scope: str | None = None,
        edge_type: type[Edge] | None = None,
        include: list[str] | None = None,
        resolve_mode: Literal["active_only", "redirect", "include_tombstones"] = "active_only",
    ) -> Edge:
        return self.acl.get_edge_acl_checked(
            edge_id,
            principal_id=principal_id,
            principal_groups=principal_groups,
            security_scope=security_scope,
            edge_type=edge_type,
            include=include,
            resolve_mode=resolve_mode,
        )

    def rebuild_acl_graph_from_truth(
        self, *, truth_graph: str | None = None
    ) -> dict[str, Any]:
        return self.acl.rebuild_acl_graph_from_truth(truth_graph=truth_graph)

    def prefetch_acl_neighborhood(
        self,
        *,
        truth_graph: str,
        entity_id: str,
        item_grain: ACLGrain = "span",
        grounding_item_ids: Sequence[str] = (),
        target_item_ids: Sequence[str] = (),
        max_items: int = 32,
    ) -> dict[str, tuple[str, ...]]:
        return self.acl.prefetch_acl_neighborhood(
            truth_graph=truth_graph,
            entity_id=entity_id,
            item_grain=item_grain,
            grounding_item_ids=grounding_item_ids,
            target_item_ids=target_item_ids,
            max_items=max_items,
        )

    def repair_missing_default_acls(
        self, *, truth_graph: str | None = None, limit: int = 10_000
    ) -> dict[str, Any]:
        return self.acl.repair_missing_default_acls(
            truth_graph=truth_graph, limit=limit
        )

    def repair_acl_records_from_events(
        self, *, truth_graph: str | None = None, limit: int = 10_000
    ) -> dict[str, Any]:
        return self.acl.repair_acl_records_from_events(
            truth_graph=truth_graph, limit=limit
        )

    def _emit_change(
        self,
        *,
        op: Op,
        entity: EntityRefModel,
        payload: JsonValue,
        run_id: str | None = None,
        step_id: str | None = None,
    ) -> None:
        seq = self.changes.next_seq()
        ev = ChangeEvent(
            seq=seq,
            op=op,
            ts_unix_ms=int(time.time() * 1000),
            entity=entity.model_dump_entity_ref(),
            payload=payload,
            run_id=run_id,
            step_id=step_id,
        )
        self.changes.emit(ev)
        if self._oplog:
            self._oplog.append(ev)

    def iterative_defensive_emb(self, emb_text0: str) -> list[float]:
        return self.embed.iterative_defensive_emb(emb_text0)

    # ... existing methods ...
    @staticmethod
    def _node_doc_and_meta(n: Node) -> tuple[str, JsonObject]:
        return _node_doc_and_meta(n)

    @staticmethod
    def _edge_doc_and_meta(e: Edge) -> tuple[str, JsonObject]:
        return _edge_doc_and_meta(e)

    def _maybe_reindex_edge_refs(self, edge: Edge, *, force: bool = False) -> None:
        return self.write.maybe_reindex_edge_refs(edge, force=force)

    def _maybe_reindex_node_refs(self, node: Node, *, force: bool = False) -> None:
        return self.write.maybe_reindex_node_refs(node, force=force)

    def _index_edge_refs(self, edge: Edge) -> list[str]:
        return self.write.index_edge_refs(edge)

    def _index_node_refs(self, node: Node) -> list[str]:
        return self.write.index_node_refs(node)

    def _alias_doc_in_prompt(self) -> str:
        return self.extract.alias_doc_in_prompt()

    def _delias_one_span(self, span: Span, real_doc_id: str) -> Span:
        return self.extract.delias_one_span(span, real_doc_id)

    def _dealias_one_grounding(
        self, grounding: Grounding, real_doc_id: str
    ) -> Grounding:
        return self.extract.dealias_one_grounding(grounding, real_doc_id)

    def _dealias_span(
        self, mentions: list[Grounding] | None, real_doc_id: str
    ) -> list[Grounding] | None:
        return self.extract.dealias_span(mentions, real_doc_id)

    def _target_from_node(self, n: Node) -> AdjudicationTarget:
        return self.adjudicate.target_from_node(n)

    def _target_from_edge(self, e: Edge) -> AdjudicationTarget:
        return self.adjudicate.target_from_edge(e)

    def check_document_exist(self, document_id: str | list[str]) -> set[str]:
        doc_ids = [document_id] if isinstance(document_id, str) else list(document_id)
        got = cast(ReadSubsystem, self.read)._rust_postgres_projection_get(
            entity_kind="document",
            ids=doc_ids,
            where=None,
            limit=len(doc_ids),
            include=[],
        )
        if got is None:
            got = run_awaitable_blocking(
                self.backend.document_get(ids=doc_ids, include=[])
            )
        stored_ids = _decode_backend_ids_response(got)
        if stored_ids is None:
            return set(doc_ids)
        return set(stored_ids).union(doc_ids)

    def _fetch_document_text(self, document_id: str) -> str:
        return self.extract.fetch_document_text(document_id)

    @staticmethod
    def _cosine(u: list[float], v: list[float]) -> float | None:
        if not u or not v or len(u) != len(v):
            return None
        dot = sum(a * b for a, b in zip(u, v))
        nu = math.sqrt(sum(a * a for a in u))
        nv = math.sqrt(sum(b * b for b in v))
        if nu == 0 or nv == 0:
            return None
        return dot / (nu * nv)

    # ----------------------------
    # Chroma-style api adders
    # ----------------------------
    @engine_context
    def add_pure_node(self, node: PureChromaNode) -> None:
        return self.write.add_pure_node(node)

    @engine_context
    def add_pure_edge(self, edge: PureChromaEdge) -> None:
        return self.write.add_pure_edge(edge)

    # ---- Unit of Work (meta-store transaction boundary) ----
    def _ensure_uow_ctxvars(self) -> None:

        if not hasattr(self, "_uow_ctx_conn"):
            self._uow_ctx_conn = contextvars.ContextVar("gke_uow_conn", default=None)
            self._uow_ctx_depth = contextvars.ContextVar("gke_uow_depth", default=0)

    @contextmanager
    def uow(self) -> Iterator[object | None]:
        """Nest-safe Unit of Work for meta-store writes.

        This context manager ensures atomic transactions across the primary SQL meta-store
        (`metadata`; legacy alias `meta_sqlite`) and the storage backend
        (e.g., PgVector).

        ### Transaction Semantics:
        - **Atomicity**: Either all changes in the block are committed, or none are.
        - **Nesting**: Supports re-entrant/nested calls. Only the outermost UoW manages the
          actual commit/rollback; nested calls participate in the existing transaction.
        - **Cross-Backend Synchronization**: Coordinates the SQLite/Postgres metadata
          transaction with the Vector backend's transaction (if supported).
        """
        authority = transaction_authority_for_selection(
            self._implementation_selection_snapshot
        )
        with transaction_authority_scope(authority):
            with self._uow_impl():
                yield self._uow_ctx_conn.get()

    @asynccontextmanager
    async def async_uow(self) -> AsyncIterator[object | None]:
        """Join the configured async backend transaction when available.

        This is primarily the async PostgreSQL boundary: metadata event writes
        and async vector projection writes share the same connection and commit.
        Backends without an async transactional capability retain their legacy
        behavior rather than being given a false atomicity guarantee.
        """
        authority = transaction_authority_for_selection(
            self._implementation_selection_snapshot
        )
        with transaction_authority_scope(authority):
            backend_uow = getattr(self, "_async_backend_uow", None)
            transaction = getattr(backend_uow, "transaction", None)
            if authority == "rust":
                transaction = getattr(self.metadata, "transaction", None)
                if not callable(transaction):
                    raise RuntimeError(
                        "Rust transaction authority requires a native metadata transaction"
                    )
                async_transaction = getattr(self.metadata, "async_transaction", None)
                if callable(async_transaction):
                    async with cast(AsyncTransactionOwner, self.metadata).async_transaction():
                        yield None
                    return
                with cast(SyncTransactionOwner, self.metadata).transaction():
                    yield None
                return
            if not callable(transaction):
                yield None
                return
            async with cast(AsyncUnitOfWork, backend_uow).transaction():
                yield None

    @contextmanager
    def _uow_impl(self) -> Iterator[object | None]:
        """Run the legacy UoW mechanics inside the authority guard."""
        self._ensure_uow_ctxvars()

        depth = self._uow_ctx_depth.get()
        if depth > 0:
            self._uow_ctx_depth.set(depth + 1)
            try:
                yield self._uow_ctx_conn.get()
            finally:
                self._uow_ctx_depth.set(self._uow_ctx_depth.get() - 1)
            return

        self._uow_ctx_depth.set(1)
        try:
            with self.metadata.transaction() as conn:
                token = self._uow_ctx_conn.set(conn)
                try:
                    with self._backend_uow.transaction():
                        yield conn
                finally:
                    self._uow_ctx_conn.reset(token)
        finally:
            self._uow_ctx_depth.set(0)

    def get_collection_lock(self, collection_name: str) -> CollectionLock:
        """Return the lock for a given collection name.

        Note: callers should not depend on the raw Chroma collection object; use backend methods instead.
        """
        if collection_name not in self.collection_lock:
            raise ValueError(f"{collection_name} has not implemented lock")
        return self.collection_lock[collection_name]

    @engine_context
    def add_node(self, node: Node, doc_id: str | None = None) -> None:
        return self.write.add_node(node, doc_id=doc_id)

    def _fanout_endpoints_rows(
        self, edge: Edge, doc_id: str | None
    ) -> list[dict[str, Any]]:
        return cast(
            list[dict[str, Any]], self.write.fanout_endpoints_rows(edge, doc_id)
        )

    def enrich_edge_meta(self, edge: Edge) -> dict[str, Any]:
        return self.write.enrich_edge_meta(edge)

    @engine_context
    def add_edge(self, edge: Edge, doc_id: str | None = None) -> None:
        return self.write.add_edge(edge, doc_id=doc_id)

    async def async_add_node(self, node: Node, doc_id: str | None = None) -> None:
        """Use the async projection arrangement without sync IO fallback."""
        return await self.write.add_node_async(node, doc_id=doc_id)

    async def async_add_edge(self, edge: Edge, doc_id: str | None = None) -> None:
        """Use the async projection arrangement without sync IO fallback."""
        return await self.write.add_edge_async(edge, doc_id=doc_id)

    @engine_context
    def add_document(self, document: Document) -> None:
        return self.write.add_document(document)

    @engine_context
    def add_domain(self, domain: Domain) -> None:
        return self.write.add_domain(domain)

    def _index_node_docs(self, node: Node) -> list[str]:
        return self.write.index_node_docs(node)

    def _nodes_by_doc(
        self, doc_id: str, insertion_method: str | None = None
    ) -> list[str]:
        return self.read.node_ids_by_doc(doc_id, insertion_method=insertion_method)

    def _edge_ids_by_doc(
        self, doc_id: str, insertion_method: str | None = None
    ) -> list[str]:
        return self.read.edge_ids_by_doc(doc_id, insertion_method=insertion_method)

    def _prune_node_refs_for_doc(self, node_id: str, doc_id: str) -> bool:
        return self.write.prune_node_refs_for_doc(node_id, doc_id)

    def rebuild_edge_refs_for_doc(self, doc_id: str) -> int:
        return self.write.rebuild_edge_refs_for_doc(doc_id)

    def rebuild_all_edge_refs(self) -> int:
        return self.write.rebuild_all_edge_refs()

    def edges_by_doc(self, doc_id: str, where: dict | None = None) -> list[str]:
        return self.read.edges_by_doc(doc_id, where=where)

    def list_edges_with_ref_filter(
        self, doc_id: str, where: dict | None = None
    ) -> list[Edge]:
        return self.read.list_edges_with_ref_filter(doc_id, where=where)

    def nodes_by_ids(self, node_ids: Sequence[str]) -> object:
        native = cast(ReadSubsystem, self.read)._rust_postgres_projection_get(
            entity_kind="node",
            ids=node_ids,
            where=None,
            limit=200,
            include=["documents", "metadatas"],
        )
        if native is not None:
            return native
        return run_awaitable_blocking(self.backend.node_get(ids=node_ids))

    def edges_by_ids(self, edge_ids: Sequence[str]) -> object:
        native = cast(ReadSubsystem, self.read)._rust_postgres_projection_get(
            entity_kind="edge",
            ids=edge_ids,
            where=None,
            limit=400,
            include=["documents", "metadatas"],
        )
        if native is not None:
            return native
        return run_awaitable_blocking(self.backend.edge_get(ids=edge_ids))

    def nodes_by_doc(self, doc_id: str, *, where: dict | None = None) -> list[str]:
        return self.read.nodes_by_doc(doc_id, where=where)

    def list_nodes_with_ref_filter(
        self, doc_id: str, *, where: dict | None = None
    ) -> list[Node]:
        return self.read.list_nodes_with_ref_filter(doc_id, where=where)

    def rebuild_node_refs_for_doc(self, doc_id: str) -> int:
        return self.write.rebuild_node_refs_for_doc(doc_id)

    def rebuild_all_node_refs(self) -> int:
        return self.write.rebuild_all_node_refs()

    # ----------------------------
    # helpers for rollback
    # ----------------------------

    def _delete_edges_by_ids(self, edge_ids: list[str]) -> object:
        return self.write.delete_edges_by_ids(edge_ids)

    # ----------------------------
    # Vector queries
    # ----------------------------
    def vector_search_nodes(self, embedding: list[float], top_k: int = 5) -> object:
        native = cast(ReadSubsystem, self.read)._rust_postgres_projection_query(
            entity_kind="node",
            query_embeddings=[embedding],
            where=None,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        if native is not None:
            return native
        return run_awaitable_blocking(
            self.backend.node_query(query_embeddings=[embedding], n_results=top_k)
        )

    def vector_search_edges(self, embedding: list[float], top_k: int = 5) -> object:
        native = cast(ReadSubsystem, self.read)._rust_postgres_projection_query(
            entity_kind="edge",
            query_embeddings=[embedding],
            where=None,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        if native is not None:
            return native
        return run_awaitable_blocking(
            self.backend.edge_query(query_embeddings=[embedding], n_results=top_k)
        )

    def _choose_anchor(self, node_ids: list[str]) -> str:
        return self.adjudicate.choose_anchor(node_ids)

    def _rebalance_same_as_edge(
        self, e: Edge, removed_node_id: str
    ) -> tuple[bool, Edge | None]:
        return self.adjudicate.rebalance_same_as_edge(e, removed_node_id)

    def persist_graph(
        self, *, parsed: PureGraph, session_id: str, mode: str | None = None
    ) -> PersistedGraphResult:
        return self.persist.persist_graph(
            parsed=parsed,
            session_id=session_id,
            mode=mode,
        )

    def persist_graph_extraction(
        self,
        *,
        document: Document,
        parsed: LLMGraphExtraction,
        mode: str = "append",  # "replace" | "append" | "skip-if-exists"
        assign_real_id_in_place: bool = True,
    ) -> PersistedDocumentGraphResult:
        return self.persist.persist_graph_extraction(
            document=document,
            parsed=parsed,
            mode=mode,
            assign_real_id_in_place=assign_real_id_in_place,
        )

    def extract_graph_with_llm(
        self,
        *,
        content: str,
        doc_type: str,
        alias_nodes_str: str = "[Empty]",
        alias_edges_str: str = "[Empty]",
        with_parsed: bool = True,
        instruction_for_node_edge_contents_parsing_inclusion: None | str = None,
        validate: bool = True,
        autofix: bool | str = True,
        last_iteration_result: dict[str, Any] | None = None,
        extraction_schema_mode: ExtractionSchemaMode | None = None,
        offset_mismatch_policy: OffsetMismatchPolicy = "exact_fuzzy",
        offset_repair_scorer: OffsetRepairScorer | None = None,
    ) -> dict[str, object]:
        return self.extract.extract_graph_with_llm(
            content=content,
            doc_type=doc_type,
            alias_nodes_str=alias_nodes_str,
            alias_edges_str=alias_edges_str,
            with_parsed=with_parsed,
            instruction_for_node_edge_contents_parsing_inclusion=instruction_for_node_edge_contents_parsing_inclusion,
            validate=validate,
            autofix=autofix,
            last_iteration_result=last_iteration_result,
            extraction_schema_mode=extraction_schema_mode,
            offset_mismatch_policy=offset_mismatch_policy,
            offset_repair_scorer=offset_repair_scorer,
        )

    def get_document(self, doc_id: str) -> Document:
        return self.read.get_document(doc_id)

    def get_span_validator_of_doc_type(
        self,
        *,
        doc_id: str | None = None,
        doc_type: Literal["text", "ocr_document"] | str | None = None,
        document: Document | None = None,
    ) -> BaseDocValidator:
        return self.extract.get_span_validator_of_doc_type(
            doc_id=doc_id,
            doc_type=doc_type,
            document=document,
        )

    def persist_document_graph_extraction(
        self,
        *,
        doc_id: str,
        parsed: GraphExtractionWithIDs | LLMGraphExtraction,
        mode: str = "append",  # "replace" | "append" | "skip-if-exists"
    ) -> PersistedDocumentGraphResult:
        return self.persist.persist_document_graph_extraction(
            doc_id=doc_id,
            parsed=parsed,
            mode=mode,
        )

    def rollback_document_extraction(
        self,
        doc_id: str,
        extraction_method: Literal["llm_graph_extraction", "document_ingestion"],
    ) -> RollbackDocumentExtractionResult:
        return self.rollback.rollback_document_extraction(doc_id, extraction_method)

    def ingest_document_with_llm(
        self,
        document: Document,
        *,
        mode: str = "append",
        instruction_for_node_edge_contents_parsing_inclusion: str | None = None,
        raw_with_parsed: object | None = None,
        extraction_schema_mode: ExtractionSchemaMode | None = None,
        offset_mismatch_policy: OffsetMismatchPolicy = "exact_fuzzy",
        offset_repair_scorer: OffsetRepairScorer | None = None,
    ) -> PersistedDocumentGraphResult:
        return self.ingest.ingest_document_with_llm(
            document,
            mode=mode,
            instruction_for_node_edge_contents_parsing_inclusion=instruction_for_node_edge_contents_parsing_inclusion,
            raw_with_parsed=raw_with_parsed,
            extraction_schema_mode=extraction_schema_mode,
            offset_mismatch_policy=offset_mismatch_policy,
            offset_repair_scorer=offset_repair_scorer,
        )

    def _extract_graph_with_llm(
        self, content: str, doc: Document
    ) -> tuple[Any, LLMGraphExtraction | None, str | None]:
        return self.ingest.extract_graph_with_llm_internal(content, doc)

    def _ingest_text_with_llm(
        self,
        *,
        doc_id: str,
        content: str,
        auto_adjudicate: bool = False,
        extraction_schema_mode: ExtractionSchemaMode | None = None,
        offset_mismatch_policy: OffsetMismatchPolicy = "exact_fuzzy",
        offset_repair_scorer: OffsetRepairScorer | None = None,
    ) -> IngestTextResult:
        return self.ingest.ingest_text_with_llm(
            doc_id=doc_id,
            content=content,
            auto_adjudicate=auto_adjudicate,
            extraction_schema_mode=extraction_schema_mode,
            offset_mismatch_policy=offset_mismatch_policy,
            offset_repair_scorer=offset_repair_scorer,
        )

    def prune_node_from_edges(self, node_id: str) -> PrunedNodeEdgesResult:
        return self.rollback.prune_node_from_edges(node_id)

    def rollback_document(self, document_id: str) -> RollbackDocumentResult:
        return self.rollback.rollback_document(document_id)

    def rollback_many_documents(
        self, document_ids: list[str]
    ) -> RollbackManyDocumentsResult:
        return self.rollback.rollback_many_documents(document_ids)

    # ----------------------------
    # Adjudication (LLM-assisted merge decision)
    # ----------------------------
    def _fetch_target(self, t: AdjudicationTarget) -> Node | Edge:
        return self.adjudicate.fetch_target(t)

    def commit_merge_target(
        self,
        left: AdjudicationTarget,
        right: AdjudicationTarget,
        verdict: AdjudicationVerdict,
    ) -> str:
        canonical_id = self.merge_policy.commit_merge_target(left, right, verdict)
        return canonical_id

    def add_edge_with_endpoint_docs(
        self, edge: Edge, endpoint_doc_ids: dict[str, str | None]
    ) -> None:
        # Add the main edge row (neutral doc_id)
        doc = edge.model_dump_json(field_mode="backend")
        self.backend.edge_add(
            ids=[edge.id],
            documents=[],
            embeddings=[edge.embedding]
            if edge.embedding
            else [self._iterative_defensive_emb(doc)],
            metadatas=[
                self.chroma_sanitize_metadata(
                    {
                        "doc_id": getattr(edge, "doc_id", None),
                        "relation": edge.relation,
                        "source_ids": json.dumps(edge.source_ids),
                        "target_ids": json.dumps(edge.target_ids),
                        "type": edge.type,
                        "summary": edge.summary,
                        "domain_id": edge.domain_id,
                        "canonical_entity_id": edge.canonical_entity_id,
                        "properties": json.dumps(edge.properties)
                        if edge.properties is not None
                        else None,
                        "references": json.dumps(
                            [
                                ref.model_dump(field_mode="backend")
                                for ref in (edge.mentions or [])
                            ]
                        ),
                    }
                )
            ],
        )

        # Fan-out edge_endpoints; each endpoint gets the *node's* doc_id for rollback
        ep_ids, ep_docs, ep_metas = [], [], []
        for role, node_ids in (
            ("src", edge.source_ids or []),
            ("tgt", edge.target_ids or []),
        ):
            for nid in node_ids:
                eid = f"{edge.id}::{role}::{nid}"
                doc_id = endpoint_doc_ids.get(nid)
                meta_ep = self.chroma_sanitize_metadata(
                    {
                        "id": eid,
                        "edge_id": edge.id,
                        "node_id": nid,
                        "role": role,
                        "relation": edge.relation,
                        "doc_id": doc_id,  # <-- specific to that node's document
                    }
                )
                ep_ids.append(eid)
                ep_docs.append(json.dumps(meta_ep))
                ep_metas.append(meta_ep)

        if ep_ids:
            self.backend.edge_endpoints_add(
                ids=ep_ids,
                documents=ep_docs,
                metadatas=ep_metas,
                embeddings=[self._iterative_defensive_emb(d) for d in ep_docs],
            )

    def _classify_endpoint_id(self, rid: str) -> str:
        return self.adjudicate.classify_endpoint_id(rid)

    def _split_endpoints(
        self, src_ids: list[str] | None, tgt_ids: list[str] | None
    ) -> tuple[
        list[Any], list[Any], list[Any], list[Any]
    ]:  # -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        return self.adjudicate.split_endpoints(src_ids, tgt_ids)

    def commit_merge(
        self,
        left: Node,
        right: Node,
        verdict: AdjudicationVerdict,
        method: str = "unspecified",
    ) -> str:
        canonical_id = self.merge_policy.commit_merge(left, right, verdict, method)
        return canonical_id

    def commit_any_kind(
        self,
        node_or_edge_l: AdjudicationTarget,
        node_or_edge_r: AdjudicationTarget,
        verdict: AdjudicationVerdict,
    ) -> str:
        return self.merge_policy.commit_any_kind(
            node_or_edge_l, node_or_edge_r, verdict
        )

    def generate_merge_candidates_doc_brute_force(
        self,
        kind: str = "node",
        scope_doc_id: str | None = None,
        top_k: int = 200,
        *,
        # NEW optional knobs:
        allowed_docs: list[str] | None = None,
        anchor_doc_id: str | None = None,
        cross_doc_only: bool = False,
        anchor_only: bool = True,
    ) -> (
        dict[tuple[str, str], tuple[Node | Edge, Node | Edge, float]]
        | list[tuple[Node | Edge, Node | Edge]]
    ):
        """
        Back-compat:
        - If no new knobs are provided and scope_doc_id is set, behave exactly like before (same-doc only).
        - Otherwise, use the unified proposer with richer scoping.
        """
        if (
            allowed_docs is None
            and anchor_doc_id is None
            and not cross_doc_only
            and scope_doc_id
        ):
            # legacy behavior (same doc only)
            return self.proposer.same_kind_in_doc(
                engine=self,
                doc_id=scope_doc_id,
                kind="node" if kind == "node" else "edge",
            )

        pair_kind = "node_node" if kind == "node" else "edge_edge"
        return self.proposer.propose_any_kind_any_doc(
            engine=self,
            pair_kind=pair_kind,
            allowed_docs=allowed_docs,
            anchor_doc_id=anchor_doc_id or None,
            cross_doc_only=cross_doc_only,
            anchor_only=anchor_only,
            limit_per_bucket=top_k,
        )

    def generate_cross_kind_candidates(
        self,
        scope_doc_id: str | None = None,
        limit_per_bucket: int = 200,
        *,
        # NEW optional knobs:
        allowed_docs: list[str] | None = None,
        anchor_doc_id: str | None = None,
        cross_doc_only: bool = False,
        anchor_only: bool = True,
    ) -> list[AdjudicationCandidate]:
        """
        Back-compat:
        - Without new knobs and with scope_doc_id set, behave as before (same-doc only).
        - Otherwise use unified proposer in nodeâ†”edge mode.
        """
        if not self.allow_cross_kind_adjudication:
            raise ValueError("Configuration disallow cross kind adjudication.")

        if (
            allowed_docs is None
            and anchor_doc_id is None
            and not cross_doc_only
            and scope_doc_id
        ):
            pairs = self.proposer.cross_kind_in_doc(
                engine=self, doc_id=scope_doc_id, limit_per_bucket=limit_per_bucket
            )
        else:
            pairs = cast(
                list[tuple[Node, Edge]],
                self.proposer.propose_any_kind_any_doc(
                    engine=self,
                    pair_kind="node_edge",
                    allowed_docs=allowed_docs,
                    anchor_doc_id=anchor_doc_id,
                    cross_doc_only=cross_doc_only,
                    anchor_only=anchor_only,
                    limit_per_bucket=limit_per_bucket,
                ),
            )

        return [
            AdjudicationCandidate(
                left=self.adjudicate.target_from_node(left),
                right=self.adjudicate.target_from_edge(right),
                question="node_edge_equivalence",
            )
            for left, right in pairs
        ]

    def generate_merge_candidates(
        self,
        new_node: Node | str | Sequence[Node | str],
        top_k: int = 10,
        *,
        # NEW optional knobs (post-filtering on vector hits):
        allowed_docs: list[str] | None = None,
        anchor_doc_id: str | None = None,
        cross_doc_only: bool = False,
        anchor_only: bool = True,
    ) -> dict[tuple[str, str], tuple[Node | Edge, Node | Edge, float]]:
        out = self.proposer.generate_merge_candidates(
            engine=self,
            new_node=new_node,
            top_k=top_k,
            allowed_docs=allowed_docs,
            anchor_doc_id=anchor_doc_id,
            cross_doc_only=cross_doc_only,
            anchor_only=anchor_only,
            new_edge=[],
        )
        return out

    def adjudicate_pair(
        self, left: AdjudicationTarget, right: AdjudicationTarget, question: str
    ) -> dict[object, object] | BaseModel:
        """deligate to adjudicator to decide if any nodes/ edges meaning the same"""
        return self.adjudicator.adjudicate_pair(left, right, question)

    def adjudicate_pair_trace(
        self,
        left: AdjudicationTarget,
        right: AdjudicationTarget,
        question: str,
        *,
        cache_dir: str | os.PathLike[str] | None = None,
    ) -> object:
        """Return the validated adjudication result plus raw/parsing diagnostics."""
        return self.adjudicator.adjudicate_pair_trace(
            left, right, question, cache_dir=cache_dir
        )

    def adjudicate_merge(
        self, left_node: Node | Edge, right_node: Node | Edge
    ) -> dict[Any, Any] | BaseModel:
        """deligate to adjudicator to commit merge if any nodes/ edges was (supposedly) earlier decided meaning the same.
        The api only join them with reconsidering."""
        return self.adjudicator.adjudicate_merge(left_node, right_node)

    def batch_adjudicate_merges(
        self,
        pairs: list[tuple[Node, Node]],
        question_code: AdjudicationQuestionCode = AdjudicationQuestionCode.SAME_ENTITY,
    ) -> list[object] | tuple[list[object], str] | tuple[list[None], str]:
        if not pairs:
            return []
        return self.adjudicator.batch_adjudicate_merges(pairs, question_code)

    def add_page(
        self,
        *,
        document_id: str,
        page_text: str | list[str] | dict[str, Any],
        page_number: int | None = None,
        auto_adjudicate: bool = True,
        extraction_schema_mode: ExtractionSchemaMode | None = None,
        offset_mismatch_policy: OffsetMismatchPolicy = "exact_fuzzy",
        offset_repair_scorer: OffsetRepairScorer | None = None,
    ) -> AddPageResult:
        return self.ingest.add_page(
            document_id=document_id,
            page_text=page_text,
            page_number=page_number,
            auto_adjudicate=auto_adjudicate,
            extraction_schema_mode=extraction_schema_mode,
            offset_mismatch_policy=offset_mismatch_policy,
            offset_repair_scorer=offset_repair_scorer,
        )

    def verify_mentions_for_doc(
        self,
        document_id: str,
        *,
        source_text: str | None = None,
        min_ngram: int = 5,
        threshold: float = 0.70,
        weights: dict[str, float] = {
            "rapidfuzz": 0.5,
            "coverage": 0.3,
            "embedding": 0.2,
        },
        update_edges: bool = True,
    ) -> dict[str, int]:
        to_return = self.verifier.verify_mentions_for_doc(
            document_id,
            source_text=source_text,
            min_ngram=min_ngram,
            threshold=threshold,
            weights=weights,
            update_edges=update_edges,
        )
        return to_return

    def ids_with_insertion_method(
        self,
        *,
        kind: GraphEntityKind,
        insertion_method: str,
        ids: Iterable[str] | None = None,  # optionally restrict to this set
        doc_id: str | None = None,  # optionally restrict to a document
    ) -> list[str]:
        return self.read.ids_with_insertion_method(
            kind=kind,
            insertion_method=insertion_method,
            ids=list(ids) if ids is not None else None,
            doc_id=doc_id,
        )

    def _verify_one_reference(
        self,
        extracted_text: str,
        full_text: str,
        ref: Span,
        *,
        min_ngram: int = 5,
        weights: dict[str, float] = {
            "rapidfuzz": 0.5,
            "coverage": 0.3,
            "embedding": 0.2,
        },
        threshold: float = 0.70,
    ) -> Span:
        return self.verifier._verify_one_reference(
            extracted_text=extracted_text,
            full_text=full_text,
            ref=ref,
            min_ngram=min_ngram,
            weights=weights,
            threshold=threshold,
        )

    def verify_mentions_for_items(
        self,
        items: Sequence[tuple[GraphEntityKind, str]],
        *,
        source_text_by_doc: dict[str, str] | None = None,
        min_ngram: int = 5,
        threshold: float = 0.70,
        weights: dict[str, float] = {
            "rapidfuzz": 0.5,
            "coverage": 0.3,
            "embedding": 0.2,
        },
    ) -> dict[str, int]:
        """
        Targeted verification for a mixed set of nodes/edges.
        source_text_by_doc lets you pass pre-fetched doc text keyed by doc_id.
        """

        to_return = self.verifier.verify_mentions_for_items(
            items,
            source_text_by_doc=source_text_by_doc,
            min_ngram=min_ngram,
            threshold=threshold,
            weights=weights,
        )
        return to_return

    def _iterative_defensive_emb(self, emb_text0: str) -> list[float]:
        return self.embed.iterative_defensive_emb_internal(emb_text0)


class ApproxTokenizer:
    def count_tokens(self, text: str) -> int:
        # very cheap approximation; stable for budget enforcement
        return max(1, len(text) // 4)


_SHIM_METHOD_MAP: dict[str, tuple[str, str]] = {
    # write
    "add_node": ("write", "add_node"),
    "add_edge": ("write", "add_edge"),
    "add_document": ("write", "add_document"),
    "add_domain": ("write", "add_domain"),
    # read
    "get_nodes": ("read", "get_nodes"),
    "get_edges": ("read", "get_edges"),
    "query_nodes": ("read", "query_nodes"),
    "query_edges": ("read", "query_edges"),
    # lifecycle
    "tombstone_node": ("lifecycle", "tombstone_node"),
    "redirect_node": ("lifecycle", "redirect_node"),
    "tombstone_edge": ("lifecycle", "tombstone_edge"),
    "redirect_edge": ("lifecycle", "redirect_edge"),
    # persist / ingest / rollback
    "persist_graph_extraction": ("persist", "persist_graph_extraction"),
    "ingest_document_with_llm": ("ingest", "ingest_document_with_llm"),
    "rollback_document": ("rollback", "rollback_document"),
}


def _install_legacy_shims() -> None:
    """Dynamically installs backward-compatibility shims.
    
    As logic is refactored into subsystems (e.g., moving `add_node` to `engine.write.add_node`),
    this function ensures that legacy calls on the `GraphKnowledgeEngine` instance still work
    while emitting a `DeprecationWarning`.
    """
    for method_name, (namespace_name, namespace_method) in _SHIM_METHOD_MAP.items():
        original = getattr(GraphKnowledgeEngine, method_name, None)
        if original is None:
            continue
        impl_name = f"_impl_{method_name}"
        if not hasattr(GraphKnowledgeEngine, impl_name):
            setattr(GraphKnowledgeEngine, impl_name, original)

        def _make_shim(
            *,
            original_method: Callable[..., object],
            old_name: str,
            ns_name: str,
            ns_method: str,
        ) -> Callable[..., object]:
            @wraps(original_method)
            def _shim(
                self: GraphKnowledgeEngine, *args: object, **kwargs: object
            ) -> object:
                warnings.warn(
                    (
                        f"GraphKnowledgeEngine.{old_name} is deprecated; "
                        f"use engine.{ns_name}.{ns_method} instead."
                    ),
                    DeprecationWarning,
                    stacklevel=2,
                )
                namespace_obj = getattr(self, ns_name)
                return getattr(namespace_obj, ns_method)(*args, **kwargs)

            return _shim

        shim = _make_shim(
            original_method=original,
            old_name=method_name,
            ns_name=namespace_name,
            ns_method=namespace_method,
        )
        setattr(GraphKnowledgeEngine, method_name, shim)


_install_legacy_shims()

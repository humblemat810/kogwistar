from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import queue
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextlib import nullcontext
from typing import (
    TYPE_CHECKING,
    Any,
    ContextManager,
    Protocol,
    TypeAlias,
    cast,
)

from kogwistar.engine_core.sqlite_context import sqlite_execution_bound
from kogwistar._rust_bridge import capture_rust_bridge_calls
from kogwistar.id_provider import stable_id
from kogwistar.implementation_selection import (
    ImplementationSelectionSnapshot,
    implementation_selection_bound,
    resolve_implementation_selection,
)
from kogwistar.json_types import JsonObject, JsonValue

from .base_runtime import (
    BaseRuntime,
    _ChildRunResult,
    apply_state_update_inplace,
    validate_initial_state,
)
from .checkpoint_state import decode_checkpoint_state
from .contract import CancellationChecker, Predicate
from .design import validate_workflow_design
from .executor import TerminalStatus, WorkflowExecutor
from .models import (
    RunFailure,
    RunSuspended,
    RunSuccess,
    StepRunResult,
    WorkflowEdge,
    WorkflowInvocationRequest,
    WorkflowNode,
    WorkflowRunNode,
    WorkflowState,
    WorkflowStepExecNode,
)
from .native_contracts import join_arrival_result, successor_plan
from .join_state import (
    JoinToken,
    JoinWaiter,
    RuntimeJoinSnapshot,
    restore_runtime_join_snapshot,
)
from .runtime import (
    RunResult,
    StepContext,
    _compute_may_reach_join_bitsets,
    derive_child_authority_context,
    sink_observes_otel,
)
from .runtime import (
    WorkflowRuntime as ThreadedWorkflowRuntime,
)
from .run_ownership import RunOwnership
from .telemetry import EventEmitter, EventSink, TraceContext
from .step_context import (
    LaneMessageEventSinkLike,
    LaneMessageSenderLike,
    RouteDecision,
)
from .join_topology import _iter_bits

# Compatibility anchor for tests and internal helper wiring.
WorkflowRuntime = ThreadedWorkflowRuntime

if TYPE_CHECKING:
    from ..engine_core.engine import GraphKnowledgeEngine

SyncStepFn: TypeAlias = Callable[[StepContext], StepRunResult]
AsyncStepFn: TypeAlias = Callable[[StepContext], Awaitable[StepRunResult]]
AsyncCompatibleStepFn: TypeAlias = Callable[
    [StepContext], StepRunResult | Awaitable[StepRunResult]
]


class AsyncStepResolver(Protocol):
    """Resolve workflow operations to sync or awaitable step handlers."""

    def __call__(self, op: str) -> AsyncCompatibleStepFn: ...


class SyncCompatibleStepResolver(Protocol):
    """Resolver surface accepted by the sync adapter."""

    def __call__(self, op: str) -> AsyncCompatibleStepFn: ...


_CANCEL_REQUESTED_CTX: contextvars.ContextVar[CancellationChecker | None] = (
    contextvars.ContextVar("kogwistar_async_cancel_requested", default=None)
)


def _as_sync_step_fn(fn: AsyncCompatibleStepFn) -> SyncStepFn:
    """Adapt step handler to sync callable expected by WorkflowRuntime.

    If handler returns an awaitable, execute it on a short-lived event loop in
    worker thread context.
    """

    def _wrapped(ctx: StepContext) -> StepRunResult:
        out = fn(ctx)
        if inspect.isawaitable(out):

            async def _await_result(
                awaitable: Awaitable[StepRunResult],
            ) -> StepRunResult:
                return await awaitable

            return asyncio.run(_await_result(out))
        return out

    return _wrapped


class _SyncResolverAdapter:
    """Preserve resolver metadata while adapting handlers for sync runtime.

    WorkflowRuntime reads resolver attributes like `nested_ops` and
    `_state_schema`. This adapter proxies those attributes from the original
    resolver and only adapts the call result shape (awaitable -> concrete).
    """

    def __init__(self, resolver: SyncCompatibleStepResolver) -> None:
        self._resolver = resolver
        self.nested_ops = getattr(resolver, "nested_ops", set())
        self._state_schema = getattr(resolver, "_state_schema", {})

    def close_sandbox_run(self, run_id: str) -> None:
        close_run = getattr(self._resolver, "close_sandbox_run", None)
        if callable(close_run):
            close_run(run_id)

    def __call__(self, op: str) -> SyncStepFn:
        return _as_sync_step_fn(self._resolver(op))


class AsyncWorkflowRuntime(BaseRuntime[AsyncStepResolver], WorkflowExecutor):
    """Async workflow runtime backed by the native asyncio scheduler."""

    def __init__(
        self,
        *,
        workflow_engine: GraphKnowledgeEngine,
        conversation_engine: GraphKnowledgeEngine,
        step_resolver: AsyncStepResolver,
        predicate_registry: dict[str, Predicate],
        checkpoint_every_n_steps: int = 1,
        max_workers: int = 4,
        transaction_mode: str | None = None,
        trace: bool = True,
        events: EventEmitter | None = None,
        sink: EventSink | None = None,
        cancel_requested: CancellationChecker | None = None,
        lane_message_sender: LaneMessageSenderLike | None = None,
        lane_message_event_sink: LaneMessageEventSinkLike | None = None,
        fast_trace_persistence: bool | None = None,
        experimental_native_scheduler: bool = True,
        max_nested_workflow_depth: int = 8,
    ) -> None:
        self._implementation_selection_snapshot: ImplementationSelectionSnapshot = (
            resolve_implementation_selection(workflow_engine, conversation_engine)
        )
        self._raw_step_resolver = step_resolver
        self.step_resolver = step_resolver
        self._predicate_registry = predicate_registry
        self.predicate_registry = predicate_registry
        self._workflow_engine = workflow_engine
        self._conversation_engine = conversation_engine
        self.workflow_engine = workflow_engine
        self.conversation_engine = conversation_engine
        self.max_workers = max_workers
        self.max_nested_workflow_depth = max(0, int(max_nested_workflow_depth))
        self.cancel_requested = cancel_requested
        self.lane_message_sender = lane_message_sender
        self.lane_message_event_sink = lane_message_event_sink
        self.experimental_native_scheduler = bool(experimental_native_scheduler)
        if not self.experimental_native_scheduler:
            raise ValueError(
                "AsyncWorkflowRuntime only supports the native async scheduler"
            )
        self._resolver_adapter = _SyncResolverAdapter(step_resolver)

        self._sync_runtime = WorkflowRuntime(
            workflow_engine=workflow_engine,
            conversation_engine=conversation_engine,
            step_resolver=self._resolver_adapter,
            predicate_registry=predicate_registry,
            checkpoint_every_n_steps=checkpoint_every_n_steps,
            max_workers=max_workers,
            transaction_mode=transaction_mode,
            trace=trace,
            events=events,
            sink=sink,
            cancel_requested=cancel_requested,
            lane_message_sender=lane_message_sender,
            lane_message_event_sink=lane_message_event_sink,
            fast_trace_persistence=fast_trace_persistence,
            max_nested_workflow_depth=self.max_nested_workflow_depth,
        )
        # Contract anchors for tests/docs: async runtime reuses sync runtime context/result shape.
        self.step_context_type = StepContext
        self.step_result_type = StepRunResult
        self.terminal_status_values: set[TerminalStatus] = {
            "succeeded",
            "failure",
            "cancelled",
            "suspended",
        }

    @property
    def sync_runtime(self) -> ThreadedWorkflowRuntime:
        return self._sync_runtime

    @implementation_selection_bound
    @sqlite_execution_bound("workflow_engine", "conversation_engine")
    async def run(
        self,
        *,
        workflow_id: str,
        conversation_id: str,
        turn_node_id: str,
        initial_state: WorkflowState,
        run_id: str | None = None,
        cache_dir: str | None = None,
        _resume_step_seq: int | None = None,
        _resume_last_exec_node: WorkflowStepExecNode | WorkflowRunNode | None = None,
        _run_metadata: Mapping[str, JsonValue] | None = None,
        _trace_context: TraceContext | None = None,
        _authority_context: Mapping[str, Any] | None = None,
        _run_owner_id: str | None = None,
    ) -> RunResult:
        if (
            _authority_context is not None
            and "effective_capabilities" in _authority_context
        ):
            initial_state["effective_capabilities"] = list(
                _authority_context.get("effective_capabilities", ())
            )
        from .rust_runtime_authority import (
            run_with_rust_authority_async,
            rust_runtime_authority_selected,
            validate_rust_run_context,
        )

        if rust_runtime_authority_selected():
            validate_rust_run_context(
                run_metadata=_run_metadata,
            )
            if _resume_step_seq is not None or _resume_last_exec_node is not None:
                raise NotImplementedError(
                    "Rust async authority does not support ordinary checkpoint "
                    "continuation; use the versioned Rust resume contract"
                )
            return await run_with_rust_authority_async(
                self,
                workflow_id=workflow_id,
                conversation_id=conversation_id,
                turn_node_id=turn_node_id,
                initial_state=initial_state,
                run_id=run_id or f"run|{uuid.uuid4()}",
                cache_dir=cache_dir,
                trace_context=_trace_context,
                run_owner_id=_run_owner_id,
            )
        return await self._run_native_async(
            workflow_id=workflow_id,
            conversation_id=conversation_id,
            turn_node_id=turn_node_id,
            initial_state=initial_state,
            run_id=run_id,
            cache_dir=cache_dir,
            run_metadata=_run_metadata,
            trace_context=_trace_context,
            authority_context=_authority_context,
            resume_step_seq=_resume_step_seq,
            resume_last_exec_node=_resume_last_exec_node,
            run_owner_id=_run_owner_id,
        )

    def _resolve_async_step_fn(self, op: str, version: str = "v1") -> AsyncStepFn:
        resolver = self._raw_step_resolver
        resolve_async_version = getattr(resolver, "resolve_async_version", None)
        if callable(resolve_async_version):
            return cast(AsyncStepFn, resolve_async_version(op, version))
        if version != "v1":
            raise KeyError(
                f"resolver cannot verify frozen version {version!r} for op={op!r}"
            )
        resolve_async = getattr(resolver, "resolve_async", None)
        if callable(resolve_async):
            return cast(AsyncStepFn, resolve_async(op))
        fn = resolver(op)
        if inspect.iscoroutinefunction(fn):
            return cast(AsyncStepFn, fn)

        async def _wrapped(ctx: StepContext) -> StepRunResult:
            result = fn(ctx)
            if inspect.isawaitable(result):
                return await result
            return result

        return _wrapped

    def _child_workflow_initial_state(
        self,
        *,
        parent_state: WorkflowState,
        invocation: WorkflowInvocationRequest,
    ) -> WorkflowState:
        return super()._child_workflow_initial_state(
            parent_state=parent_state,
            invocation=invocation,
        )

    def _apply_workflow_invocation_result(
        self,
        *,
        state: WorkflowState,
        invocation: WorkflowInvocationRequest,
        child_result: _ChildRunResult,
    ) -> None:
        super()._apply_workflow_invocation_result(
            state=state,
            invocation=invocation,
            child_result=child_result,
        )

    async def _run_workflow_invocation_async(
        self,
        *,
        invocation: WorkflowInvocationRequest,
        parent_state: WorkflowState,
        conversation_id: str,
        turn_node_id: str,
        parent_run_id: str,
        cache_dir: str | None = None,
        parent_trace_context: TraceContext | None = None,
        parent_authority_context: Mapping[str, Any] | None = None,
    ) -> RunResult:
        wf_design = invocation.workflow_design
        if wf_design is not None:
            if wf_design.workflow_id != invocation.workflow_id:
                raise ValueError(
                    "workflow_design.workflow_id must match workflow_id on the invocation"
                )
            self._persist_workflow_design_artifact(wf_design)

        child_state = self._child_workflow_initial_state(
            parent_state=parent_state,
            invocation=invocation,
        )
        child_authority_context = derive_child_authority_context(
            parent_authority_context, child_state
        )
        plan = self._workflow_invocation_plan(
            invocation=invocation,
            conversation_id=conversation_id,
            turn_node_id=turn_node_id,
            parent_run_id=parent_run_id,
        )
        inherited_cancel = _CANCEL_REQUESTED_CTX.get() or self.cancel_requested

        def _child_cancel_requested(child_id: str) -> bool:
            parent_cancelled = bool(
                inherited_cancel and inherited_cancel(parent_run_id)
            )
            child_cancelled = bool(inherited_cancel and inherited_cancel(child_id))
            return parent_cancelled or child_cancelled

        token = _CANCEL_REQUESTED_CTX.set(_child_cancel_requested)
        child_checkpoint: object | None = None
        try:
            load_terminal_result = getattr(
                self._sync_runtime, "_terminal_run_result", None
            )
            terminal_result: RunResult | None = None
            if callable(load_terminal_result):
                terminal_result = cast(
                    RunResult | None,
                    load_terminal_result(
                        conversation_id=plan["conversation_id"],
                        run_id=plan["child_run_id"],
                    ),
                )
            # A failed child with a durable checkpoint is retryable just like
            # the synchronous invocation path. Successful and cancelled runs
            # remain terminal and idempotent.
            if terminal_result is not None and terminal_result.status == "failure":
                terminal_result = None
            persist_lineage = getattr(
                self._sync_runtime, "_persist_workflow_invocation_lineage", None
            )
            if terminal_result is None:
                latest_checkpoint = getattr(
                    self._sync_runtime, "_latest_checkpoint_for_run", None
                )
                child_checkpoint = (
                    await asyncio.to_thread(
                        latest_checkpoint,
                        conversation_id=plan["conversation_id"],
                        run_id=plan["child_run_id"],
                    )
                    if callable(latest_checkpoint)
                    else None
                )
                persist_run = getattr(self._sync_runtime, "_persist_workflow_run", None)
                if child_checkpoint is None and callable(persist_run):
                    persist_run(
                        conversation_id=plan["conversation_id"],
                        workflow_id=invocation.workflow_id,
                        run_id=plan["child_run_id"],
                        turn_node_id=plan["turn_node_id"],
                        status="planned",
                        run_metadata={
                            "parent_run_id": parent_run_id,
                            "invocation_key": invocation.invocation_key,
                            "result_state_key": plan["result_state_key"],
                        },
                    )
                if callable(persist_lineage):
                    persist_lineage(
                        conversation_id=conversation_id,
                        parent_run_id=parent_run_id,
                        child_run_id=plan["child_run_id"],
                        invocation=invocation,
                        result_state_key=plan["result_state_key"],
                        required=True,
                    )
            if terminal_result is not None:
                child_result = cast(RunResult, terminal_result)
            elif child_checkpoint is not None:
                child_result = await self.resume_from_latest_checkpoint(
                    run_id=plan["child_run_id"],
                    workflow_id=invocation.workflow_id,
                    conversation_id=plan["conversation_id"],
                    turn_node_id=plan["turn_node_id"],
                    cache_dir=cache_dir,
                    _parent_trace_context=parent_trace_context,
                    _parent_authority_context=child_authority_context,
                )
            else:
                child_result = await self.run(
                    workflow_id=invocation.workflow_id,
                    conversation_id=plan["conversation_id"],
                    turn_node_id=plan["turn_node_id"],
                    initial_state=child_state,
                    run_id=plan["child_run_id"],
                    cache_dir=cache_dir,
                    _run_metadata={
                        "parent_run_id": parent_run_id,
                        "invocation_key": invocation.invocation_key,
                        "result_state_key": plan["result_state_key"],
                    },
                    _trace_context=parent_trace_context,
                    _authority_context=child_authority_context,
                )
            if callable(persist_lineage):
                persist_lineage(
                    conversation_id=conversation_id,
                    parent_run_id=parent_run_id,
                    child_run_id=str(child_result.run_id),
                    invocation=invocation,
                    result_state_key=plan["result_state_key"],
                )
            return child_result
        finally:
            _CANCEL_REQUESTED_CTX.reset(token)

    @implementation_selection_bound
    async def resume_from_latest_checkpoint(
        self,
        *,
        run_id: str,
        workflow_id: str,
        conversation_id: str,
        turn_node_id: str,
        cache_dir: str | None = None,
        _parent_trace_context: TraceContext | None = None,
        _parent_authority_context: Mapping[str, Any] | None = None,
    ) -> RunResult:
        """Resume an async run without blocking the event loop.

        Checkpoint storage remains owned by the shared runtime persistence
        seam; execution continues through this async scheduler.
        """
        latest_checkpoint = await asyncio.to_thread(
            self._sync_runtime._latest_checkpoint_for_run,
            conversation_id=conversation_id,
            run_id=str(run_id),
        )
        if latest_checkpoint is None:
            raise ValueError(f"Cannot resume run {run_id}: no checkpoints found.")
        metadata = dict(getattr(latest_checkpoint, "metadata", {}) or {})
        checkpoint_workflow_id = str(metadata.get("workflow_id") or workflow_id)
        if checkpoint_workflow_id != str(workflow_id):
            raise ValueError(
                f"Checkpoint workflow mismatch for {run_id}: "
                f"stored={checkpoint_workflow_id!r} requested={workflow_id!r}"
            )
        state_raw = metadata.get("state_json", {})
        if isinstance(state_raw, str):
            state = json.loads(state_raw)
        elif isinstance(state_raw, dict):
            state = dict(state_raw)
        else:
            raise ValueError(f"Checkpoint state for {run_id} is not a JSON object.")
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint state for {run_id} is not a JSON object.")
        step_seq = int(metadata.get("step_seq") or 0)
        continuation_context = None
        persisted_trace_id = metadata.get("trace_id")
        persisted_span_id = metadata.get("run_execution_span_id")
        if persisted_trace_id and persisted_span_id:
            candidate = TraceContext(
                run_id=str(run_id),
                token_id=str(run_id),
                step_seq=step_seq,
                node_id="resume",
                trace_id=str(persisted_trace_id),
                span_id=str(persisted_span_id),
            )
            if candidate.has_valid_w3c_ids:
                continuation_context = candidate
        if continuation_context is None and _parent_trace_context is not None:
            continuation_context = _parent_trace_context.child_run(
                run_id=str(run_id),
                token_id=str(run_id),
                step_seq=step_seq,
                node_id="resume",
            )
        return await self.run(
            workflow_id=workflow_id,
            conversation_id=conversation_id,
            turn_node_id=turn_node_id,
            initial_state=state,
            run_id=str(run_id),
            cache_dir=cache_dir,
            _resume_step_seq=step_seq + 1,
            _trace_context=continuation_context,
            _authority_context=_parent_authority_context,
        )

    @staticmethod
    def _select_next_edges(
        node: WorkflowNode,
        edges: list[WorkflowEdge],
        state: WorkflowState,
        result: StepRunResult,
        predicate_registry: dict[str, Predicate],
        *,
        nodes: Mapping[str, WorkflowNode] | None = None,
    ) -> list[WorkflowEdge]:
        if not edges:
            return []
        fanout = bool(node.metadata.get("wf_fanout", False))
        computed = BaseRuntime._compute_route_next_shared(
            edges=list(edges),
            state=state,
            last_result=result,
            fanout=fanout,
            predicate_registry=predicate_registry,
            nodes=nodes,
            sort_edges=True,
        )
        return cast(list[WorkflowEdge], list(computed.selected_edges))

    async def _run_native_async(
        self,
        *,
        workflow_id: str,
        conversation_id: str,
        turn_node_id: str,
        initial_state: WorkflowState,
        run_id: str | None,
        cache_dir: str | None,
        run_metadata: Mapping[str, Any] | None = None,
        trace_context: TraceContext | None = None,
        authority_context: Mapping[str, Any] | None = None,
        resume_step_seq: int | None = None,
        resume_last_exec_node: WorkflowStepExecNode | WorkflowRunNode | None = None,
        run_owner_id: str | None = None,
    ) -> RunResult:
        # Keep nested runs aligned with the synchronous runtime without adding
        # an internal capability field to the top-level result state.
        nested_authority_context = (
            authority_context
            if authority_context is not None
            else {"effective_capabilities": ()}
        )
        if resume_step_seq is not None and resume_step_seq < 0:
            raise ValueError("resume_step_seq must be non-negative")
        state: WorkflowState = dict(initial_state)
        requested_run_id = run_id
        run_id = str(run_id or f"run|{uuid.uuid4()}")
        if (
            authority_context is not None
            and "effective_capabilities" in authority_context
        ):
            state["effective_capabilities"] = list(
                authority_context.get("effective_capabilities", ())
            )
        state.setdefault("_wf_invocation_path", [str(workflow_id)])
        state.setdefault("_wf_current_run_id", run_id)
        self.workflow_id = str(workflow_id)
        self.ensure_budget_ledger(
            state,
            ceilings=(
                authority_context.get("budget_limits")
                if authority_context is not None
                else None
            ),
        )
        validate_initial_state(state)
        mq: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=10000)

        ownership: RunOwnership | None = None
        load_terminal_result = getattr(self._sync_runtime, "_terminal_run_result", None)
        claim_run = getattr(self._sync_runtime, "_claim_workflow_run", None)
        if (
            requested_run_id is not None
            and callable(load_terminal_result)
            and callable(claim_run)
        ):
            terminal_result = cast(
                RunResult | None,
                await asyncio.to_thread(
                    load_terminal_result,
                    conversation_id=str(conversation_id),
                    run_id=run_id,
                ),
            )
            if terminal_result is not None and not (
                resume_step_seq is not None
                and terminal_result.status in {"failure", "suspended"}
            ):
                return cast(RunResult, terminal_result)
            ownership = cast(
                RunOwnership | None,
                await asyncio.to_thread(
                    claim_run,
                    conversation_id=str(conversation_id),
                    workflow_id=str(workflow_id),
                    run_id=run_id,
                    owner_id=run_owner_id,
                    allow_resume_takeover=resume_step_seq is not None,
                ),
            )

        start, nodes, adj = validate_workflow_design(
            workflow_engine=self._workflow_engine,
            workflow_id=workflow_id,
            predicate_registry=self._predicate_registry,
            resolver=self._raw_step_resolver,
        )
        run_trace_context = (
            trace_context
            if trace_context is not None
            and str(trace_context.run_id) == str(run_id)
            and (
                trace_context.has_valid_w3c_ids
                or not (
                    getattr(self._sync_runtime, "_otel_sink", None) is not None
                    or sink_observes_otel(getattr(self._sync_runtime, "sink", None))
                )
            )
            else (
                trace_context.child_run(
                    run_id=str(run_id),
                    token_id=str(run_id),
                    step_seq=0,
                    node_id=str(getattr(start, "id", "start")),
                )
                if trace_context is not None
                and (
                    trace_context.has_valid_w3c_ids
                    or not (
                        getattr(self._sync_runtime, "_otel_sink", None) is not None
                        or sink_observes_otel(getattr(self._sync_runtime, "sink", None))
                    )
                )
                else (
                    TraceContext.new_root(
                        run_id=str(run_id),
                        token_id=str(run_id),
                        step_seq=0,
                        node_id=str(getattr(start, "id", "start")),
                        conversation_id=str(conversation_id),
                        turn_node_id=str(turn_node_id),
                    )
                    if (
                        getattr(self._sync_runtime, "_otel_sink", None) is not None
                        or sink_observes_otel(getattr(self._sync_runtime, "sink", None))
                    )
                    else None
                )
            )
        )
        wf_run_root_node: Any | None = None
        persist_workflow_run = getattr(
            self._sync_runtime, "_persist_workflow_run", None
        )
        if callable(persist_workflow_run):
            try:
                wf_run_root_node = persist_workflow_run(
                    conversation_id=str(conversation_id),
                    workflow_id=str(workflow_id),
                    run_id=str(run_id),
                    turn_node_id=str(turn_node_id),
                    status="running",
                    run_metadata=run_metadata,
                    trace_context=run_trace_context,
                )
            except Exception:
                wf_run_root_node = None
        trace_emitter = getattr(self._sync_runtime, "emitter", None)
        emit_event = (
            getattr(trace_emitter, "emit", None) if trace_emitter is not None else None
        )
        if callable(emit_event):
            try:
                emit_event(
                    type="workflow_run_started",
                    ctx=run_trace_context
                    or TraceContext(
                        run_id=str(run_id),
                        token_id=str(run_id),
                        step_seq=0,
                        node_id=str(getattr(start, "id", "start")),
                        attempt=1,
                        conversation_id=str(conversation_id),
                        turn_node_id=str(turn_node_id),
                    ),
                    payload={"workflow_id": str(workflow_id)},
                )
            except Exception:
                pass

        join_merge_nodes: set[str] = set()
        join_waiters: dict[str, list[JoinWaiter]] = {}
        join_is_merge: dict[str, bool] = {}
        for nid, node in nodes.items():
            md = node.metadata
            is_join = bool(md.get("wf_join", False)) or node.op == "join"
            if not is_join:
                continue
            sid = str(nid)
            join_is_merge[sid] = bool(
                md.get("wf_join_is_merge")
                if md.get("wf_join_is_merge") is not None
                else True
            )
            if not join_is_merge[sid]:
                continue
            join_merge_nodes.add(sid)
            join_waiters[sid] = []

        join_node_ids = sorted(join_merge_nodes)
        may_reach_join = (
            _compute_may_reach_join_bitsets(
                node_ids=list(nodes.keys()),
                adj=adj,
                join_ids=join_node_ids,
            )
            if join_node_ids
            else {str(nid): 0 for nid in nodes.keys()}
        )
        join_pos = {jid: idx for idx, jid in enumerate(join_node_ids)}
        join_outstanding: list[int] = [0 for _ in join_node_ids]

        def _inc(mask: int) -> None:
            for bi in _iter_bits(int(mask)):
                join_outstanding[bi] += 1

        def _dec(mask: int) -> None:
            for bi in _iter_bits(int(mask)):
                join_outstanding[bi] -= 1
                if join_outstanding[bi] < 0:
                    join_outstanding[bi] = 0

        def _mask_without_join(mask: int, join_id: str) -> int:
            bi = join_pos.get(str(join_id))
            if bi is None:
                return int(mask)
            return int(mask) & ~(1 << bi)

        def _bit_for_join(join_id: str) -> int:
            bi = join_pos.get(str(join_id))
            return (1 << bi) if bi is not None else 0

        def _rt_join_restore() -> RuntimeJoinSnapshot | None:
            payload = restore_runtime_join_snapshot(
                state,
                join_node_ids,
                allow_legacy_lengths=False,
                allow_single_mask_waiters=False,
            )
            if payload is None:
                return None
            for i in range(
                min(len(join_outstanding), len(payload["join_outstanding"]))
            ):
                join_outstanding[i] = payload["join_outstanding"][i]
            for join_id in join_node_ids:
                join_waiters[join_id] = payload["join_waiters"][join_id]
            return payload

        sem = asyncio.Semaphore(max(1, int(self.max_workers)))
        suspended_tokens: dict[str, tuple[str, int, str, str | None]] = {}
        restored_join = _rt_join_restore()
        if resume_step_seq is not None and not (
            restored_join and restored_join["pending"]
        ):
            raise ValueError(
                f"Cannot resume async workflow run {run_id}: checkpoint has no pending work"
            )
        if restored_join:
            pending: list[tuple[int, int, str, str, str | None]] = [
                (index, int(mask), str(node_id), str(token_id), parent_token_id)
                for index, (node_id, mask, token_id, parent_token_id) in enumerate(
                    restored_join["pending"]
                )
            ]
            suspended_tokens = {
                str(token_id): (
                    str(node_id),
                    int(mask),
                    str(token_id),
                    parent_token_id,
                )
                for node_id, mask, token_id, parent_token_id in restored_join[
                    "suspended"
                ]
            }
        else:
            start_mask = int(may_reach_join.get(str(start.id), 0))
            _inc(start_mask)
            pending = [
                (
                    0,
                    start_mask,
                    str(start.id),
                    str(run_id),
                    None,
                )
            ]
        inflight: set[asyncio.Task] = set()
        inflight_records: dict[asyncio.Task, tuple[int, int, str, str, str | None]] = {}
        seq = int(resume_step_seq or 0)
        dispatch_seq = 0
        status: TerminalStatus = "succeeded"
        run_suspended = bool(suspended_tokens)
        failure_errors: list[str] = []
        last_processed_node_id: str | None = None
        accepted_step_seq = seq - 1
        last_exec_node: Any | None = resume_last_exec_node or wf_run_root_node
        cancel_requested = _CANCEL_REQUESTED_CTX.get() or self.cancel_requested
        ready_completed: list[
            tuple[
                int,
                int,
                int,
                str,
                str,
                str | None,
                StepRunResult,
                TraceContext | None,
                float,
            ]
        ] = []
        next_apply_step_seq = seq

        def _cancel_requested() -> bool:
            return bool(cancel_requested and cancel_requested(str(run_id)))

        async def _run_one(
            item: tuple[int, int, str, str, str | None],
        ) -> tuple[
            int,
            int,
            int,
            str,
            str,
            str | None,
            StepRunResult,
            TraceContext | None,
            float,
        ]:
            nonlocal seq
            launch_seq, mask, node_id, token_id, parent_token_id = item
            node = nodes[node_id]
            step_seq = seq
            seq += 1
            trace_emitter = getattr(self._sync_runtime, "emitter", None)
            ctx = StepContext(
                run_id=run_id,
                workflow_id=str(workflow_id),
                workflow_node_id=str(node_id),
                op=str(node.op),
                op_version=str(getattr(node, "version", "v1") or "v1"),
                token_id=str(token_id),
                attempt=1,
                step_seq=int(step_seq),
                conversation_id=str(conversation_id),
                turn_node_id=str(turn_node_id),
                trace_context=(
                    run_trace_context.child_span(
                        token_id=str(token_id),
                        step_seq=int(step_seq),
                        node_id=str(node_id),
                    )
                    if run_trace_context is not None
                    else None
                ),
                state=state,
                message_queue=mq,
                lane_message_sender=getattr(
                    self._sync_runtime, "lane_message_sender", None
                ),
                lane_message_event_sink=getattr(
                    self._sync_runtime, "lane_message_event_sink", None
                ),
                events=trace_emitter,
                cache_dir=cache_dir,
                authority_context=nested_authority_context,
            )
            fn = self._resolve_async_step_fn(
                str(node.op), str(getattr(node, "version", "v1") or "v1")
            )
            should_step_uow = getattr(self._sync_runtime, "_should_step_uow", None)
            maybe_step_uow = getattr(self._sync_runtime, "_maybe_step_uow", None)
            try:
                use_step_uow = bool(
                    callable(should_step_uow) and should_step_uow(str(node.op), state)
                )
            except Exception:
                use_step_uow = False
            uow_ctx: ContextManager[Any] = (
                cast(ContextManager[Any], maybe_step_uow())
                if use_step_uow and callable(maybe_step_uow)
                else nullcontext()
            )
            started_at = time.perf_counter()
            trace_status = "ok"
            out: StepRunResult = RunFailure(
                conversation_node_id=None,
                status="failure",
                errors=["step execution did not return a result"],
                state_update=[],
            )
            bridge_summary: JsonObject | None = None
            if trace_emitter is not None:
                step_started = getattr(trace_emitter, "step_started", None)
                if callable(step_started):
                    try:
                        step_started(ctx.trace_ctx)
                    except Exception:
                        pass
            async with sem:
                try:
                    with capture_rust_bridge_calls() as bridge_trace:
                        try:
                            with uow_ctx:
                                out = await fn(ctx)
                        finally:
                            snapshot = bridge_trace.snapshot()
                            if snapshot["ffi_calls"]:
                                bridge_summary = snapshot
                except Exception as exc:
                    trace_status = "failure"
                    out = RunFailure(
                        conversation_node_id=None,
                        status="failure",
                        errors=[str(exc)],
                        state_update=[],
                    )
                finally:
                    if trace_emitter is not None:
                        step_completed = getattr(trace_emitter, "step_completed", None)
                        if callable(step_completed):
                            out_status = str(out.status or trace_status)
                            if out_status in {"success", "succeeded"}:
                                out_status = "ok"
                            try:
                                step_completed(
                                    ctx.trace_ctx,
                                    status=out_status,
                                    duration_ms=max(
                                        0,
                                        int((time.perf_counter() - started_at) * 1000),
                                    ),
                                    extra=(
                                        {"rust_bridge": bridge_summary}
                                        if bridge_summary is not None
                                        else None
                                    ),
                                )
                            except Exception:
                                pass
            return (
                launch_seq,
                step_seq,
                mask,
                node_id,
                token_id,
                parent_token_id,
                out,
                ctx.trace_ctx,
                float(time.perf_counter()),
            )

        def _apply_run_result(
            target_state: WorkflowState, result: StepRunResult
        ) -> None:
            apply_state_update_inplace(
                target_state,
                list(result.state_update or []),
                result.update,
                state_schema=getattr(self._resolver_adapter, "_state_schema", None),
            )

        def _persist_rt_join_snapshot() -> None:
            snapshot: RuntimeJoinSnapshot = {
                "join_node_ids": list(join_node_ids),
                "join_outstanding": list(join_outstanding),
                "join_waiters": {
                    jid: [
                        (
                            int(mask),
                            str(token_id),
                            (
                                str(parent_token_id)
                                if parent_token_id is not None
                                else None
                            ),
                        )
                        for mask, token_id, parent_token_id in join_waiters.get(jid, [])
                    ]
                    for jid in join_node_ids
                },
                "pending": [
                    (
                        str(nid),
                        int(mask),
                        str(token_id),
                        (str(parent_token_id) if parent_token_id is not None else None),
                    )
                    for launch_seq, mask, nid, token_id, parent_token_id in list(
                        pending
                    )
                    + list(inflight_records.values())
                ],
                "suspended": [
                    (
                        str(nid),
                        int(mask),
                        str(token_id),
                        (str(parent_token_id) if parent_token_id is not None else None),
                    )
                    for nid, mask, token_id, parent_token_id in suspended_tokens.values()
                ],
            }
            state["_rt_join"] = snapshot

        def _persist_step_exec_compat(**kwargs: object) -> object | None:
            persist = getattr(self._sync_runtime, "_persist_step_exec", None)
            if callable(persist):
                return persist(**kwargs)
            return None

        def _persist_checkpoint_compat(**kwargs: object) -> object | None:
            persist = getattr(self._sync_runtime, "_persist_checkpoint", None)
            if callable(persist):
                return persist(**kwargs)
            return None

        def _maybe_persist_checkpoint(
            *, step_seq: int, state: WorkflowState, last_exec_node: object | None
        ) -> None:
            interval = max(
                1, int(getattr(self._sync_runtime, "checkpoint_every_n_steps", 1))
            )
            if (int(step_seq) % interval) != 0:
                return
            _persist_checkpoint_compat(
                conversation_id=str(conversation_id),
                workflow_id=str(workflow_id),
                run_id=str(run_id),
                step_seq=int(step_seq),
                state=state,
                last_exec_node=last_exec_node,
            )

        async def _renew_run_ownership() -> None:
            nonlocal ownership
            if ownership is None:
                return
            ownership = await asyncio.to_thread(
                self._sync_runtime._renew_workflow_run,
                conversation_id=str(conversation_id),
                run_id=str(run_id),
                ownership=ownership,
            )

        async def _cancel_and_drain_inflight(tasks: set[asyncio.Task]) -> None:
            if not tasks:
                return
            for t in list(tasks):
                t.cancel()
            await asyncio.gather(*list(tasks), return_exceptions=True)
            tasks.clear()
            inflight_records.clear()

        async def _apply_completed_result(
            item: tuple[
                int,
                int,
                int,
                str,
                str,
                str | None,
                StepRunResult,
                TraceContext | None,
                float,
            ],
        ) -> None:
            nonlocal status, failure_errors, last_processed_node_id
            nonlocal accepted_step_seq, last_exec_node, run_suspended, dispatch_seq

            (
                _launch_seq,
                _step_seq,
                mask,
                node_id,
                token_id,
                parent_token_id,
                out,
                step_trace_context,
                _completed_at,
            ) = item
            if not node_id:
                return
            await _renew_run_ownership()
            accepted_step_seq = max(accepted_step_seq, int(_step_seq))
            last_processed_node_id = str(node_id)
            step_exec_node: Any | None = last_exec_node
            child_failed = False

            invocations = (
                out.workflow_invocations if isinstance(out, RunSuccess) else []
            )
            for invocation in invocations:
                child_result = await self._run_workflow_invocation_async(
                    invocation=invocation,
                    parent_state=state,
                    conversation_id=str(conversation_id),
                    turn_node_id=str(turn_node_id),
                    parent_run_id=str(run_id),
                    cache_dir=cache_dir,
                    parent_trace_context=run_trace_context,
                    parent_authority_context=nested_authority_context,
                )
                child_status = child_result.status
                if child_status != "succeeded":
                    if child_status == "cancelled" and _cancel_requested():
                        status = "cancelled"
                        failure_errors = ["Run cancelled"]
                        out = RunFailure(
                            conversation_node_id=None,
                            status="failure",
                            errors=["Run cancelled"],
                            state_update=[],
                        )
                    else:
                        status = "failure"
                        failure_errors = [
                            "Nested workflow "
                            f"{invocation.workflow_id!r} "
                            f"returned status {child_status!r}"
                        ]
                        out = RunFailure(
                            conversation_node_id=None,
                            status="failure",
                            errors=list(failure_errors),
                            state_update=[],
                        )
                    pending.clear()
                    await _cancel_and_drain_inflight(inflight)
                    child_failed = True
                    break
                self._apply_workflow_invocation_result(
                    state=state,
                    invocation=invocation,
                    child_result=child_result,
                )
            if status != "succeeded":
                _persist_rt_join_snapshot()
                step_exec_node = _persist_step_exec_compat(
                    conversation_id=str(conversation_id),
                    workflow_id=str(workflow_id),
                    run_id=str(run_id),
                    step_seq=int(_step_seq),
                    workflow_node_id=str(node_id),
                    op=str(nodes[node_id].op),
                    status=(
                        "suspended"
                        if out.status == "suspended"
                        else "failure"
                        if out.status == "failure"
                        else "ok"
                    ),
                    duration_ms=0,
                    result=out,
                    state=state,
                    token_id=str(token_id),
                    parent_token_id=parent_token_id,
                    join_mask=int(mask),
                    last_exec_node=last_exec_node,
                    trace_context=step_trace_context,
                )
                if child_failed:
                    _maybe_persist_checkpoint(
                        step_seq=int(_step_seq),
                        state=state,
                        last_exec_node=step_exec_node,
                    )
                return

            _apply_run_result(state, out)

            step_exec_node = _persist_step_exec_compat(
                conversation_id=str(conversation_id),
                workflow_id=str(workflow_id),
                run_id=str(run_id),
                step_seq=int(_step_seq),
                workflow_node_id=str(node_id),
                op=str(nodes[node_id].op),
                status=(
                    "suspended"
                    if out.status == "suspended"
                    else "failure"
                    if out.status == "failure"
                    else "ok"
                ),
                duration_ms=0,
                result=out,
                state=state,
                token_id=str(token_id),
                parent_token_id=parent_token_id,
                join_mask=int(mask),
                last_exec_node=last_exec_node,
                trace_context=step_trace_context,
            )
            last_exec_node = step_exec_node

            if out.status == "failure":
                status = "failure"
                failure_errors = list(out.errors)
                pending.clear()
                await _cancel_and_drain_inflight(inflight)
                _dec(int(mask))
                _persist_rt_join_snapshot()
                _maybe_persist_checkpoint(
                    step_seq=int(_step_seq),
                    state=state,
                    last_exec_node=step_exec_node,
                )
                return

            if out.status == "suspended":
                run_suspended = True
                wait_reason = out.wait_reason
                if wait_reason:
                    state["wait_reason"] = str(wait_reason)
                suspended_tokens[str(token_id)] = (
                    str(node_id),
                    int(mask),
                    str(token_id),
                    parent_token_id,
                )
                _persist_rt_join_snapshot()
                _maybe_persist_checkpoint(
                    step_seq=int(_step_seq),
                    state=state,
                    last_exec_node=step_exec_node,
                )
                return

            node = nodes[node_id]
            if bool(node.metadata.get("wf_terminal", False)):
                _dec(int(mask))
                _persist_rt_join_snapshot()
                _maybe_persist_checkpoint(
                    step_seq=int(_step_seq),
                    state=state,
                    last_exec_node=step_exec_node,
                )
                return

            next_edges = self._select_next_edges(
                nodes[node_id],
                list(adj.get(node_id, [])),
                state,
                out,
                self._predicate_registry,
                nodes=nodes,
            )
            if not next_edges:
                _dec(int(mask))
                _persist_rt_join_snapshot()
                _maybe_persist_checkpoint(
                    step_seq=int(_step_seq),
                    state=state,
                    last_exec_node=step_exec_node,
                )
                return

            prioritize_next = str(node_id) in join_merge_nodes
            from kogwistar._rust_bridge import (
                runtime_implementation_mode,
                runtime_plan_successors,
            )

            valid_destinations = [
                edge.target_ids[0]
                for edge in next_edges
                if edge.target_ids and edge.target_ids[0]
            ]
            runtime_mode = runtime_implementation_mode()
            successor_payload = {
                "token_id": str(token_id),
                "parent_token_id": parent_token_id,
                "step_seq": int(_step_seq),
                "current_join_mask": int(mask),
                "join_outstanding": list(join_outstanding),
                "successors": [
                    {
                        "node_id": dst,
                        "join_mask": int(may_reach_join.get(dst, 0)),
                    }
                    for dst in valid_destinations
                ],
            }
            native_plan = None
            native_tokens = []
            if runtime_mode == "shadow":
                oracle_outstanding = list(join_outstanding)
                oracle_tokens = []
                for index, successor in enumerate(successor_payload["successors"]):
                    successor_mask = int(successor["join_mask"])
                    if index == 0:
                        for bit in _iter_bits(int(mask) & ~successor_mask):
                            oracle_outstanding[bit] = max(
                                0, oracle_outstanding[bit] - 1
                            )
                        for bit in _iter_bits(successor_mask & ~int(mask)):
                            oracle_outstanding[bit] += 1
                        oracle_token = str(token_id)
                        oracle_parent = parent_token_id
                    else:
                        for bit in _iter_bits(successor_mask):
                            oracle_outstanding[bit] += 1
                        oracle_token = "<spawned>"
                        oracle_parent = str(token_id)
                    oracle_tokens.append(
                        {
                            "node_id": str(successor["node_id"]),
                            "join_mask": successor_mask,
                            "token_id": oracle_token,
                            "parent_token_id": oracle_parent,
                            "spawned": index > 0,
                        }
                    )
                runtime_plan_successors(
                    payload=successor_payload,
                    python_value=cast(
                        JsonObject,
                        {
                            "tokens": cast(JsonValue, oracle_tokens),
                            "join_outstanding": cast(JsonValue, oracle_outstanding),
                        },
                    ),
                )
            elif runtime_mode == "rust":
                native_plan = runtime_plan_successors(payload=successor_payload)
                native_tokens, native_join_outstanding = successor_plan(native_plan)
                join_outstanding[:] = native_join_outstanding

            planned_tokens = (
                native_tokens
                if native_plan is not None
                else [
                    {
                        "node_id": dst,
                        "join_mask": int(may_reach_join.get(dst, 0)),
                        "token_id": str(token_id if idx == 0 else uuid.uuid4()),
                        "parent_token_id": None if idx == 0 else token_id,
                        "spawned": idx > 0,
                    }
                    for idx, dst in enumerate(valid_destinations)
                ]
            )
            for idx, planned in enumerate(planned_tokens):
                dst = str(planned["node_id"])
                next_token = str(planned["token_id"])
                next_parent = planned.get("parent_token_id")
                next_mask = int(planned["join_mask"])
                prioritize_dispatch = bool(prioritize_next)

                if planned["spawned"]:
                    try:
                        mq.put_nowait(
                            {
                                "type": "token.spawn",
                                "parent_token_id": str(token_id),
                                "child_token_id": str(next_token),
                                "from_node_id": str(node_id),
                                "to_node_id": str(dst),
                            }
                        )
                    except queue.Full:
                        pass

                if native_plan is None and idx == 0:
                    leaving = int(mask) & ~int(next_mask)
                    if leaving:
                        _dec(leaving)
                    gained = int(next_mask) & ~int(mask)
                    if gained:
                        _inc(gained)
                elif native_plan is None:
                    _inc(int(next_mask))

                if dst in join_merge_nodes:
                    waiters = join_waiters.setdefault(dst, [])
                    join_idx = join_pos.get(dst)
                    if runtime_mode == "rust" and join_idx is not None:
                        from kogwistar._rust_bridge import runtime_apply_join_arrival

                        native_join = join_arrival_result(
                            runtime_apply_join_arrival(
                                payload={
                                    "join_index": int(join_idx),
                                    "join_outstanding": list(join_outstanding),
                                    "waiters": [
                                        {
                                            "join_mask": int(waiter_mask),
                                            "token_id": str(waiter_token),
                                            "parent_token_id": waiter_parent,
                                        }
                                        for waiter_mask, waiter_token, waiter_parent in waiters
                                    ],
                                    "arrival": {
                                        "join_mask": int(next_mask),
                                        "token_id": str(next_token),
                                        "parent_token_id": next_parent,
                                    },
                                    "merge": True,
                                }
                            )
                        )
                        join_outstanding[:] = native_join["join_outstanding"]
                        waiters[:] = [
                            (
                                int(waiter["join_mask"]),
                                str(waiter["token_id"]),
                                waiter.get("parent_token_id"),
                            )
                            for waiter in native_join["waiters"]
                        ]
                        released = native_join.get("released")
                        _persist_rt_join_snapshot()
                        if released is None:
                            continue
                        next_mask = int(released["join_mask"])
                        next_token = str(released["token_id"])
                        next_parent = released.get("parent_token_id")
                    else:
                        join_bit = _bit_for_join(dst)
                        if int(next_mask) & join_bit:
                            _dec(join_bit)
                            next_mask = _mask_without_join(int(next_mask), dst)
                        waiters.append((int(next_mask), str(next_token), next_parent))
                        _persist_rt_join_snapshot()
                        if join_idx is None or join_outstanding[join_idx] != 0:
                            continue
                        merged_mask = int(waiters[0][0])
                        next_token, next_parent = waiters[0][1], waiters[0][2]
                        for waiter_mask, _tok, _parent in waiters:
                            _dec(int(waiter_mask))
                        for waiter_mask, _tok, _parent in waiters[1:]:
                            merged_mask &= int(waiter_mask)
                        _inc(int(merged_mask))
                        waiters.clear()
                        next_mask = int(merged_mask)
                    prioritize_dispatch = True
                    _persist_rt_join_snapshot()

                dispatch_seq += 1
                pending_item = (
                    dispatch_seq,
                    int(next_mask),
                    str(dst),
                    str(next_token),
                    next_parent,
                )
                if prioritize_dispatch:
                    pending.insert(0, pending_item)
                else:
                    pending.append(pending_item)

            _persist_rt_join_snapshot()

        while pending or inflight:
            if _cancel_requested():
                status = "cancelled"
                _persist_rt_join_snapshot()
                pending.clear()
                await _cancel_and_drain_inflight(inflight)
                break

            queued = [
                (str(node_id), int(mask), str(token_id), parent_token_id)
                for _launch_seq, mask, node_id, token_id, parent_token_id in pending
            ]
            tick = self._runtime_scheduler_tick(
                pending=queued,
                inflight=len(inflight),
                max_workers=self.max_workers,
                cancelling=False,
            )
            for _ in tick["dispatch"]:
                item = pending.pop(0)
                task = asyncio.create_task(_run_one(item))
                inflight.add(task)
                inflight_records[task] = item

            if not inflight:
                break

            done, inflight = await asyncio.wait(
                inflight, return_when=asyncio.FIRST_COMPLETED
            )

            if _cancel_requested():
                status = "cancelled"
                _persist_rt_join_snapshot()
                pending.clear()
                await _cancel_and_drain_inflight(inflight)
                break

            completed: list[
                tuple[
                    int,
                    int,
                    int,
                    str,
                    str,
                    str | None,
                    StepRunResult,
                    TraceContext | None,
                    float,
                ]
            ] = []
            for task in done:
                item = inflight_records.pop(task, None)
                if task.cancelled() or item is None:
                    continue
                try:
                    completed.append(task.result())
                except asyncio.CancelledError:
                    continue
                except Exception as exc:
                    status = "failure"
                    failure_errors = [str(exc)]
                    pending.clear()
                    await _cancel_and_drain_inflight(inflight)
                    completed.append(
                        (
                            -1,
                            -1,
                            0,
                            "",
                            "",
                            None,
                            RunFailure(
                                conversation_node_id=None,
                                state_update=[],
                                errors=[str(exc)],
                            ),
                            None,
                            float(time.perf_counter()),
                        )
                    )
                    break

            # Merge in dispatch order, not completion order.
            # Keeps shared-state updates deterministic when sibling tasks finish out of order.
            completed.sort(key=lambda item: (int(item[1]), int(item[0])))
            ready_completed.extend(completed)
            ready_completed.sort(key=lambda item: (int(item[1]), int(item[0])))

            while ready_completed and int(ready_completed[0][1]) == next_apply_step_seq:
                item = ready_completed.pop(0)
                await _apply_completed_result(item)
                next_apply_step_seq += 1
                if status != "succeeded":
                    ready_completed.clear()
                    break
            _maybe_persist_checkpoint(
                step_seq=int(accepted_step_seq if accepted_step_seq >= 0 else 0),
                state=state,
                last_exec_node=last_exec_node,
            )

            if status != "succeeded":
                break

        if status == "succeeded" and run_suspended and suspended_tokens:
            status = "suspended"

        last_exec_node_id = (
            str(last_exec_node.safe_get_id())
            if last_exec_node is not None and hasattr(last_exec_node, "safe_get_id")
            else last_processed_node_id
        )

        if status != "succeeded":
            await _cancel_and_drain_inflight(inflight)
            if status == "cancelled":
                persist_cancelled = getattr(
                    self._sync_runtime, "_persist_cancelled_terminal", None
                )
                if callable(persist_cancelled):
                    try:
                        persist_cancelled(
                            conversation_id=str(conversation_id),
                            workflow_id=str(workflow_id),
                            run_id=str(run_id),
                            accepted_step_seq=int(accepted_step_seq),
                            cancel_info={
                                "source": "native_async",
                                "node_id": last_exec_node_id,
                                "seq": accepted_step_seq,
                                "watermark": None,
                            },
                            last_processed_node_id=last_exec_node_id,
                        )
                    except Exception:
                        pass
            elif status == "failure":
                persist_failed = getattr(
                    self._sync_runtime, "_persist_failed_terminal", None
                )
                if callable(persist_failed):
                    try:
                        persist_failed(
                            conversation_id=str(conversation_id),
                            workflow_id=str(workflow_id),
                            run_id=str(run_id),
                            accepted_step_seq=int(accepted_step_seq),
                            errors=list(failure_errors),
                            last_processed_node_id=last_exec_node_id,
                        )
                    except Exception:
                        pass
            elif status == "suspended":
                persist_suspended = getattr(
                    self._sync_runtime, "_persist_suspended_terminal", None
                )
                if callable(persist_suspended):
                    try:
                        persist_suspended(
                            conversation_id=str(conversation_id),
                            workflow_id=str(workflow_id),
                            run_id=str(run_id),
                            accepted_step_seq=int(accepted_step_seq),
                            last_processed_node_id=last_exec_node_id,
                        )
                    except Exception:
                        pass
        else:
            persist_completed = getattr(
                self._sync_runtime, "_persist_completed_terminal", None
            )
            if callable(persist_completed):
                try:
                    persist_completed(
                        conversation_id=str(conversation_id),
                        workflow_id=str(workflow_id),
                        run_id=str(run_id),
                        accepted_step_seq=int(accepted_step_seq),
                        last_processed_node_id=last_exec_node_id,
                    )
                except Exception:
                    pass
        terminal_event_type = {
            "succeeded": "workflow_run_completed",
            "failure": "workflow_run_failed",
            "cancelled": "workflow_run_cancelled",
            "suspended": "workflow_run_suspended",
        }.get(status)
        if terminal_event_type is not None and callable(emit_event):
            try:
                terminal_context = (
                    run_trace_context.child_span(
                        token_id=str(run_id),
                        step_seq=max(0, int(accepted_step_seq)),
                        node_id="run",
                    )
                    if run_trace_context is not None
                    else TraceContext(
                        run_id=str(run_id),
                        token_id=str(run_id),
                        step_seq=max(0, int(accepted_step_seq)),
                        node_id="run",
                        attempt=1,
                        conversation_id=str(conversation_id),
                        turn_node_id=str(turn_node_id),
                    )
                )
                terminal_payload: dict[str, Any] = {"workflow_id": str(workflow_id)}
                if status == "failure":
                    terminal_payload["errors"] = [
                        str(error)[-4_000:] for error in failure_errors
                    ]
                emit_event(
                    type=terminal_event_type,
                    ctx=terminal_context,
                    payload=terminal_payload,
                )
            except Exception:
                pass
        if status != "cancelled":
            _persist_rt_join_snapshot()

        if ownership is not None and status in {"failure", "suspended"}:
            has_checkpoint = status == "suspended"
            if status == "failure":
                has_checkpoint = (
                    await asyncio.to_thread(
                        self._sync_runtime._latest_checkpoint_for_run,
                        conversation_id=str(conversation_id),
                        run_id=str(run_id),
                    )
                    is not None
                )
            if has_checkpoint:
                await asyncio.to_thread(
                    self._sync_runtime._release_workflow_run_for_resume,
                    conversation_id=str(conversation_id),
                    run_id=str(run_id),
                    ownership=ownership,
                )

        return RunResult(
            run_id=run_id,
            final_state=state,
            mq=mq,
            status=status,
            errors=list(failure_errors),
        )

    def run_sync(
        self,
        *,
        workflow_id: str,
        conversation_id: str,
        turn_node_id: str,
        initial_state: WorkflowState,
        run_id: str | None = None,
        cache_dir: str | None = None,
        _resume_step_seq: int | None = None,
        _resume_last_exec_node: WorkflowStepExecNode | WorkflowRunNode | None = None,
    ) -> RunResult:
        raise NotImplementedError(
            "AsyncWorkflowRuntime.run_sync() is removed; use async run()"
        )

    @implementation_selection_bound
    @sqlite_execution_bound("workflow_engine", "conversation_engine")
    async def resume_run(
        self,
        *,
        run_id: str,
        suspended_node_id: str,
        suspended_token_id: str,
        client_result: StepRunResult,
        workflow_id: str,
        conversation_id: str,
        turn_node_id: str,
        cache_dir: str | None = None,
    ) -> RunResult:
        """Apply an external result to one suspended token and continue natively."""
        from .rust_runtime_authority import (
            AsyncRustRuntimeAuthority,
            RustRuntimeAuthorityError,
            rust_runtime_authority_selected,
            rust_runtime_authority_url,
        )

        authority_url = rust_runtime_authority_url()
        if rust_runtime_authority_selected():
            if authority_url is None:
                raise RustRuntimeAuthorityError(
                    "Rust runtime authority was selected without a configured URL"
                )
            authority = AsyncRustRuntimeAuthority(
                runtime=self,
                base_url=authority_url,
                cache_dir=cache_dir,
            )
            try:
                return await authority.resume(
                    run_id=str(run_id),
                    suspended_node_id=str(suspended_node_id),
                    suspended_token_id=str(suspended_token_id),
                    client_result=client_result,
                    workflow_id=str(workflow_id),
                    conversation_id=str(conversation_id),
                    turn_node_id=str(turn_node_id),
                )
            finally:
                await authority.aclose()

        checkpoint = await asyncio.to_thread(
            self._sync_runtime._latest_checkpoint_for_run,
            conversation_id=str(conversation_id),
            run_id=str(run_id),
        )
        if checkpoint is None:
            raise ValueError(f"Cannot resume run {run_id}: no checkpoints found.")
        checkpoint_metadata = dict(getattr(checkpoint, "metadata", {}) or {})
        stored_workflow_id = str(checkpoint_metadata.get("workflow_id") or workflow_id)
        if stored_workflow_id != str(workflow_id):
            raise ValueError(
                f"Checkpoint workflow mismatch for {run_id}: "
                f"stored={stored_workflow_id!r} requested={workflow_id!r}"
            )
        state = decode_checkpoint_state(
            checkpoint_metadata.get("state_json"), run_id=str(run_id)
        )
        step_seq = checkpoint_metadata.get("step_seq", 0)
        if isinstance(step_seq, bool) or not isinstance(step_seq, (int, str)):
            raise ValueError(f"Checkpoint step sequence for {run_id} is invalid")
        try:
            step_seq_current = int(step_seq) + 1
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"Checkpoint step sequence for {run_id} is invalid"
            ) from exc
        if step_seq_current < 1:
            raise ValueError(f"Checkpoint step sequence for {run_id} is invalid")

        trace_context: TraceContext | None = None
        persisted_trace_id = checkpoint_metadata.get("trace_id")
        persisted_span_id = checkpoint_metadata.get("run_execution_span_id")
        if persisted_trace_id and persisted_span_id:
            candidate = TraceContext(
                run_id=str(run_id),
                token_id=str(suspended_token_id),
                step_seq=step_seq_current,
                node_id=str(suspended_node_id),
                trace_id=str(persisted_trace_id),
                span_id=str(persisted_span_id),
            )
            if candidate.has_valid_w3c_ids:
                trace_context = candidate

        def _resume_event_context() -> TraceContext:
            if trace_context is not None:
                return trace_context.child_span(
                    token_id=token_id,
                    step_seq=step_seq_current,
                    node_id=node_id,
                )
            return TraceContext(
                run_id=str(run_id),
                token_id=token_id,
                step_seq=step_seq_current,
                node_id=node_id,
                conversation_id=str(conversation_id),
                turn_node_id=str(turn_node_id),
            )

        apply_state_update_inplace(
            state,
            list(client_result.state_update or []),
            client_result.update,
            state_schema=getattr(self._resolver_adapter, "_state_schema", None),
        )
        _start, nodes, adjacency = validate_workflow_design(
            workflow_engine=self._workflow_engine,
            workflow_id=str(workflow_id),
            predicate_registry=self._predicate_registry,
            resolver=self._raw_step_resolver,
        )
        node_id = str(suspended_node_id)
        token_id = str(suspended_token_id)
        node = nodes.get(node_id)
        if node is None:
            raise ValueError(
                f"Suspended workflow node {node_id!r} is not in workflow {workflow_id!r}"
            )

        join_node_ids = sorted(
            str(candidate_id)
            for candidate_id, candidate in nodes.items()
            if bool(candidate.metadata.get("wf_join", False)) or candidate.op == "join"
        )
        may_reach_join = (
            _compute_may_reach_join_bitsets(
                node_ids=[str(candidate_id) for candidate_id in nodes],
                adj=adjacency,
                join_ids=join_node_ids,
            )
            if join_node_ids
            else {str(candidate_id): 0 for candidate_id in nodes}
        )
        snapshot = restore_runtime_join_snapshot(
            state,
            join_node_ids,
            allow_legacy_lengths=True,
            allow_single_mask_waiters=True,
        )
        if snapshot is None:
            raise ValueError(
                f"Cannot resume run {run_id}: checkpoint has no suspended-token frontier"
            )

        pending: list[JoinToken] = list(snapshot["pending"])
        suspended: list[JoinToken] = list(snapshot["suspended"])
        remaining_pending: list[JoinToken] = []
        remaining_suspended: list[JoinToken] = []
        matched: list[JoinToken] = []
        for item in pending:
            (
                matched
                if item[0] == node_id and item[2] == token_id
                else remaining_pending
            ).append(item)
        for item in suspended:
            (
                matched
                if item[0] == node_id and item[2] == token_id
                else remaining_suspended
            ).append(item)
        if len(matched) != 1:
            raise ValueError(
                f"Expected one suspended token {token_id!r} at node {node_id!r}; "
                f"found {len(matched)}"
            )
        _, mask_to_distribute, _, parent_token_id = matched[0]

        ownership = await asyncio.to_thread(
            self._sync_runtime._claim_workflow_run,
            conversation_id=str(conversation_id),
            workflow_id=str(workflow_id),
            run_id=str(run_id),
            allow_resume_takeover=True,
        )

        next_nodes: list[str] = []
        route_decision = RouteDecision(evaluated=[], selected=[])
        if client_result.status != "suspended":
            next_nodes, route_decision = self._sync_runtime._route_next(
                list(adjacency.get(node_id, [])),
                state,
                client_result,
                bool(node.fanout),
                nodes,
            )
        try:
            self._sync_runtime.emitter.emit(
                type="routing_decision",
                ctx=_resume_event_context(),
                payload={
                    "evaluated": list(route_decision.evaluated),
                    "selected": list(route_decision.selected),
                    "next_nodes": list(next_nodes),
                },
            )
        except Exception:
            pass

        join_outstanding = list(snapshot["join_outstanding"])

        def _change_join_count(mask: int, delta: int) -> None:
            for bit in _iter_bits(int(mask)):
                if bit < len(join_outstanding):
                    join_outstanding[bit] = max(0, join_outstanding[bit] + delta)

        resumed_pending = list(remaining_pending)
        resumed_suspended = list(remaining_suspended)
        if client_result.status == "suspended":
            resumed_suspended.append(
                (node_id, int(mask_to_distribute), token_id, parent_token_id)
            )
        elif next_nodes:
            for index, next_node_id in enumerate(next_nodes):
                next_mask = int(may_reach_join.get(str(next_node_id), 0))
                if index == 0:
                    leaving = int(mask_to_distribute) & ~next_mask
                    gained = next_mask & ~int(mask_to_distribute)
                    if leaving:
                        _change_join_count(leaving, -1)
                    if gained:
                        _change_join_count(gained, 1)
                    next_token_id = token_id
                    next_parent = parent_token_id
                else:
                    next_token_id = stable_id(
                        "token_id",
                        f"{token_id}/{step_seq_current}:{index}:{next_node_id}",
                    ).hex
                    next_parent = token_id
                    _change_join_count(next_mask, 1)
                resumed_pending.append(
                    (str(next_node_id), next_mask, next_token_id, next_parent)
                )
        else:
            _change_join_count(int(mask_to_distribute), -1)

        snapshot["pending"] = resumed_pending
        snapshot["suspended"] = resumed_suspended
        snapshot["join_outstanding"] = join_outstanding
        state["_rt_join"] = snapshot

        read_nodes = getattr(self._conversation_engine.read, "get_nodes", None)
        previous_nodes: list[WorkflowStepExecNode | WorkflowRunNode] = []
        if callable(read_nodes):
            previous_nodes = cast(
                list[WorkflowStepExecNode | WorkflowRunNode],
                await asyncio.to_thread(
                    read_nodes,
                    ids=[f"wf_step|{run_id}|{step_seq_current - 1}"],
                    limit=1,
                ),
            )
        if not previous_nodes and callable(read_nodes):
            previous_nodes = cast(
                list[WorkflowStepExecNode | WorkflowRunNode],
                await asyncio.to_thread(read_nodes, ids=[f"wf_run|{run_id}"], limit=1),
            )
        previous_exec_node = previous_nodes[0] if previous_nodes else None
        persist_step_exec = getattr(self._sync_runtime, "_persist_step_exec", None)
        if not callable(persist_step_exec):
            raise RuntimeError(
                "Async resume requires durable workflow-step persistence"
            )
        resumed_exec_node = cast(
            WorkflowStepExecNode,
            await asyncio.to_thread(
                persist_step_exec,
                conversation_id=str(conversation_id),
                workflow_id=str(workflow_id),
                run_id=str(run_id),
                step_seq=step_seq_current,
                workflow_node_id=node_id,
                op="client_sandbox_resume",
                status=(
                    "suspended"
                    if client_result.status == "suspended"
                    else "failure"
                    if client_result.status == "failure"
                    else "ok"
                ),
                duration_ms=0,
                result=client_result,
                state=state,
                token_id=token_id,
                parent_token_id=parent_token_id,
                join_mask=int(mask_to_distribute),
                last_exec_node=previous_exec_node,
            ),
        )
        checkpoint_every = max(
            1, int(getattr(self._sync_runtime, "checkpoint_every_n_steps", 1))
        )
        if step_seq_current % checkpoint_every == 0:
            persist_checkpoint = getattr(
                self._sync_runtime, "_persist_checkpoint", None
            )
            if callable(persist_checkpoint):
                await asyncio.to_thread(
                    persist_checkpoint,
                    conversation_id=str(conversation_id),
                    workflow_id=str(workflow_id),
                    run_id=str(run_id),
                    step_seq=step_seq_current,
                    state=state,
                    last_exec_node=resumed_exec_node,
                    trace_context=trace_context,
                )

        if client_result.status == "suspended":
            try:
                self._sync_runtime.emitter.emit(
                    type="workflow_step_suspended",
                    ctx=_resume_event_context(),
                    payload=(
                        client_result.resume_payload
                        if isinstance(client_result, RunSuspended)
                        else {}
                    ),
                )
            except Exception:
                pass
            if ownership is not None:
                await asyncio.to_thread(
                    self._sync_runtime._release_workflow_run_for_resume,
                    conversation_id=str(conversation_id),
                    run_id=str(run_id),
                    ownership=ownership,
                )
            return RunResult(
                final_state=state,
                run_id=str(run_id),
                mq=queue.Queue(),
                status="suspended",
            )

        if resumed_pending:
            return await self.run(
                workflow_id=str(workflow_id),
                conversation_id=str(conversation_id),
                turn_node_id=str(turn_node_id),
                initial_state=state,
                run_id=str(run_id),
                cache_dir=cache_dir,
                _resume_step_seq=step_seq_current + 1,
                _resume_last_exec_node=resumed_exec_node,
                _trace_context=trace_context,
                _run_owner_id=(ownership.owner_id if ownership is not None else None),
            )

        if resumed_suspended:
            if ownership is not None:
                await asyncio.to_thread(
                    self._sync_runtime._release_workflow_run_for_resume,
                    conversation_id=str(conversation_id),
                    run_id=str(run_id),
                    ownership=ownership,
                )
            return RunResult(
                final_state=state,
                run_id=str(run_id),
                mq=queue.Queue(),
                status="suspended",
            )

        if client_result.status == "failure":
            persist_failed = getattr(
                self._sync_runtime, "_persist_failed_terminal", None
            )
            if callable(persist_failed):
                await asyncio.to_thread(
                    persist_failed,
                    conversation_id=str(conversation_id),
                    workflow_id=str(workflow_id),
                    run_id=str(run_id),
                    accepted_step_seq=step_seq_current,
                    errors=list(client_result.errors),
                    last_processed_node_id=node_id,
                )
            try:
                self._sync_runtime.emitter.emit(
                    type="workflow_run_failed",
                    ctx=_resume_event_context(),
                    payload={
                        "workflow_id": str(workflow_id),
                        "errors": [
                            str(error)[-4_000:] for error in client_result.errors
                        ],
                    },
                )
            except Exception:
                pass
            return RunResult(
                final_state=state,
                run_id=str(run_id),
                mq=queue.Queue(),
                status="failure",
                errors=[str(error) for error in client_result.errors],
            )

        persist_completed = getattr(
            self._sync_runtime, "_persist_completed_terminal", None
        )
        if callable(persist_completed):
            await asyncio.to_thread(
                persist_completed,
                conversation_id=str(conversation_id),
                workflow_id=str(workflow_id),
                run_id=str(run_id),
                accepted_step_seq=step_seq_current,
                last_processed_node_id=node_id,
            )
        try:
            self._sync_runtime.emitter.emit(
                type="workflow_run_completed",
                ctx=_resume_event_context(),
                payload={"workflow_id": str(workflow_id)},
            )
        except Exception:
            pass
        return RunResult(
            final_state=state,
            run_id=str(run_id),
            mq=queue.Queue(),
            status="succeeded",
        )

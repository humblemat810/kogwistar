from __future__ import annotations

import json
import math
import os
import sys
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import import_module
from typing import Any, Protocol, TypeVar, cast

from kogwistar.json_types import JsonObject, JsonValue
from kogwistar.implementation_selection import (
    assert_transaction_entry_allowed,
    implementation_env,
)
from kogwistar.runtime.strict_json import normalize_json_value


class RustExtensionLike(Protocol):
    """JSON-string ABI exposed by the optional native extension.

    Keeping this protocol at the dynamic-import boundary gives the Python
    adapters a checked contract without importing or depending on PyO3 types.
    """

    def api_health(self, payload: str) -> str: ...
    def api_authorize(self, payload: str) -> str: ...
    def api_sse_frame(self, payload: str) -> str: ...
    def api_mcp_result(self, payload: str) -> str: ...
    def api_cli_health(self, payload: str) -> str: ...
    def store_sqlite_json(self, payload: str) -> str: ...
    def store_postgres_json(self, payload: str) -> str: ...
    def store_memory_read_json(self, payload: str) -> str: ...
    def stable_id_json(self, payload: str) -> str: ...
    def canonical_json(self, payload: str) -> str: ...
    def evidence_pack_digest_hash(self, payload: str) -> str: ...
    def metadata_filter_matches(self, payload: str) -> str: ...
    def short_id_transform(self, payload: str) -> str: ...
    def apply_state_update(self, payload: str) -> str: ...
    def workflow_may_reach_join(self, payload: str) -> str: ...
    def workflow_terminal_reachable(self, payload: str) -> str: ...
    def runtime_select_route(self, payload: str) -> str: ...
    def runtime_plan_successors(self, payload: str) -> str: ...
    def runtime_apply_join_arrival(self, payload: str) -> str: ...
    def runtime_decide_retry(self, payload: str) -> str: ...
    def runtime_plan_nested_invocation(self, payload: str) -> str: ...
    def runtime_decide_dispatch(self, payload: str) -> str: ...
    def runtime_decide_budget_suspend(self, payload: str) -> str: ...
    def runtime_scheduler_tick(self, payload: str) -> str: ...
    def canonical_entity_event(self, payload: str) -> str: ...
    def replay_entity_events(self, payload: str) -> str: ...
    def validate_graph_model_family(self, payload: str) -> None: ...
    def round_trip_raw_graph_model_envelope(self, payload: str) -> str: ...
    def graph_model_level_from_root(self, payload: str) -> str | None: ...
    def decode_persistent_graph_model_v2(self, payload: str) -> str: ...
    def project_graph_model_slice(self, payload: str) -> str: ...
    def project_graph_model_slices(self, payload: str) -> str: ...

    def graph_model_capability_profiles(self) -> str: ...


_T = TypeVar("_T")


class RustExtensionUnavailableError(RuntimeError):
    """Raised when a Rust-backed mode is selected without the native extension."""


class RustParityError(RuntimeError):
    """Raised when Python and Rust contract implementations disagree."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class RustBridgeTrace:
    """Request-local counts of actual Python-to-extension calls, never payloads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.ffi_calls = 0
        self.input_bytes = 0
        self.output_bytes = 0
        self.transaction_active_calls = 0
        self.transaction_boundary_calls = 0
        self.calls_by_method: dict[str, int] = {}
        self.calls_by_operation: dict[str, int] = {}

    def record_call(
        self, method: str, args: tuple[object, ...], kwargs: Mapping[str, object]
    ) -> None:
        input_bytes = sum(
            len(value.encode("utf-8"))
            for value in (*args, *kwargs.values())
            if isinstance(value, str)
        )
        active = False
        boundary = False
        operation_kind: str | None = None
        request_payload = (
            args[0]
            if args and isinstance(args[0], str)
            else kwargs.get("payload")
        )
        if method in {"store_sqlite_json", "store_postgres_json"} and isinstance(
            request_payload, str
        ):
            try:
                request = json.loads(request_payload)
            except (TypeError, ValueError):
                request = None
            if isinstance(request, dict):
                active = request.get("transaction_id") is not None
                operation = request.get("operation")
                if isinstance(operation, dict):
                    kind = operation.get("kind")
                    if isinstance(kind, str):
                        operation_kind = kind
                        boundary = kind in {
                            "begin_transaction",
                            "commit_transaction",
                            "rollback_transaction",
                        }
        with self._lock:
            self.ffi_calls += 1
            self.input_bytes += input_bytes
            self.transaction_active_calls += int(active)
            self.transaction_boundary_calls += int(boundary)
            self.calls_by_method[method] = self.calls_by_method.get(method, 0) + 1
            if operation_kind is not None:
                self.calls_by_operation[operation_kind] = (
                    self.calls_by_operation.get(operation_kind, 0) + 1
                )

    def record_result(self, result: object) -> None:
        if isinstance(result, str):
            with self._lock:
                self.output_bytes += len(result.encode("utf-8"))

    def snapshot(self) -> JsonObject:
        with self._lock:
            return {
                "ffi_calls": self.ffi_calls,
                "input_bytes": self.input_bytes,
                "output_bytes": self.output_bytes,
                "transaction_active_calls": self.transaction_active_calls,
                "transaction_boundary_calls": self.transaction_boundary_calls,
                "calls_by_method": dict(self.calls_by_method),
                "calls_by_operation": dict(self.calls_by_operation),
            }


_active_bridge_traces: ContextVar[tuple[RustBridgeTrace, ...]] = ContextVar(
    "kogwistar_rust_bridge_traces", default=()
)


@contextmanager
def capture_rust_bridge_calls() -> Iterator[RustBridgeTrace]:
    """Measure a bridge scope and include its calls in enclosing captures."""
    trace = RustBridgeTrace()
    active = _active_bridge_traces.get()
    token = _active_bridge_traces.set((*active, trace))
    try:
        yield trace
    finally:
        _active_bridge_traces.reset(token)


class _TracingRustExtension:
    def __init__(
        self, extension: RustExtensionLike, traces: tuple[RustBridgeTrace, ...]
    ) -> None:
        self._extension = extension
        self._traces = traces

    def __getattr__(self, name: str) -> Any:
        member = getattr(self._extension, name)
        if not callable(member):
            return member

        def traced(*args: Any, **kwargs: Any) -> Any:
            for trace in self._traces:
                trace.record_call(name, args, kwargs)
            result = member(*args, **kwargs)
            for trace in self._traces:
                trace.record_result(result)
            return result

        return traced


def _rust_json_payload(
    value: object,
    *,
    ensure_ascii: bool = True,
    separators: tuple[str, str] | None = None,
) -> str:
    """Validate the shared JSON value contract before crossing the PyO3 ABI."""
    try:
        normalized = normalize_json_value(value, field="Rust bridge payload")
    except (TypeError, ValueError) as exc:
        raise RustParityError(f"Rust bridge payload violates strict JSON: {exc}") from exc
    return json.dumps(
        normalized,
        ensure_ascii=ensure_ascii,
        separators=separators,
        allow_nan=False,
    )


def _lossless_graph_json_payload(value: JsonObject) -> str:
    """Serialize graph contract envelopes without narrowing Python integers."""

    try:
        normalized = normalize_json_value(
            value,
            field="Rust graph contract payload",
            allow_unbounded_integers=True,
        )
    except (TypeError, ValueError) as exc:
        raise RustParityError(f"Rust graph payload violates strict JSON: {exc}") from exc
    return json.dumps(
        normalized,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


_LOSSLESS_POSTGRES_GRAPH_OPERATIONS = frozenset(
    {
        "graph_mutation",
        "graph_metadata_patch_mutation",
        "graph_delete_mutation",
        "upsert_graph_projection",
        "patch_graph_projection_metadata",
        "graph_projection_records",
        "delete_document_projections_by_source_id",
        "graph_projection_vector_query",
        "graph_projection_vector_query_batch",
    }
)


def _exception_code(exc: BaseException) -> str | None:
    code = getattr(exc, "code", None)
    return code if isinstance(code, str) else None


def _implementation_setting(name: str, *, fallback: str | None = None) -> str:
    value = implementation_env(name)
    if value is None and fallback is not None:
        value = implementation_env(fallback)
    return "python" if value is None else value


def store_sqlite(
    *,
    path: str | os.PathLike[str],
    operation: JsonObject,
    transaction_id: str | None = None,
    reuse_session: bool = False,
) -> JsonValue:
    """Execute stable Phase-3 SQLite JSON ABI against actual database path.

    This is an explicit test/integration bridge. It does not select an authority
    mode and cannot route `EngineSQLite` or `KOGWISTAR_IMPL_META_STORE`.

    `reuse_session` is reserved for a Rust sole-writer facade. Mixed Python /
    Rust callers keep its default so every call observes the latest external
    SQLite commit.
    """
    assert_transaction_entry_allowed()
    engine_sqlite = sys.modules.get("kogwistar.engine_core.engine_sqlite")
    active_connection = (
        getattr(engine_sqlite, "get_active_sqlite_conn", lambda: None)()
        if engine_sqlite is not None
        else None
    )
    active_path = (
        getattr(engine_sqlite, "get_active_sqlite_path", lambda: None)()
        if engine_sqlite is not None
        else None
    )
    requested_path = os.path.abspath(os.fspath(path))
    if active_connection is not None and (
        active_path is None
        or os.path.abspath(os.fspath(active_path)) == requested_path
    ):
        error = RustParityError(
            "Rust SQLite bridge cannot open a second connection inside an active "
            "Python SQLite transaction",
            code="KOGWISTAR_STORE_ACTIVE_PYTHON_TRANSACTION",
        )
        raise error
    raw_kind = operation.get("kind") if isinstance(operation, dict) else ""
    kind = raw_kind if isinstance(raw_kind, str) else ""
    session_key_managed = kind == "open_init"
    context_id = None
    lease = None
    native_enter: Callable[[str, str, bool], tuple[str, object | None]] | None = None
    native_exit: Callable[[str, str, str, bool, bool], None] | None = None
    try:
        if session_key_managed:
            from kogwistar.engine_core.sqlite_context import native_sqlite_enter as native_enter
            from kogwistar.engine_core.sqlite_context import native_sqlite_exit as native_exit

            context_id, lease = native_enter(os.fspath(path), kind, bool(reuse_session))
        extension = _load_extension()
        result = json.loads(
            extension.store_sqlite_json(
                _rust_json_payload(
                    {
                        "path": os.fspath(path),
                        "transaction_id": transaction_id,
                        "reuse_session": bool(reuse_session),
                        "operation": operation,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
        )
        return result
    except RustParityError:
        raise
    except Exception as exc:
        error = RustParityError(
            f"Rust SQLite store operation failed: {exc}",
            code=_exception_code(exc),
        )
        raise error from exc
    finally:
        try:
            if native_exit is not None and context_id is not None:
                native_exit(os.fspath(path), context_id, kind, bool(reuse_session), True)
        finally:
            # PyPy finalization is not refcount-driven, so the one-shot lease
            # returned by native_sqlite_enter must be released explicitly;
            # native_sqlite_exit is a no-op for non-transaction operations.
            if lease is not None:
                lease.release()


def _postgres_dsn_for_rust(dsn: str | None) -> str:
    """Resolve configured DSN and remove SQLAlchemy driver suffix for tokio-postgres."""
    resolved = dsn
    if not resolved:
        for env_name in ("GKE_PG_DSN", "PG_DSN", "DATABASE_URL"):
            resolved = os.getenv(env_name)
            if resolved:
                break
    if not resolved:
        raise ValueError("PostgreSQL DSN required (GKE_PG_DSN, PG_DSN, DATABASE_URL)")
    scheme, separator, rest = resolved.partition("://")
    if separator and scheme.lower().startswith("postgresql+"):
        return f"postgresql://{rest}"
    return resolved


def store_postgres(
    *,
    dsn: str | None = None,
    schema: str,
    operation: JsonObject,
    context_id: str | None = None,
    transaction_id: str | None = None,
) -> JsonValue:
    """Execute Phase-3 PostgreSQL JSON ABI through native Tokio/Postgres store.

    This explicit integration bridge does not select an implementation mode or
    route Python's public Postgres backend. SQLAlchemy DSNs are normalized in
    memory only; errors intentionally do not echo connection credentials.
    """
    assert_transaction_entry_allowed()
    try:
        extension = _load_extension()
        payload = {
            "dsn": _postgres_dsn_for_rust(dsn),
            "schema": schema,
            "context_id": context_id,
            "transaction_id": transaction_id,
            "operation": operation,
        }
        # Graph records and metadata filters preserve Python's arbitrary-
        # precision integers. Other store operations retain the bounded shared
        # Rust JSON contract.
        payload_json = (
            _lossless_graph_json_payload(payload)
            if operation.get("kind") in _LOSSLESS_POSTGRES_GRAPH_OPERATIONS
            else _rust_json_payload(
                payload,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
        return json.loads(
            extension.store_postgres_json(
                payload_json
            )
        )
    except Exception as exc:
        error = RustParityError(
            "Rust PostgreSQL store operation failed",
            code=_exception_code(exc),
        )
        raise error from exc


_MISSING_PYTHON_RESULT = object()


def contract_implementation_mode() -> str:
    mode = _implementation_setting(
        "KOGWISTAR_IMPL_CONTRACTS", fallback="KOGWISTAR_IMPL_MODE"
    ).strip().lower()
    if mode not in {"python", "shadow", "rust"}:
        raise ValueError(
            "KOGWISTAR_IMPL_CONTRACTS must be one of: python, shadow, rust; "
            f"got {mode!r}"
        )
    return mode


def runtime_implementation_mode() -> str:
    mode = _implementation_setting(
        "KOGWISTAR_IMPL_RUNTIME", fallback="KOGWISTAR_IMPL_MODE"
    ).strip().lower()
    if mode not in {"python", "shadow", "rust"}:
        raise ValueError(
            "KOGWISTAR_IMPL_RUNTIME must be one of: python, shadow, rust; "
            f"got {mode!r}"
        )
    return mode


def _store_implementation_mode(*, env_name: str) -> str:
    mode = _implementation_setting(env_name, fallback="KOGWISTAR_IMPL_MODE").strip().lower()
    if mode not in {"python", "shadow", "rust"}:
        raise ValueError(
            f"{env_name} must be one of: python, shadow, rust; got {mode!r}"
        )
    return mode


def graph_store_implementation_mode() -> str:
    """Internal Phase-2 graph-store selector; public backend remains Python-owned."""
    return _store_implementation_mode(env_name="KOGWISTAR_IMPL_GRAPH_STORE")


def meta_store_implementation_mode() -> str:
    """Internal Phase-2 meta-store selector; public meta-store remains Python-owned."""
    return _store_implementation_mode(env_name="KOGWISTAR_IMPL_META_STORE")


def postgres_authority_implementation_mode() -> str:
    """Select coordinated PostgreSQL authority independently from SQLite meta."""
    mode = _implementation_setting("KOGWISTAR_IMPL_POSTGRES_AUTHORITY").strip().lower()
    if mode not in {"python", "rust"}:
        raise ValueError(
            "KOGWISTAR_IMPL_POSTGRES_AUTHORITY must be one of: python, rust; "
            f"got {mode!r}"
        )
    return mode


def server_implementation_mode() -> str:
    mode = _implementation_setting(
        "KOGWISTAR_IMPL_SERVER", fallback="KOGWISTAR_IMPL_MODE"
    ).strip().lower()
    if mode not in {"python", "rust"}:
        raise ValueError(
            "KOGWISTAR_IMPL_SERVER must be one of: python, rust; "
            f"got {mode!r}"
        )
    return mode


def validate_graph_model_family(payload: JsonObject) -> None:
    """Validate a graph-model envelope at the selected contract seam.

    Python mode deliberately does nothing: Pydantic remains authoritative and
    the legacy path has no additional serialization or native-extension cost.
    Shadow and Rust modes require the native validator and fail closed before
    the caller performs an effect.
    """

    if contract_implementation_mode() == "python":
        return
    extension = _load_extension()
    try:
        extension.validate_graph_model_family(
            _lossless_graph_json_payload(payload)
        )
    except Exception as exc:
        raise RustParityError(
            f"Rust graph-model contract validation failed: {exc}"
        ) from exc


def round_trip_raw_graph_model_envelope(payload_json: str) -> str:
    """Validate and forward a graph envelope without materializing JSON values.

    This narrow raw-string path preserves Python arbitrary-precision integer
    tokens. It is intentionally separate from object-based bridge calls, whose
    strict JSON domain remains bounded to Rust's native JSON number range.
    """

    if not isinstance(payload_json, str):
        raise TypeError("raw graph envelope must be supplied as a JSON string")
    extension = _load_extension()
    try:
        return extension.round_trip_raw_graph_model_envelope(payload_json)
    except Exception as exc:
        raise RustParityError(
            f"Rust raw graph-envelope round trip failed: {exc}"
        ) from exc


def graph_model_level_from_root(payload_json: str) -> str | None:
    """Read the exact Python integer level from a raw graph envelope."""

    if not isinstance(payload_json, str):
        raise TypeError("raw graph envelope must be supplied as a JSON string")
    extension = _load_extension()
    try:
        level = extension.graph_model_level_from_root(payload_json)
    except Exception as exc:
        raise RustParityError(
            f"Rust graph-model level extraction failed: {exc}"
        ) from exc
    if level is not None and not isinstance(level, str):
        raise RustParityError("native graph-model level extraction returned an invalid type")
    return level


def decode_persistent_graph_model_v2(payload_json: str) -> JsonObject:
    """Decode a persistent graph entity with lossless hierarchy-level output."""

    if not isinstance(payload_json, str):
        raise TypeError("raw graph envelope must be supplied as a JSON string")
    extension = _load_extension()
    try:
        decoded = json.loads(extension.decode_persistent_graph_model_v2(payload_json))
    except Exception as exc:
        raise RustParityError(
            f"Rust persistent graph-model V2 decode failed: {exc}"
        ) from exc
    if (
        not isinstance(decoded, dict)
        or decoded.get("schema_version") != 2
        or not isinstance(decoded.get("model_class"), str)
        or not isinstance(decoded.get("entity"), dict)
        or decoded.get("level_from_root") is not None
        and not isinstance(decoded.get("level_from_root"), str)
    ):
        raise RustParityError("native persistent graph-model V2 decode returned an invalid shape")
    return cast(JsonObject, decoded)


def project_graph_model_slice(payload: JsonObject) -> JsonObject:
    """Apply an explicit Python-exported slice through the Rust ABI."""

    extension = _load_extension()
    try:
        projected = json.loads(
            extension.project_graph_model_slice(
                _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
            )
        )
    except Exception as exc:
        raise RustParityError(f"Rust graph-model slice projection failed: {exc}") from exc
    if not isinstance(projected, dict):
        raise RustParityError("native graph-model slice projection returned non-object JSON")
    return cast(JsonObject, projected)


def graph_model_capability_profiles() -> list[JsonObject]:
    """Return the native graph capability report for seam diagnostics."""

    extension = _load_extension()
    try:
        profiles = json.loads(extension.graph_model_capability_profiles())
    except Exception as exc:
        raise RustParityError(
            f"native graph capability profile report failed: {exc}"
        ) from exc
    if not isinstance(profiles, list) or not all(
        isinstance(profile, dict) for profile in profiles
    ):
        raise RustParityError("native graph capability profile report must be a list")
    return cast(list[JsonObject], profiles)


def project_graph_model_slices(payloads: list[JsonObject]) -> list[JsonObject]:
    """Project multiple graph envelopes in one native boundary crossing."""

    extension = _load_extension()
    try:
        projected = json.loads(
            extension.project_graph_model_slices(
                _rust_json_payload(payloads, ensure_ascii=False, separators=(",", ":"))
            )
        )
    except Exception as exc:
        raise RustParityError(f"native graph-model slice batch failed: {exc}") from exc
    if not isinstance(projected, list) or not all(isinstance(item, dict) for item in projected):
        raise RustParityError("native graph-model slice batch returned non-object items")
    return cast(list[JsonObject], projected)


def api_health(*, payload: JsonObject, python_value: JsonObject) -> JsonObject:
    """Select Rust health contract while Python transport remains compatible."""
    if server_implementation_mode() == "python":
        return python_value
    extension = _load_extension()
    rust_value = json.loads(
        extension.api_health(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if not isinstance(rust_value, dict):
        raise RuntimeError("native health response returned non-object JSON")
    return cast(JsonObject, rust_value)


def api_authorize(*, roles: list[str], required_roles: list[str]) -> bool:
    extension = _load_extension()
    value = json.loads(
        extension.api_authorize(
            _rust_json_payload(
                {"roles": roles, "required_roles": required_roles},
                separators=(",", ":"),
            )
        )
    )
    return bool(value["allowed"])


def api_sse_frame(
    *, event: str, data: JsonValue, event_id: str | None = None
) -> str:
    extension = _load_extension()
    return str(
        extension.api_sse_frame(
            _rust_json_payload(
                {"event": event, "data": data, "id": event_id},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    )


def api_mcp_result(*, request_id: JsonValue, result: JsonValue) -> JsonObject:
    extension = _load_extension()
    value = json.loads(
        extension.api_mcp_result(
            _rust_json_payload(
                {"id": request_id, "result": result},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    )
    if not isinstance(value, dict):
        raise RuntimeError("native MCP result returned non-object JSON")
    return cast(JsonObject, value)


def api_cli_health(*, payload: JsonObject) -> str:
    extension = _load_extension()
    return str(
        extension.api_cli_health(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )


def _load_extension() -> RustExtensionLike:
    try:
        extension = cast(RustExtensionLike, import_module("kogwistar._rust"))
    except ImportError as exc:
        raise RustExtensionUnavailableError(
            "Rust contract mode requires the kogwistar._rust extension. "
            "Install the 'rust' extra and run 'maturin develop'."
        ) from exc
    traces = _active_bridge_traces.get()
    if not traces:
        return extension
    return cast(RustExtensionLike, _TracingRustExtension(extension, traces))


def _select(
    *, operation: str, python_value: _T | Callable[[], _T], rust_value: _T, mode: str
) -> _T:
    if mode == "shadow":
        python_result = cast(
            _T, python_value() if callable(python_value) else python_value
        )
        if rust_value != python_result:
            raise RustParityError(
                f"Rust parity mismatch for {operation}: "
                f"python={python_result!r}, rust={rust_value!r}"
            )
        return python_result
    return rust_value


def _store_values_equal(python_value: JsonValue, rust_value: JsonValue) -> bool:
    """Compare JSON-only store reads without erasing list order or shape."""
    if isinstance(python_value, float) and isinstance(rust_value, float):
        return math.isclose(python_value, rust_value, rel_tol=1e-6, abs_tol=1e-6)
    if type(python_value) is not type(rust_value):
        return False
    if isinstance(python_value, list) and isinstance(rust_value, list):
        return len(python_value) == len(rust_value) and all(
            _store_values_equal(left, right)
            for left, right in zip(python_value, rust_value, strict=True)
        )
    if isinstance(python_value, dict) and isinstance(rust_value, dict):
        return python_value.keys() == rust_value.keys() and all(
            _store_values_equal(python_value[key], rust_value[key]) for key in python_value
        )
    return python_value == rust_value


def store_memory_read(
    *,
    snapshot: JsonObject,
    operation: JsonObject,
    python_value: JsonValue | object = _MISSING_PYTHON_RESULT,
    store: str = "graph",
) -> JsonValue:
    """Inspect isolated native store built from immutable JSON snapshot.

    Caller owns Python read and passes its already-computed result for shadow
    comparison. This deliberately never receives backend/meta objects, so native
    execution cannot mutate authoritative Python state or recurse into its oracle.
    """
    if store == "graph":
        mode = graph_store_implementation_mode()
    elif store == "meta":
        mode = meta_store_implementation_mode()
    else:
        raise ValueError(f"store must be 'graph' or 'meta', got {store!r}")
    if mode == "python":
        if python_value is _MISSING_PYTHON_RESULT:
            raise RuntimeError("Python store mode requires caller-computed Python result")
        return cast(JsonValue, python_value)
    extension = _load_extension()
    rust_value = json.loads(
        extension.store_memory_read_json(
            _rust_json_payload(
                {"snapshot": snapshot, "operation": operation},
                ensure_ascii=False,
                separators=(",", ":"),
            )
        )
    )
    if mode == "rust":
        return cast(JsonValue, rust_value)
    if python_value is _MISSING_PYTHON_RESULT:
        raise RuntimeError("Shadow store mode requires caller-computed Python result")
    python_result = cast(JsonValue, python_value)
    if not _store_values_equal(python_result, rust_value):
        raise RustParityError(
            f"Rust parity mismatch for {store}_store_memory_read: "
            f"python={python_result!r}, rust={rust_value!r}"
        )
    return python_result


def metadata_filter_json_contract_compatible(value: object) -> bool:
    """Whether a value retains its Python filter semantics through JSON."""
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(metadata_filter_json_contract_compatible(item) for item in value)
    if isinstance(value, dict):
        return all(
            isinstance(key, str) and metadata_filter_json_contract_compatible(item)
            for key, item in value.items()
        )
    return False


def contract_stable_id(
    *,
    kind: str,
    parts: tuple[JsonValue, ...],
    python_value: uuid.UUID | Callable[[], uuid.UUID],
) -> uuid.UUID:
    mode = contract_implementation_mode()
    if mode == "python":
        return python_value() if callable(python_value) else python_value
    extension = _load_extension()
    payload_json = _rust_json_payload(
        [kind, *parts], ensure_ascii=False, separators=(",", ":")
    )
    rust_value = uuid.UUID(str(extension.stable_id_json(payload_json)))
    return _select(
        operation="stable_id",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def contract_canonical_json(*, value: JsonValue, python_value: str) -> str:
    mode = contract_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    payload_json = _rust_json_payload(value, ensure_ascii=False, separators=(",", ":"))
    rust_value = str(extension.canonical_json(payload_json))
    return _select(
        operation="canonical_json",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def contract_evidence_pack_digest_hash(
    *, value: JsonObject, python_value: str
) -> str:
    mode = contract_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    payload_json = _rust_json_payload(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    rust_value = str(extension.evidence_pack_digest_hash(payload_json))
    return _select(
        operation="evidence_pack_digest_hash",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def contract_metadata_filter_matches(
    *, metadata: JsonObject, where: JsonValue, python_value: bool | None = None
) -> bool:
    """Run native metadata filtering only after Python oracle has completed.

    Keeping `python_value` caller-provided prevents the Rust implementation from
    re-entering `_matches_where` while shadow mode is comparing the two paths.
    """
    mode = contract_implementation_mode()
    if mode == "python":
        if python_value is None:
            raise RuntimeError("Python metadata-filter mode requires Python result")
        return python_value
    extension = _load_extension()
    payload_json = _rust_json_payload(
        {"metadata": metadata, "where": where},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    rust_value = bool(extension.metadata_filter_matches(payload_json))
    if mode == "rust":
        return rust_value
    if python_value is None:
        raise RuntimeError("Shadow metadata-filter mode requires Python result")
    return _select(
        operation="metadata_filter_matches",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def json_contract_compatible(value: object) -> bool:
    """Whether a value can cross this Phase-1 JSON-only native boundary."""
    return metadata_filter_json_contract_compatible(value)


def short_id_transform(
    *, payload: JsonObject, python_value: JsonValue | None = None
) -> JsonValue | None:
    """Select native JSON short-ID transform; callers retain persistence ownership."""
    mode = contract_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    rust_value = json.loads(
        extension.short_id_transform(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if mode == "rust":
        return rust_value
    if python_value is None:
        return rust_value
    return _select(
        operation="short_id_transform",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def runtime_apply_state_update(
    *, payload: JsonObject, python_value: JsonValue | None = None
) -> JsonValue | None:
    """Select native JSON state fold. Python caller owns object mutation."""
    mode = runtime_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    rust_value = json.loads(
        extension.apply_state_update(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if mode == "rust":
        return rust_value
    if python_value is None:
        return rust_value
    return _select(
        operation="runtime_state_update",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def runtime_workflow_may_reach_join(
    *,
    node_ids: list[str],
    edges: list[tuple[str, str]],
    join_ids: list[str],
    python_value: dict[str, int] | None = None,
) -> dict[str, int] | None:
    """Select native static join lineage; caller owns Python oracle execution."""
    mode = runtime_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    payload_json = _rust_json_payload(
        {"node_ids": node_ids, "edges": edges, "join_ids": join_ids},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    raw_value = json.loads(extension.workflow_may_reach_join(payload_json))
    rust_value = {
        str(node_id): sum(1 << int(bit) for bit in bits)
        for node_id, bits in raw_value.items()
    }
    if mode == "rust":
        return rust_value
    if python_value is None:
        raise RuntimeError("Shadow workflow-lineage mode requires Python result")
    return _select(
        operation="runtime_workflow_may_reach_join",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def runtime_workflow_terminal_reachable(
    *,
    node_ids: list[str],
    edges: list[tuple[str, str]],
    start_node_id: str,
    terminal_ids: list[str],
    python_value: bool | None = None,
) -> bool | None:
    """Select native terminal reachability; callers retain public errors."""
    mode = runtime_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    payload_json = _rust_json_payload(
        {
            "node_ids": node_ids,
            "edges": edges,
            "join_ids": [],
            "start_node_id": start_node_id,
            "terminal_ids": terminal_ids,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    rust_value = bool(extension.workflow_terminal_reachable(payload_json))
    if mode == "rust":
        return rust_value
    if python_value is None:
        raise RuntimeError("Shadow workflow-terminal mode requires Python result")
    return _select(
        operation="runtime_workflow_terminal_reachable",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def runtime_select_route(*, payload: dict[str, Any]) -> dict[str, Any]:
    """Select scheduler route in Rust from already-evaluated Python predicates."""
    extension = _load_extension()
    value = json.loads(
        extension.runtime_select_route(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if not isinstance(value, dict):
        raise RuntimeError("native runtime route selector returned non-object JSON")
    return value


def runtime_plan_successors(
    *, payload: JsonObject, python_value: JsonObject | None = None
) -> JsonObject:
    """Plan continuation/fan-out tokens and join obligations in Rust."""
    mode = runtime_implementation_mode()
    if mode == "python":
        if python_value is None:
            raise RuntimeError("Python successor planning requires Python result")
        return python_value
    extension = _load_extension()
    rust_value = json.loads(
        extension.runtime_plan_successors(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if not isinstance(rust_value, dict):
        raise RuntimeError("native runtime successor planner returned non-object JSON")
    if mode == "rust":
        return rust_value
    if python_value is None:
        raise RuntimeError("Shadow successor planning requires Python result")

    def normalized(value: JsonObject) -> JsonObject:
        value = cast(JsonObject, json.loads(json.dumps(value)))
        tokens = value.get("tokens")
        if not isinstance(tokens, list):
            return value
        for token in tokens:
            if isinstance(token, dict) and token.get("spawned"):
                token["token_id"] = "<spawned>"
        return value

    if normalized(rust_value) != normalized(python_value):
        raise RustParityError(
            "Rust parity mismatch for runtime successor planning: "
            f"python={python_value!r}, rust={rust_value!r}"
        )
    return python_value


def runtime_apply_join_arrival(*, payload: JsonObject) -> JsonObject:
    """Apply one join arrival/release transition in Rust."""
    extension = _load_extension()
    value = json.loads(
        extension.runtime_apply_join_arrival(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if not isinstance(value, dict):
        raise RuntimeError("native runtime join arrival returned non-object JSON")
    return value


def runtime_decide_retry(
    *, payload: JsonObject, python_value: JsonObject
) -> JsonObject:
    """Select pure retry policy without invoking provider callbacks."""
    mode = runtime_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    rust_value = json.loads(
        extension.runtime_decide_retry(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if not isinstance(rust_value, dict):
        raise RuntimeError("native runtime retry decision returned non-object JSON")
    return _select(
        operation="runtime_retry_decision",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def runtime_plan_nested_invocation(
    *, payload: JsonObject, python_value: JsonObject
) -> JsonObject:
    """Select pure child-run identity and inherited invocation context."""
    mode = runtime_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    rust_value = json.loads(
        extension.runtime_plan_nested_invocation(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if not isinstance(rust_value, dict):
        raise RuntimeError("native nested invocation planner returned non-object JSON")
    return _select(
        operation="runtime_nested_invocation_plan",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def runtime_decide_dispatch(
    *, payload: JsonObject, python_value: JsonObject
) -> JsonObject:
    """Select pure worker-capacity and cancellation dispatch policy."""
    mode = runtime_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    rust_value = json.loads(
        extension.runtime_decide_dispatch(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if not isinstance(rust_value, dict):
        raise RuntimeError("native runtime dispatch decision returned non-object JSON")
    return _select(
        operation="runtime_dispatch_decision",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def runtime_decide_budget_suspend(
    *, payload: JsonObject, python_value: JsonObject
) -> JsonObject:
    """Select durable budget suspension policy after authoritative debits."""
    mode = runtime_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    rust_value = json.loads(
        extension.runtime_decide_budget_suspend(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if not isinstance(rust_value, dict):
        raise RuntimeError("native runtime budget decision returned non-object JSON")
    return _select(
        operation="runtime_budget_suspend_decision",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def runtime_scheduler_tick(
    *, payload: JsonObject, python_value: JsonObject
) -> JsonObject:
    """Select one scheduler control tick; caller only executes returned effects."""
    mode = runtime_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    rust_value = json.loads(
        extension.runtime_scheduler_tick(
            _rust_json_payload(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    if not isinstance(rust_value, dict):
        raise RuntimeError("native runtime scheduler tick returned non-object JSON")
    return _select(
        operation="runtime_scheduler_tick",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def contract_canonical_entity_event(*, payload: JsonObject, python_value: str) -> str:
    """Internal entity-event contract adapter; no second public Python model."""
    mode = contract_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    rust_value = str(
        extension.canonical_entity_event(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    return _select(
        operation="canonical_entity_event",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )


def contract_replay_entity_events(*, payload: JsonObject, python_value: str) -> str:
    """Internal event replay contract adapter; no event-store ownership change."""
    mode = contract_implementation_mode()
    if mode == "python":
        return python_value
    extension = _load_extension()
    rust_value = str(
        extension.replay_entity_events(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        )
    )
    return _select(
        operation="replay_entity_events",
        python_value=python_value,
        rust_value=rust_value,
        mode=mode,
    )

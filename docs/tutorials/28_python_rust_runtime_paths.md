# 28 Python and Rust Runtime Paths

Audience: Builder / integrator

Time: 20-30 minutes

## What You Will Build

Choose a Python-only runtime, a Rust-native runtime, or a mixed workflow with
Python and Rust steps. The snippets below are intended as starting points for
downstream applications; the named integration tests remain the executable
source of truth.

## Why This Matters

Kogwistar has two separate choices: which implementation owns runtime
scheduling, and which executor runs each workflow node. A Python facade can
submit a workflow to Rust runtime authority. Under that authority, nodes may be
executed by Rust-native code or by a separately hosted Python worker. These are
explicit seams, not arbitrary cross-language callbacks.

| Path | Runtime authority | Step execution | Evidence |
| --- | --- | --- | --- |
| Python path | Python | Python `MappingStepResolver` | `test_python_runtime_matches_shared_native_increment_workflow_contract` |
| Rust-native path | Rust server | Rust-native operations | `test_rust_native_workflow_runs_through_real_server_without_python_worker` |
| Mixed path | Rust authority, optionally submitted through Python facade | Python worker steps plus Rust-native steps | `test_python_worker_and_rust_native_step_interoperate_over_real_server` |

Important boundary: a Python-owned scheduler cannot mark an arbitrary Rust
callback as one of its `MappingStepResolver` handlers. To mix steps, select the
Rust runtime authority and route nodes explicitly. Conversely, Rust does not
call arbitrary Python functions in-process; Python work crosses the durable
worker protocol as bounded, versioned JSON.

## Clean Checkout Setup

For a published Python package, install the base package. Add server extras
only when hosting Kogwistar's Python MCP/ASGI server:

```bash
python -m pip install kogwistar
# Optional Python MCP/ASGI server:
python -m pip install "kogwistar[server]"
```

The runtime-worker client uses the base package and does not need the Python
`server` extra. On PyPy 3.11 for Windows, install the base package only: the
optional MCP dependency has no compatible `pywin32` wheel there.

For this repository's source checkout, editable install builds the Python
package from the local source. The build backend is Maturin, so install stable
Rust 1.91+ first when building from source (`rust/Cargo.toml` declares this
minimum):

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
# Optional, on supported platforms, when hosting Python MCP/ASGI:
# .\.venv\Scripts\python.exe -m pip install -e ".[server]"
# Linux/macOS:
# .venv/bin/python -m pip install --upgrade pip
# .venv/bin/python -m pip install -e .
```

The Rust HTTP server is built from the repository's `rust/` Cargo workspace;
this is a source build, not a published `cargo install kogwistar` package:

```bash
cd rust
cargo build --locked --release -p kogwistar-api --bin kogwistar-server
```

The built executable is `rust/target/release/kogwistar-server` (add `.exe` on
Windows). Build it for the host OS where it will run. Rust runtime steps are
implemented by this server/worker path; `pip install` alone does not install
the standalone server binary.

## Run or Inspect

### 1. Python runtime, Python resolvers

Keep runtime authority on Python. Existing Python applications can retain their
normal `WorkflowRuntime` construction and resolver registration:

```powershell
$env:KOGWISTAR_IMPL_RUNTIME = "python"
# Optional global fallback for other implementation selectors:
$env:KOGWISTAR_IMPL_MODE = "python"
```

```python
from kogwistar.runtime import MappingStepResolver, StepContext
from kogwistar.runtime.models import RunSuccess

resolver = MappingStepResolver()

@resolver.register("application.normalize")
def normalize(ctx: StepContext) -> RunSuccess:
    value = int(ctx.state_view["value"])
    return RunSuccess(
        conversation_node_id=None,
        state_update=[("u", {"normalized": value + 1})],
    )

# Construct WorkflowRuntime with this resolver and the application's engines,
# then call runtime.run(...) as usual. Keep wf_op="application.normalize"
# and wf_executor_target="python-worker" (or omit the target).
```

`KOGWISTAR_IMPL_MODE` is a fallback, not a guarantee that no Rust component is
selected: explicit component selectors override it. Inspect the effective
selectors in [Environment Variables](../environment-variables.md).

### 2. Rust-native runtime, no Python worker

Build and run the Rust service from the Rust workspace. Configure a supported
backend and authentication as described in
[Environment Variables](../environment-variables.md); SQLite example:

```powershell
Push-Location rust
cargo build --release -p kogwistar-api --bin kogwistar-server
Pop-Location

$env:KOGWISTAR_BACKEND = "sqlite"
$env:KOGWISTAR_META_SQLITE_PATH = "$PWD/.data/runtime.sqlite3"
$env:KOGWISTAR_RUNTIME_NATIVE_INLINE = "true"
.\rust\target\release\kogwistar-server.exe
```

Submit a workflow whose nodes explicitly target Rust-native execution. The
following is the tested request shape; authentication headers and server URL
are deployment-specific:

```python
payload = {
    "run_id": "native-run-001",
    "workflow_id": "increment-counter-workflow-v1",
    "conversation_id": "native-conversation-001",
    "initial_state": {"counter": 0},
    "runtime_kind": "sync",
    "start_node_id": "first",
    "node_ops": {
        "first": "increment-counter",
        "second": "increment-counter",
    },
    "node_executor_targets": {
        "first": "rust-native",
        "second": "rust-native",
    },
    "runtime_routes": [
        {"source_node_id": "first", "target_node_id": "second", "join_mask": 0}
    ],
}
# POST payload to /api/workflow/runs with the configured bearer token.
```

With `KOGWISTAR_RUNTIME_NATIVE_INLINE=true`, the server executes supported
native operations itself. If inline execution is off, a Rust-native worker must
claim and submit those native operations; a Python worker must not claim them.
Use the shared workflow fixture
[`runtime-native-increment-workflow-v1.json`](../../contracts/golden/runtime-native-increment-workflow-v1.json)
as the canonical contract rather than inventing operation names or result
shapes.

### 3. Python application with occasional Rust-native steps

Use Rust runtime authority; keep the ordinary Python API as the caller. Register
Python handlers only for Python-owned nodes. Mark compute nodes as
`rust-native` in the workflow design. For facade-driven runs, configure:

```powershell
$env:KOGWISTAR_IMPL_RUNTIME = "rust"
$env:KOGWISTAR_RUST_RUNTIME_URL = "http://127.0.0.1:8080"
$env:KOGWISTAR_RUST_RUNTIME_TOKEN = "<runtime-token>"
$env:KOGWISTAR_RUST_RUNTIME_JOURNAL_DIR = ".data/python-worker-journal"
```

Then keep the app's normal call site:

```python
# `runtime` is the app's existing WorkflowRuntime, constructed with its Python
# resolver and engines. When Rust runtime authority is selected, runtime.run()
# submits to Rust and the Python facade services Python-worker callbacks.
result = runtime.run(
    workflow_id="my-workflow",
    conversation_id="conversation-001",
    initial_state={"counter": 4},
    run_id="run-001",
)
```

Workflow routing is explicit. A tested three-node shape is:

```json
{
  "node_ops": {
    "python-before": "application.before",
    "native-middle": "increment-counter",
    "python-after": "application.after"
  },
  "node_executor_targets": {
    "python-before": "python-worker",
    "native-middle": "rust-native",
    "python-after": "python-worker"
  }
}
```

This is the useful “mostly Python, one Rust resolver” pattern at the workflow
level: scheduling and durable state belong to Rust authority; selected nodes
run in Python or Rust. Python callbacks execute outside the Rust store
transaction. Only bounded, versioned inputs/results cross the worker seam.

### 4. Rust runtime with occasional Python steps

For a separately deployed Python worker, use the same node routing, but run a
worker process with a registered Python resolver and durable journal:

```python
from kogwistar.runtime import MappingStepResolver, StepContext
from kogwistar.runtime.models import RunSuccess
from kogwistar.runtime.rust_worker import RustRuntimeWorker

resolver = MappingStepResolver()

@resolver.register("application.enrich", version="v1")
def enrich(ctx: StepContext) -> RunSuccess:
    # Python-only dependency (for example NumPy/SciPy) belongs here.
    result = str(ctx.state_view["text"]).upper()
    return RunSuccess(
        conversation_node_id=None,
        state_update=[("u", {"enriched": result})],
    )

with RustRuntimeWorker.from_step_resolver(
    base_url="http://127.0.0.1:8080",
    worker_id="python-worker-enrichment",
    journal_path=".data/worker-results.sqlite3",
    step_resolver=resolver,
    headers={"authorization": "Bearer <worker-token>"},
) as worker:
    processed = worker.poll_once(limit=8, lease_seconds=60)
```

Run `poll_once` repeatedly in the worker service loop. Pin `wf_version` and,
when needed, `wf_environment_id` on the workflow node and register the matching
resolver version/environment. The server validates routing, authorization,
worker identity and result envelopes; the callback cannot commit graph state
directly through the Rust transaction.

## Inspect The Result

- Inspect final run state, step records and traces through the existing REST/MCP
  inspection routes.
- Confirm Python worker callbacks ran only for `python-worker` nodes and Rust
  operations only for `rust-native` nodes.
- Confirm a native-only inline run reports no worker handoffs; mixed runs retain
  durable worker handoff/result traces.
- Keep backend guarantees separate: Chroma is an eventual projection, not a
  transaction participant.

## Invariant Demonstrated

Language choice is explicit at the runtime authority and executor seams.
Durable scheduling/authorization stays with Rust authority; Python worker
callbacks receive bounded work and return validated effects. A successful
single-stack test does not prove every backend or every cross-language
combination.

## Test Evidence

Run focused unit and integration evidence from the repository root:

```powershell
python -m pytest tests/runtime/test_python_runtime_contract.py::test_python_runtime_matches_shared_native_increment_workflow_contract -q -p no:cacheprovider
python -m pytest tests/runtime/test_rust_runtime_python_worker.py -q -p no:cacheprovider
python -m pytest 'tests/runtime/test_rust_runtime_authority.py::test_python_worker_and_rust_native_step_interoperate_over_real_server[sqlite]' -q -p no:cacheprovider
python -m pytest tests/runtime/test_rust_runtime_authority.py::test_rust_native_workflow_runs_through_real_server_without_python_worker -q -p no:cacheprovider
```

The live Rust-server tests require a built `kogwistar-server`. PostgreSQL cells
also require `GKE_PG_DSN`, `PG_DSN`, or `DATABASE_URL`; Chroma integration tests
use the test's fake Chroma service unless configured otherwise. These tests are
the contract references for downstream adapters; they do not claim support for
undeclared component/backend combinations.

## Next Tutorial

Continue with [25 Async Runtime Basics](./25_async_runtime_tutorial.md), then
read the [Rust/Python capability paths ADR](../../kogwistar/docs/ADR-022-dual-language-capability-paths.md)
for transaction, worker, and compatibility boundaries.

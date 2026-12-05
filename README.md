
<p align="center">
  <img src="assets/kogwistar_256.png" width="280"/>
</p>

<h1 align="center">Kogwistar</h1>
<h4 align="center">Execution = Memory = Knowledge = Workflow = Governance(Openclaw Ok!) = Access control </h4>
<h4 align="center"> (all as graphs (hyper-graphs)) </h4>
<h4 align="center">Graph-native substrate for conversation, workflow, provenance, and MCP/REST tooling with fine grained access control. </h4>

<p align="center">
Graph / Hypergraph-native substrate for memory, workflow, provenance, replay, and auth-aware agent systems
</p>
<p align="center">
Build graph-backed agent systems with conversation memory, workflow runtimes, provenance, replay,
and policy seams in one substrate.
</p>
<p align="center">
Open-source substrate and harness for graph-backed AI systems.
</p>
<p align="center">
  <img src="https://img.shields.io/github/stars/humblemat810/kogwistar?style=flat-square"/>
  <img src="https://img.shields.io/github/license/humblemat810/kogwistar?style=flat-square"/>
  <img src="https://img.shields.io/badge/python-3.12%2B%20%7C%20PyPy%203.11-blue?style=flat-square"/>
  <img src="https://img.shields.io/badge/runtime-graph--native-purple?style=flat-square"/>
</p>

## Supported Python Runtimes

Kogwistar's tested runtime support is:

- CPython 3.12, 3.13, and 3.14 in the current CI matrix. Package metadata has
  a lower bound of `>=3.12`; that declaration alone does not claim testing on
  future CPython releases.
- PyPy 3.11 for the supported Python-authority compatibility profile. This
  profile runs the provider-free CI suite with `KOGWISTAR_IMPL_MODE=python`.
- PyPy 3.12 remains an experimental, best-effort native-extension profile.

To run the supported PyPy 3.11 profile from a checkout, use a PyPy 3.11
interpreter:

```bash
pypy3.11 scripts/pypy311_profile.py --import-package
pypy3.11 scripts/run_pypy311_ci.py
```

The current published package metadata still declares `Requires-Python >=3.12`.
Until that metadata is changed in a future release, install the PyPy 3.11
profile from the source checkout rather than from the published wheel.

<p align="center">
  <b>The Substrate and implementation for Karpathy's **LLM Knowledge Base** has been already here for long. With all the foundation substrate
  implemented, an implementation that link the susbtrate compoenent together is completed in https://github.com/humblemat810/kogwistar-llm-wiki</b>
</p>
`kogwistar` is a graph-native Operating System kernal for AI, providing substrate primitives for governed agent execution with memory, workflow, provenance, replay, and MCP/REST surfaces, with fully supported governance and access control: OIDC, ACL, namespace, RBAC. All in one using simple base core primitives: Nodes and Edges connected as hypergraphs.

## What This Is

- A substrate for storing knowledge, conversations, workflows, provenance, spans, and receipts in one graph-oriented model with full fine grained access control.
- A runnable harness for workflow execution, replay, resume, and evented projection.
- A security- and governance-aware foundation with auth, RBAC/namespaces, and policy seams for agent systems.

## What This Is Not

- Not just another GraphRAG demo.
- Not an agent framework with a fixed opinionated loop.
- Not a finished enterprise product.

See [docs/positioning.md](docs/positioning.md) for the full architectural framing and [docs/LEARNING_PATH.md](docs/LEARNING_PATH.md) for the learning order.

## Real Use Case

This substrate is not only about memory, conversation, or workflow in isolation.
It can also sit underneath a security and governance layer for agent systems.

A concrete example is [`humblemat810/cloistar`](https://github.com/humblemat810/cloistar), which uses Kogwistar as the substrate for an OpenClaw governance semantics layer. That repo shows a real integration shape where the substrate is used for governed tool execution, approval flows, graph-backed receipts, and bridge/runtime semantics rather than only chat memory or workflow authoring.

At a lighter layer, [`humblemat810/kogwistar-chat`](https://github.com/humblemat810/kogwistar-chat) shows the same substrate supporting an application-facing chat experience. Taken together, these examples show that Kogwistar can support multiple layers of implementation, from higher-level application surfaces down to deeper governance and security semantics.

Another related example is [`humblemat810/kogwistar-tokensafe`](https://github.com/humblemat810/kogwistar-tokensafe), the MonkeyGuard / ModelKeyGuard repo, which also uses Kogwistar primitives for token-safe and guarded execution patterns.

## Glossary

- `substrate`: the shared graph-oriented foundation for knowledge, conversation, memory, workflow, execution, and provenance.
- `harness`: the execution layer that runs workflows on top of the substrate.
- `provenance`: the trace back to the source data, steps, or spans behind a node or answer.
- `replay`: rebuilding state or views from stored history.
- `projection`: turning authoritative history into queryable views or materialized state.
- `authoritative evented path`: the event-history-driven path that carries the strongest replay and provenance guarantees.

## Example

Run the graph-native artifact demo to see the full loop end to end:

```bash
python -m kogwistar.demo.graph_native_artifact_demo
```

What it does:

1. takes raw notes as input
2. validates and normalizes them into graph artifacts
3. links related artifacts
4. commits the result into history
5. rebuilds usable views from that history
6. explains results with provenance

This is the quickest way to see how execution becomes reusable state in the same graph.

See [docs/graph_native_artifact_demo.md](docs/graph_native_artifact_demo.md) for the short design note and [docs/positioning.md](docs/positioning.md) for the deeper architectural framing.

If you want the closer agent-loop comparison, the older [framework_then_agent_demo](docs/framework_then_agent_demo.md) remains available as a companion example.

Today the repo implements graph memory and query, workflow design/runtime, provenance and replay-oriented surfaces, evented/CDC-style patterns, MCP/REST tooling, and self-hostable development paths.

This repo is a substrate with reusable building blocks for replayability, provenance tracking, auth boundaries, governance semantics, and projection along the authoritative evented path.

## Mental Model In Pseudocode

If the terminology feels abstract, read this first. It is the simplest way to understand the design:

```text
input = user message, document, or workflow definition

events = capture(input)
validated = validate(events)
graph = normalize_to_nodes_and_edges(validated)
connected = link_related_graph_artifacts(graph)
commit(connected)                  # writes authoritative history

projection = rebuild_views_from_history()
answer = retrieve_with_provenance(projection, question)
```

In plain words:

- execution and governance decisions are recorded as durable history
- durable history is projected into graph state
- graph state can be replayed or repaired later
- provenance links answers back to the source steps and source spans

## More Details

For the layer model, guarantees, and comparisons, see [docs/positioning.md](docs/positioning.md) and [docs/LEARNING_PATH.md](docs/LEARNING_PATH.md).

## Graph-Native Artifact Pipeline

This is the clearest demo if you want to see how execution, memory, conversation, provenance, and governance-friendly structure are unified in one graph.

Run the full suite with:

`python -m kogwistar.demo.graph_native_artifact_demo`

Use `--summary-only` if you want the one-screen proof view instead of the full report.

The demo runs three small scenarios:

1. execution becomes memory
2. conversation and workflow live in the same graph
3. provenance answers “why” from stored execution history

These are not separate features; they come from the same underlying graph model.

The example stages raw notes, validates them, normalizes them into graph artifacts, links related notes, and commits the result into the same graph store that also holds workflow runs, step executions, and conversation turns. That makes the substrate point visible: execution is not just logged, it becomes graph memory; conversation and workflow are linked in one graph; and provenance queries can explain a result from stored history.

See [docs/graph_native_artifact_demo.md](docs/graph_native_artifact_demo.md) for the short design note.

If you want the closer agent-loop comparison, the older [framework_then_agent_demo](docs/framework_then_agent_demo.md) remains available as a companion example.

## Quickstart

- As this is a substrate, you can pick anywhere you immediately want to start with e.g. hypergraphrag, runtime, mcp server, conversation primitives, workflow design, or governance-oriented integration. As your needs grow, you can compose more consistently and coherently.

- Standalone setup then run simple flow in 2 minutes. (no frontend integration): [QUICKSTART.md](QUICKSTART.md)
- Rust workspace build commands and Cargo artifact-size guidance: [rust/BUILDING.md](rust/BUILDING.md)
- Browser proof of the Rust core store on PGlite (WASM): [docs/wasm_pglite_poc.md](docs/wasm_pglite_poc.md), built and served with [rust/test-wasm-poc-tui.ps1](rust/test-wasm-poc-tui.ps1)
- Application-layer example on top of this substrate: [`humblemat810/kogwistar-chat`](https://github.com/humblemat810/kogwistar-chat)
- OpenClaw governance example built on this substrate: [`humblemat810/cloistar`](https://github.com/humblemat810/cloistar)
- Token-safe / guard-pattern example using the same primitives: [`humblemat810/kogwistar-tokensafe`](https://github.com/humblemat810/kogwistar-tokensafe)

- Detailed comparison with adjacent products/frameworks: [docs/llm-generated-comparison.md](docs/llm-generated-comparison.md)
- Author notes, build context, and design history: [docs/author-notes.md](docs/author-notes.md)
- Agent security architecture and trust boundaries: [docs/security_model.md](docs/security_model.md)
- PostgreSQL projection read and unlimited-read security contract: [docs/postgres_projection_read_contract.md](docs/postgres_projection_read_contract.md)
- Runtime rationale: [kogwistar/docs/ARD-custom-runtime-rationale.md](kogwistar/docs/ARD-custom-runtime-rationale.md)
- Local conversation walkthrough: [docs/tutorials/conversation-pipeline-basics.md](docs/tutorials/conversation-pipeline-basics.md)
- Async runtime tutorial ladder: [docs/tutorials/runtime-ladder-overview.md](docs/tutorials/runtime-ladder-overview.md)
- ACL / visibility tutorial path: [docs/tutorials/16_leakage_prevention_with_model_slicing.md](docs/tutorials/16_leakage_prevention_with_model_slicing.md) and [docs/visibility_viewing_auditing.md](docs/visibility_viewing_auditing.md)
- New ACL notebook tutorial: [scripts/tutorial_sections/24_acl_visibility_tutorial.py](scripts/tutorial_sections/24_acl_visibility_tutorial.py)
- New async runtime notebook tutorial: [scripts/tutorial_sections/25_async_runtime_tutorial.py](scripts/tutorial_sections/25_async_runtime_tutorial.py)

- Roadmap and research direction: [docs/roadmap.md](docs/roadmap.md)

- Alternatively, let your AI agent read through and set up the credential/ keys and environment variables for you, and run the appropriate commands.

## Core Features

- Graph/hypergraph-oriented memory and query surfaces.
- Knowledge, conversation, workflow, and provenance all live in same graph model.
- Workflow design stored as graph structure, with runtime, replay, and event-oriented execution seams.
- Conversation execution events stored as graph artifacts.
- CDC-oriented graph updates and replay workflows.
- Provenance-first primitives with lifecycle-aware and temporal retrieval support.
- Multiple storage backends, including Chroma and PostgreSQL/pgvector paths, with dual-store eventual consistency or transactional atomicity.
- MCP and REST tooling for graph query, extraction, and admin operations.
- Visualization helpers for D3 payloads.
- Security and governance primitives, including RBAC/namespaces, privacy guards for LLM paths, slice guards to prevent data leakage, and workflow seams that can host policy or approval logic.
- Nodes carry provenance and embeddings, so graph search can trace source spans, design nodes, and conversation nodes back to stored history.

## How This Differs

- Unlike typical agent products, this repo centers a unified graph/hypergraph substrate, more than only chat, skills, or tool orchestration.
- Unlike workflow-first frameworks, it treats provenance, replay, and event history (event source) as part of the core data model rather than secondary runtime features.
- Unlike memory-only agent stacks, it can also act as the substrate beneath a policy, approval, and governance semantics layer.
- It can support multiple product layers on top of the same core, from application-facing chat surfaces to deeper governance backplanes.
- Compared with local/self-hosted agent products, it emphasizes graph-native memory, replay, and workflow design seams more than channel breadth or app-registry breadth.
- It spans retrieval, memory, runtime, and provenance concerns together, so it maps less cleanly to a single existing OSS category.

## Application Best Fit

- A base platform for audit-heavy systems, from local personal agents to AI backends.
- A substrate for governed agent systems where tool execution, approvals, receipts, and replayable history matter.
- Best suited for use cases where provenance, replay, lifecycle-aware retrieval, and workflow history matter.
- Designed to run on normal local machines via SQLite/Chroma or lightweight Docker with PostgreSQL/pgvector.
- A foundation repo, not a finished enterprise product.
- Personal use that needs robustness and stability.
- Collect data for future AI wisdom on what and how to do things.

## Security Support

- Role- and namespace-based access control across API and MCP surfaces.
- OIDC/PKCE support for authenticated deployments, with simpler dev-mode auth for local work.
- Sandboxable runtime paths, including container-based execution with networking disabled by default.
- Security-aware boundaries are part of the design, but this repo should still be treated as a foundation platform rather than a fully hardened security product.


## Research Direction

- Move toward privacy-first personal agents with stronger local-first memory and execution.
- Distill conversation and workflow traces into a future wisdom layer.
- Explore agents that can propose and revise their own workflow graphs under human-auditable constraints.
- These are research directions and design seams, not completed product claims.
  Runtime design rationale: [kogwistar/docs/ARD-custom-runtime-rationale.md](kogwistar/docs/ARD-custom-runtime-rationale.md)
- Research application note: [docs/research-applications.md](docs/research-applications.md)

## Why This Repo Exists

- Raise the engineering bar for graph-native agent systems.
- Lower the barrier to entry for building high-quality agent memory and execution layers on normal local hardware.
- Provide a reusable foundation where retrieval, memory, workflow, and provenance are already structurally integrated.
  Additional motivation, build-cost context, and design history: [docs/author-notes.md](docs/author-notes.md)

## Important Tool Sets

- Graph substrate and provenance toolkit for storing nodes, edges, grounding, lifecycle state, and replayable graph changes as first-class primitives.
- Conversation and retrieval orchestration toolkit for building local conversation flows, memory retrieval, KG retrieval, evidence pinning, and workflow-driven v2 turn execution.
- Workflow runtime and replay toolkit for graph-defined execution, checkpoints, joins, suspend/resume flows, and inspectable run traces.
- LLM task abstraction and strategy toolkit for provider-neutral extraction, filtering, summarization, answering, citation repair, verification, and merge/adjudication behavior.
- Server and MCP integration toolkit for exposing conversations, workflow runs, admin operations, and graph tooling through app and tool boundaries.
- Tutorial, CDC, and debugging toolkit for local development ladders, event-stream inspection, CDC viewers, and operational debugging workflows.

## Run (Development)

1. Clone the repo and enter it.
   - `git clone git@github.com:humblemat810/kogwistar.git`
   - Or HTTPS: `git clone https://github.com/humblemat810/kogwistar.git`
   - `cd kogwistar`
2. Create and activate a CPython 3.12, 3.13, or 3.14 environment. Python 3.13
   is the default example used by the full test workflow.
3. Install dependencies for local work.
4. Pick a development mode:
   - Server-style MCP app:
     - Install with `pip install -e ".[server,chroma]"` and start the app with `knowledge-mcp` (defaults to port `28110`).
   - CLI-style workflow/runtime loop:
     - Use the standalone tutorial/runtime script in [QUICKSTART.md](QUICKSTART.md) under `scripts/claw_runtime_loop.py`.
     - This mode is useful for local development when you want to iterate on workflow execution, CDC flow, and event-loop behavior without running the full server surface.

## Development and Test Install

- Minimal engine core:
  - `pip install -e .`
- Lightweight local development:
  - `pip install -e ".[server,chroma,test]"`
- Development with LangGraph-related tests:
  - `pip install -e ".[server,chroma,test,langgraph]"`
- PostgreSQL parity/integration work:
  - `pip install -e ".[server,pgvector,test]"`
- Full local contributor setup:
  - `pip install -e ".[full,test]"`

## Run Tests

- Run the default test suite:
  - `pytest`
- Run a specific test file:
  - `pytest tests/workflow/test_save_load_progress.py -q`
- Real Keycloak OIDC end-to-end test:
  - `pytest tests/server/test_oidc_keycloak_e2e.py -q`
- Browser-visible manual Keycloak OIDC test:
  - `pytest tests/server/test_oidc_keycloak_manual.py::test_oidc_keycloak_browser_manual --run-manual -q -s`
- Some integration tests may require Docker/testcontainers or optional extras such as `langgraph`.

## Install Options

- Base/core only:
  - `pip install -e .`
- Server/MCP runtime:
  - `pip install -e ".[server]"`
- Chroma backend:
  - `pip install -e ".[chroma]"`
- PostgreSQL + pgvector backend:
  - `pip install -e ".[pgvector]"`
- LLM provider (OpenAI):
  - `pip install -e ".[openai]"`
- LLM provider (Gemini):
  - `pip install -e ".[gemini]"`
- Ingestion with OpenAI:
  - `pip install -e ".[ingestion-openai]"`
- Ingestion with Gemini:
  - `pip install -e ".[ingestion-gemini]"`
- LangGraph converter:
  - `pip install -e ".[langgraph]"`
- Everything:
  - `pip install -e ".[full]"`

## GitHub Install

- Use the package name, not the repo name, when installing with extras from a repository.
- Examples:
  - `pip install "kogwistar[chroma] @ git+ssh://git@github.com/humblemat810/kogwistar.git@v0.6.2"`
  - `pip install "kogwistar[pgvector,openai] @ git+ssh://git@github.com/humblemat810/kogwistar.git@v0.6.2"`
- For HTTPS-based installs, use the same direct-reference form with a token-authenticated `git+https://...` URL.

## Runtime Configuration

- `GKE_BACKEND=chroma|pg`
- Shared local persistence root:
  - `GKE_PERSIST_DIRECTORY=/path/to/data`
- Chroma-specific overrides:
  - `GKE_KNOWLEDGE_PERSIST_DIRECTORY`
  - `GKE_CONVERSATION_PERSIST_DIRECTORY`
  - `GKE_WORKFLOW_PERSIST_DIRECTORY`
  - `GKE_WISDOM_PERSIST_DIRECTORY`
  - Legacy `MCP_CHROMA_DIR*` envs still work.
- Postgres-specific settings:
  - `GKE_PG_URL`
  - `GKE_PG_SCHEMA`
  - `GKE_EMBEDDING_DIM`

## Local Docker / Compose

- Build and run with embedded Chroma persistence:
  - `docker compose --profile chroma up -d`
- Build and run with PostgreSQL + pgvector:
  - `docker compose --profile pg up -d`
- Start Keycloak only (OIDC dev realm):
  - `docker compose --profile auth up -d keycloak`
- Stop the stack:
  - `docker compose down`
- Stop and delete named volumes:
  - `docker compose down -v`
- The `chroma` profile uses an embedded Chroma-backed app container with named volumes.
- The `pg` profile starts both the app container and a `pgvector` Postgres container.

## Auth Modes

The server supports two auth modes controlled by `AUTH_MODE`:

- `AUTH_MODE=oidc` (default)
  - Uses OIDC Authorization Code + PKCE.
  - Compose defaults point to the local Keycloak realm imported from `keycloak/realm-kge.json`.
  - Default client: `kge-local` (public client).
  - Default user: `dev` / `dev`.
  - Required envs when running locally without compose:
    - `OIDC_DISCOVERY_URL`
    - `OIDC_CLIENT_ID`
    - `OIDC_REDIRECT_URI`
    - `UI_URL`

- `AUTH_MODE=dev`
  - Skips OIDC and issues an app JWT directly on `GET /api/auth/login`.
  - Defaults are configurable with:
    - `DEV_AUTH_EMAIL`, `DEV_AUTH_SUBJECT`, `DEV_AUTH_NAME`
    - `DEV_AUTH_ROLE`, `DEV_AUTH_NS`

### Windows note (Keycloak realm volume)

`compose.yml` uses a relative bind mount for `keycloak/realm-kge.json`. On Windows with Docker Desktop, this is the most reliable option.

Best practices:

- Keep the realm file inside the repo (relative path).
- Avoid drive-letter paths in `compose.yml` unless you must.
- Ensure the file exists before running `docker compose up`, otherwise Keycloak starts without importing.

## Misnomer
#### Relationship to LangGraph

LangGraph focuses on execution: it provides a strong runtime model for orchestrating stateful workflows with persistence and resume capabilities.

Kogwistar overlaps with that execution layer, but extends the system model by treating workflow structure, conversation structure, knowledge, and provenance as first-class graph entities. Rather than representing state primarily as messages or dictionaries, it aims to unify these domains on a shared node/edge/event substrate with replay and projection semantics.

The difference is not only in execution, but in what is considered part of the system’s core data model.
[Further details](kogwistar\docs\Differentiation_With_Langgraph.md)

## License

MIT. See [LICENSE](LICENSE).

#### Author Thoughts/ ideas
[Zen.md](ZEN.md)

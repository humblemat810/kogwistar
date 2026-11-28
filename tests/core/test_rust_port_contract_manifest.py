from __future__ import annotations

import ast
import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.ci, pytest.mark.core]


def _mixed_evidence_is_executable(
    evidence_id: str,
    checklist_statuses: dict[str, str],
    fine_rows: dict[str, list[tuple[str, str, str]]],
) -> bool:
    gate_status = checklist_statuses.get(evidence_id)
    has_passing_fine_evidence = any(
        status == "PASS" and evidence.strip()
        for _, status, evidence in fine_rows.get(evidence_id, [])
    )
    return gate_status == "PASS" or (
        gate_status == "IN PROGRESS" and has_passing_fine_evidence
    )


def _capability_link_errors(
    crosswalk_capabilities: list[dict],
    matrix_capabilities: list[dict],
    checklist_rows: dict[str, str],
) -> list[str]:
    errors: list[str] = []
    crosswalk_ids = [item.get("id") for item in crosswalk_capabilities]
    matrix_ids = [item.get("id") for item in matrix_capabilities]
    if len(crosswalk_ids) != len(set(crosswalk_ids)):
        errors.append("duplicate crosswalk capability id")
    if len(matrix_ids) != len(set(matrix_ids)):
        errors.append("duplicate support-matrix capability id")
    if set(crosswalk_ids) != set(matrix_ids):
        errors.append("missing or unexpected capability evidence link")

    for capability in matrix_capabilities:
        capability_id = capability.get("id", "<missing>")
        for lane in ("python", "rust", "mixed"):
            decision = capability.get(lane)
            if not isinstance(decision, dict):
                errors.append(f"{capability_id}/{lane} has no evidence decision")
                continue
            evidence_id = decision.get("evidence")
            if not isinstance(evidence_id, str) or not re.fullmatch(
                r"DL-[A-Z0-9-]+", evidence_id
            ):
                errors.append(f"{capability_id}/{lane} has non-gate evidence")
            elif evidence_id not in checklist_rows:
                errors.append(f"{capability_id}/{lane} has stale evidence {evidence_id}")
            elif (
                lane in {"rust", "mixed"}
                and decision.get("status") in {"enabled", "opt-in"}
                and "advertisement" in checklist_rows[evidence_id].lower()
                and "does not make" in checklist_rows[evidence_id].lower()
                and "compatible" in checklist_rows[evidence_id].lower()
            ):
                errors.append(
                    f"{capability_id}/{lane} cites route-advertisement-only evidence"
                )
    return errors


def test_python_ci_selection_does_not_match_same_named_test_in_other_file() -> None:
    assert not _python_test_is_selected(
        "tests/server/unmarked.py",
        "test_contract",
        {"tests/server/marked.py::test_contract"},
        {"tests/server/marked.py": {"ci"}},
        ci_runs_fast_tests=True,
        ci_runs_full_tests=False,
    )


def test_python_ci_selection_accepts_exact_selector_and_file_gate() -> None:
    assert _python_test_is_selected(
        "tests/server/contract.py",
        "test_contract",
        {"tests/server/contract.py::test_contract"},
        {},
        ci_runs_fast_tests=False,
        ci_runs_full_tests=False,
    )
    assert _python_test_is_selected(
        "tests/server/contract.py",
        "test_contract",
        {"tests/server/contract.py"},
        {},
        ci_runs_fast_tests=False,
        ci_runs_full_tests=False,
    )


def test_python_test_marker_on_one_function_does_not_select_sibling() -> None:
    markers = _python_test_markers(
        "import pytest\n"
        "@pytest.mark.ci\n"
        "def test_selected(): pass\n"
        "def test_unselected(): pass\n",
        "tests/server/contract.py",
    )
    assert _python_test_is_selected(
        "tests/server/contract.py",
        "test_selected",
        set(),
        markers,
        ci_runs_fast_tests=True,
        ci_runs_full_tests=False,
    )
    assert not _python_test_is_selected(
        "tests/server/contract.py",
        "test_unselected",
        set(),
        markers,
        ci_runs_fast_tests=True,
        ci_runs_full_tests=False,
    )


def _python_test_is_selected(
    path: str,
    name: str,
    gate_selectors: set[str],
    markers_by_path: dict[str, set[str]],
    *,
    ci_runs_fast_tests: bool,
    ci_runs_full_tests: bool,
) -> bool:
    if path in gate_selectors or f"{path}::{name}" in gate_selectors:
        return True
    markers = markers_by_path.get(path, set()) | markers_by_path.get(
        f"{path}::{name}", set()
    )
    return ("ci" in markers and ci_runs_fast_tests) or (
        "ci_full" in markers and ci_runs_full_tests
    )


def _pytest_ci_markers(node: ast.AST) -> set[str]:
    return {
        item.attr
        for item in ast.walk(node)
        if isinstance(item, ast.Attribute)
        and item.attr in {"ci", "ci_full"}
        and isinstance(item.value, ast.Attribute)
        and item.value.attr == "mark"
        and isinstance(item.value.value, ast.Name)
        and item.value.value.id == "pytest"
    }


def _python_test_markers(source: str, path: str) -> dict[str, set[str]]:
    tree = ast.parse(source.lstrip("\ufeff"))
    result: dict[str, set[str]] = {path: set()}
    for statement in tree.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            key = f"{path}::{statement.name}"
            result[key] = _pytest_ci_markers(
                ast.Tuple(elts=statement.decorator_list, ctx=ast.Load())
            )
            continue
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        if isinstance(statement, ast.Assign):
            targets = statement.targets
            value = statement.value
        elif isinstance(statement, ast.AnnAssign):
            targets = [statement.target]
            value = statement.value
        if value is not None and any(
            isinstance(target, ast.Name) and target.id == "pytestmark"
            for target in targets
        ):
            result[path].update(_pytest_ci_markers(value))
    return result


def _rust_selector_link_errors(
    capability_ownership: list[dict],
    selectors: dict[str, dict],
    matrix_capabilities: list[dict],
) -> list[str]:
    errors: list[str] = []
    ownership_by_capability = {
        item.get("capability"): item for item in capability_ownership
    }
    for capability in matrix_capabilities:
        if capability.get("rust", {}).get("status") not in {"enabled", "opt-in"}:
            continue
        capability_id = capability.get("id", "<missing>")
        ownership = ownership_by_capability.get(capability_id)
        if ownership is None:
            errors.append(f"{capability_id} has no Rust selector ownership")
            continue
        selector_name = ownership.get("configuration")
        selector = selectors.get(selector_name)
        if selector is None:
            errors.append(
                f"{capability_id} references missing runtime selector {selector_name}"
            )
        elif "rust" not in selector.get("accepted_modes", []):
            errors.append(
                f"{capability_id} supports Rust without selector mode: {selector_name}"
            )
    return errors


ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "contracts" / "rust-port-v1.json"
DUAL_LANGUAGE_MANIFEST_PATH = (
    ROOT / "contracts" / "dual-language-capabilities-v1.json"
)
SUPPORT_MATRIX_PATH = ROOT / "contracts" / "dual-language-support-matrix-v1.json"
CI_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "ci.yml"
RUST_PORT_WORKFLOW_PATH = ROOT / ".github" / "workflows" / "rust-port-compat.yml"
RUST_API_BUILD_SCRIPT_PATH = (
    ROOT / "rust" / "crates" / "kogwistar-api" / "build.rs"
)
CONSUMER_IMPORT_INVENTORY_PATH = (
    ROOT / "contracts" / "inventory" / "consumer-imports-v1.json"
)
DUAL_LANGUAGE_CHECKLIST_PATH = (
    ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-capability-checklist.md"
)
DUAL_LANGUAGE_WORKLIST_PATH = (
    ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-capability-worklist.md"
)


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _markdown_table_rows(path: Path, row_prefix: str) -> list[list[str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(row_prefix):
            rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def _python_declarations(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    declarations: set[str] = set()

    def add_assignment_targets(target: ast.expr, prefix: str) -> None:
        if isinstance(target, ast.Name):
            declarations.add(f"{prefix}.{target.id}" if prefix else target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                add_assignment_targets(element, prefix)

    def visit(body: list[ast.stmt], prefix: str = "") -> None:
        for statement in body:
            if isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = f"{prefix}.{statement.name}" if prefix else statement.name
                declarations.add(name)
                visit(statement.body, name)
            elif isinstance(statement, ast.Assign):
                for target in statement.targets:
                    add_assignment_targets(target, prefix)
            elif isinstance(statement, ast.AnnAssign):
                add_assignment_targets(statement.target, prefix)

    visit(tree.body)
    return declarations


def _python_references_from_marker(value: str) -> list[tuple[str, str]]:
    path_pattern = re.compile(r"(?P<path>(?:[\w.-]+/)*[\w.-]+\.py)#")
    matches = list(path_pattern.finditer(value))
    references: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(value)
        symbols = value[match.end() : end].strip("+;")
        parent = ""
        for symbol in symbols.split("+"):
            symbol = symbol.strip()
            if not symbol:
                continue
            if "." in symbol:
                parent = symbol.rpartition(".")[0]
                declaration = symbol
            else:
                declaration = f"{parent}.{symbol}" if parent else symbol
            references.append((match.group("path"), declaration))
    return references


def test_rust_python_parity_markers_resolve_to_python_declarations() -> None:
    marker_pattern = re.compile(r"PYTHON_PARITY_V1:.*?python=([^;]+)")
    marker_count = 0
    for rust_file in (ROOT / "rust").rglob("*.rs"):
        for line_number, line in enumerate(
            rust_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            match = marker_pattern.search(line)
            if match is None:
                continue
            marker_count += 1
            references = _python_references_from_marker(match.group(1))
            assert references, f"{rust_file}:{line_number}: missing Python symbol"
            declarations_by_path: dict[str, set[str]] = {}
            for relative_path, declaration in references:
                python_file = ROOT / relative_path
                assert python_file.is_file(), (
                    f"{rust_file}:{line_number}: missing Python reference file {relative_path}"
                )
                declarations = declarations_by_path.setdefault(
                    relative_path, _python_declarations(python_file)
                )
                matches = (
                    {declaration}
                    if declaration in declarations
                    else {
                        candidate
                        for candidate in declarations
                        if candidate.endswith(f".{declaration}")
                    }
                )
                assert len(matches) == 1, (
                    f"{rust_file}:{line_number}: {relative_path} has no unique declaration "
                    f"for {declaration}: {sorted(matches)}"
                )
    assert marker_count > 0, "expected checked-in PYTHON_PARITY_V1 markers"


def test_python_parity_marker_parser_expands_grouped_declarations() -> None:
    marker = (
        "kogwistar/server/chat_mcp.py#build_workflow_mcp.workflow_service_get"
        "+workflow_service_list+workflow_service_events"
        "+kogwistar/server/chat_service.py#ChatRunService.get_service"
        "+list_services+list_service_events"
    )
    assert _python_references_from_marker(marker) == [
        ("kogwistar/server/chat_mcp.py", "build_workflow_mcp.workflow_service_get"),
        ("kogwistar/server/chat_mcp.py", "build_workflow_mcp.workflow_service_list"),
        ("kogwistar/server/chat_mcp.py", "build_workflow_mcp.workflow_service_events"),
        ("kogwistar/server/chat_service.py", "ChatRunService.get_service"),
        ("kogwistar/server/chat_service.py", "ChatRunService.list_services"),
        ("kogwistar/server/chat_service.py", "ChatRunService.list_service_events"),
    ]


def test_dual_language_coarse_status_matches_all_mapped_fine_tasks() -> None:
    coarse_rows = _markdown_table_rows(DUAL_LANGUAGE_CHECKLIST_PATH, "| DL-")
    fine_rows = _markdown_table_rows(DUAL_LANGUAGE_WORKLIST_PATH, "| FW-")
    coarse_status = {
        row[0]: next(
            (status for status in ("IN PROGRESS", "NOT STARTED", "PASS", "FAIL", "BLOCKED")
             if row[1] == status or row[1].startswith(f"{status} ")),
            row[1].split()[0],
        )
        for row in coarse_rows
    }
    fine_by_coarse: dict[str, list[str]] = {}
    fine_ids: set[str] = set()
    parents: dict[str, tuple[str, list[str]]] = {}
    for row in fine_rows:
        fine_id, coarse_id, status = row[:3]
        assert fine_id not in fine_ids, f"duplicate fine tasklet ID {fine_id}"
        fine_ids.add(fine_id)
        assert coarse_id in coarse_status, f"{fine_id} references unknown coarse item {coarse_id}"
        if status == "PARENT":
            match = re.fullmatch(r"Parent scope; children: (FW-[A-Za-z0-9,-]+)", row[3])
            assert match is not None, f"{fine_id} must enumerate its non-counted leaf children"
            child_ids = match.group(1).split(",")
            assert child_ids and len(set(child_ids)) == len(child_ids)
            parents[fine_id] = (coarse_id, child_ids)
            continue
        assert status in {"NOT STARTED", "IN PROGRESS", "PASS", "FAIL", "BLOCKED"}
        if status in {"NOT STARTED", "IN PROGRESS"}:
            task_words = row[3].split()
            assert len(task_words) <= 21, (
                f"{fine_id} exceeds the 21-word open-tasklet description limit "
                f"({len(task_words)} words); keep one concise acceptance outcome"
            )
        fine_by_coarse.setdefault(coarse_id, []).append(status)

    rows_by_id = {row[0]: row for row in fine_rows}

    def descendant_leaves(parent_id: str, ancestry: frozenset[str] = frozenset()) -> set[str]:
        assert parent_id not in ancestry, f"parent hierarchy contains a cycle at {parent_id}"
        parent_coarse_id, child_ids = parents[parent_id]
        leaves: set[str] = set()
        for child_id in child_ids:
            child = rows_by_id.get(child_id)
            assert child is not None, f"{parent_id} references missing child {child_id}"
            assert child[1] == parent_coarse_id, f"{child_id} must stay under {parent_coarse_id}"
            if child[2] == "PARENT":
                leaves.update(descendant_leaves(child_id, ancestry | {parent_id}))
            else:
                leaves.add(child_id)
        assert len(leaves) >= 2, f"{parent_id} must group at least two descendant tasklets"
        return leaves

    for parent_id in parents:
        descendant_leaves(parent_id)

    open_coarse = {
        coarse_id
        for coarse_id, status in coarse_status.items()
        if status in {"IN PROGRESS", "NOT STARTED", "FAIL", "BLOCKED"}
    }
    assert open_coarse <= fine_by_coarse.keys(), (
        "every open coarse gate must have at least one fine task: "
        f"{sorted(open_coarse - fine_by_coarse.keys())}"
    )
    for coarse_id, statuses in fine_by_coarse.items():
        all_fine_pass = all(status == "PASS" for status in statuses)
        coarse_pass = coarse_status[coarse_id] == "PASS"
        assert coarse_pass == all_fine_pass, (
            f"{coarse_id}: coarse status {coarse_status[coarse_id]!r} must match "
            f"mapped fine statuses {statuses!r}"
        )

    worklist = DUAL_LANGUAGE_WORKLIST_PATH.read_text(encoding="utf-8")
    coarse_snapshot = re.search(
        r"\*\*Coarse evidence inventory:\*\* "
        r"\*\*(\d+)/(\d+) PASS \(([\d.]+)%\)\*\*\.",
        worklist,
    )
    fine_snapshot = re.search(
        r"\*\*Fine evidence inventory:\*\* "
        r"\*\*(\d+)/(\d+) PASS \(([\d.]+)%\)\*\*; "
        r"\*\*(\d+) IN PROGRESS\*\*, \*\*(\d+) NOT STARTED\*\*, "
        r"\*\*(\d+) FAIL\*\*, \*\*(\d+) BLOCKED\*\*\.",
        worklist,
    )
    assert coarse_snapshot is not None
    assert fine_snapshot is not None
    coarse_pass_count = sum(status == "PASS" for status in coarse_status.values())
    fine_statuses = [row[2] for row in fine_rows if row[2] != "PARENT"]
    fine_pass_count = sum(status == "PASS" for status in fine_statuses)
    assert tuple(map(int, coarse_snapshot.groups()[:2])) == (
        coarse_pass_count,
        len(coarse_status),
    )
    assert float(coarse_snapshot.group(3)) == round(
        100 * coarse_pass_count / len(coarse_status), 1
    )
    assert tuple(map(int, fine_snapshot.groups()[:2])) == (
        fine_pass_count,
        len(fine_statuses),
    )
    assert float(fine_snapshot.group(3)) == round(
        100 * fine_pass_count / len(fine_statuses), 1
    )
    assert tuple(map(int, fine_snapshot.groups()[3:])) == (
        sum(status == "IN PROGRESS" for status in fine_statuses),
        sum(status == "NOT STARTED" for status in fine_statuses),
        sum(status == "FAIL" for status in fine_statuses),
        sum(status == "BLOCKED" for status in fine_statuses),
    )


def test_auth_parity_matrix_has_explicit_consistent_statuses() -> None:
    path = ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-goal-closure-checklist.md"
    content = path.read_text(encoding="utf-8")
    rows = _markdown_table_rows(path, "| AUTH-PAR-")
    expected_ids = {f"AUTH-PAR-{index:02}" for index in range(1, 6)}
    assert {row[0] for row in rows} == expected_ids
    assert all(
        row[1] in {"PASS", "IN PROGRESS", "NOT STARTED", "FAIL", "BLOCKED"}
        for row in rows
    )
    assert all(row[2] and row[3] for row in rows), (
        "each matrix row must keep both selectors"
    )

    summary = re.search(
        r"Current status: \*\*(\d+)/5 PASS; (\d+) IN PROGRESS\*\*", content
    )
    assert summary is not None, "AUTH-PAR matrix status summary is required"
    counts = {
        status: sum(row[1] == status for row in rows)
        for status in ("PASS", "IN PROGRESS")
    }
    assert tuple(map(int, summary.groups())) == (counts["PASS"], counts["IN PROGRESS"])


def test_native_operation_backend_evidence_matrix_is_complete() -> None:
    inventory = json.loads(
        (
            ROOT
            / "contracts"
            / "golden"
            / "runtime-native-operation-inventory-v1.json"
        ).read_text(encoding="utf-8")
    )
    worklist_rows = _markdown_table_rows(DUAL_LANGUAGE_WORKLIST_PATH, "| FW-")
    rows_by_id = {row[0]: row for row in worklist_rows}
    operation_suffix = {
        "noop": "NOOP",
        "increment-counter": "COUNTER",
        "emit-result": "RESULT",
        "agent.event.request": "REQUEST",
        "agent.event.receive": "RECEIVE",
        "agent.event.ack": "ACK",
    }
    assert {item["operation"] for item in inventory["operations"]} == set(
        operation_suffix
    )
    test_by_backend_and_operation = {
        ("SQLITE", "NOOP"): "sqlite_native_noop_result_is_durable_through_runtime_route",
        ("SQLITE", "COUNTER"): "sqlite_native_runtime_route_uses_shared_result_reducer",
        ("SQLITE", "RESULT"): "sqlite_native_runtime_route_uses_shared_result_reducer",
        ("SQLITE", "REQUEST"): "sqlite_native_provider_event_request_persists_semantic_events",
        ("SQLITE", "RECEIVE"): "sqlite_native_provider_event_request_persists_semantic_events",
        ("SQLITE", "ACK"): "sqlite_provider_event_ack_commits_handler_transition_and_causal_graph_atomically",
        ("02A", "NOOP"): "postgres_native_runtime_route_uses_shared_result_reducer_when_dsn_available",
        ("02A", "COUNTER"): "postgres_native_runtime_route_uses_shared_result_reducer_when_dsn_available",
        ("02A", "RESULT"): "postgres_native_runtime_route_uses_shared_result_reducer_when_dsn_available",
        ("02A", "REQUEST"): "postgres_provider_event_ack_persists_python_causal_links_atomically",
        ("02A", "RECEIVE"): "postgres_provider_event_ack_persists_python_causal_links_atomically",
        ("02A", "ACK"): "postgres_provider_event_ack_persists_python_causal_links_atomically",
        ("02B", "NOOP"): "in_memory_inline_native_noop_completes_claimed_run_atomically",
        ("02B", "COUNTER"): "in_memory_inline_native_counter_matches_shared_effect_atomically",
        ("02B", "RESULT"): "in_memory_inline_native_result_is_persisted_and_completes_run",
        ("02B", "REQUEST"): "in_memory_native_provider_request_persists_semantic_events_and_keeps_deltas_transient",
        ("02B", "RECEIVE"): "in_memory_native_receive_claims_visible_event_and_routes_it",
        ("02B", "ACK"): "provider_event_acknowledgement_and_run_trace_are_atomic_and_idempotent",
    }
    rust_test_sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "rust" / "crates").rglob("*.rs")
    )

    def leaf_evidence(task: list[str]) -> list[list[str]]:
        if task[2] != "PARENT":
            return [task]
        children = re.search(r"Parent scope; children: (FW-[A-Za-z0-9,-]+)", task[3])
        assert children is not None, f"{task[0]} has no declared children"
        return [
            leaf
            for child_id in children.group(1).split(",")
            for leaf in leaf_evidence(rows_by_id[child_id])
        ]

    for item in inventory["operations"]:
        suffix = operation_suffix[item["operation"]]
        for backend in ("SQLITE", "02A", "02B"):
            prefix = (
                "FW-13-02-SQLITE"
                if backend == "SQLITE"
                else f"FW-13-{backend}"
            )
            task_id = f"{prefix}-{suffix}"
            task = rows_by_id.get(task_id)
            assert task is not None, f"missing native matrix tasklet {task_id}"
            evidence_rows = leaf_evidence(task)
            assert evidence_rows and all(row[2] == "PASS" for row in evidence_rows), (
                f"native matrix tasklet {task_id} has unfinished leaves"
            )
            test_name = test_by_backend_and_operation[(backend, suffix)]
            assert test_name in rust_test_sources, (
                f"{task_id} references missing Rust test {test_name}"
            )
            assert any(test_name in " ".join(row[3:]) for row in evidence_rows), (
                f"{task_id} does not link the Rust test {test_name}"
            )

def test_dual_language_open_tasklets_use_one_bounded_work_unit() -> None:
    worklist = DUAL_LANGUAGE_WORKLIST_PATH.read_text(encoding="utf-8")
    assert "every counted leaf row is exactly one unit of work" in worklist
    assert "Target 20 minutes, hard cap 30 minutes" in worklist
    assert "| Active: <=30 min`" in worklist
    assert "The audited splits are FW-06-01 (seven durable resource families" in worklist
    assert "each child has one family/backend cell and one oracle" in worklist

    in_progress_rows = [
        line
        for line in worklist.splitlines()
        if line.startswith("| FW-") and "| IN PROGRESS |" in line
    ]
    required_fields = ("Invariant:", "Cell:", "Oracle:", "Check:", "Active:")
    for line in in_progress_rows:
        missing = [field for field in required_fields if field not in line]
        assert not missing, f"in-progress tasklet lacks bounded definition fields: {missing}"


def test_ci_full_uses_postgres_image_with_pgvector_extension() -> None:
    workflow = CI_WORKFLOW_PATH.read_text(encoding="utf-8")

    assert 'GKE_TEST_PG_IMAGE: "pgvector/pgvector:pg16"' in workflow
    assert "ci_full and not slow and not manual and not llm_real and not requires_ollama" in workflow


def test_rust_ci_keeps_the_native_api_dependency_closure_python_free() -> None:
    workflow = CI_WORKFLOW_PATH.read_text(encoding="utf-8")

    assert "Keep the native API dependency closure Python-free" in workflow
    assert (
        'cargo tree --package kogwistar-api --edges normal --prefix none --all-features'
        in workflow
    )
    assert "(kogwistar-python|pyo3(-[^ ]+)?|pythonize|cpython|rust-cpython(-[^ ]+)?) v" in workflow


def test_python_transport_contract_subset_runs_in_supported_interpreter_matrix() -> None:
    workflow = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    ci_job = workflow.split("\n  ci:", maxsplit=1)[1].split("\n  lint:", maxsplit=1)[0]

    for version in (
        'python-version: "3.12"',
        'python-version: "3.13"',
        'python-version: "3.14"',
        "python-version: pypy-3.11-",
    ):
        assert version in ci_job

    transport_step = ci_job.split(
        "- name: Verify Python protocol transport subset", maxsplit=1
    )[1]
    for selector in (
        "tests/server/test_chat_server_api_documents.py::test_server_health_matches_shared_contract",
        "tests/server/test_agent_event_api.py::test_event_agent_routes_authenticate_reuse_namespace_and_stream_client_sequence",
        "tests/server/test_mcp_error_contract.py::test_python_streamable_mcp_invalid_tool_call_matches_shared_fixture",
        "tests/core/test_rust_port_contract_manifest.py::test_python_cli_http_client_sends_optional_bearer_token",
    ):
        assert selector in transport_step


def test_rust_ci_provides_live_backends_for_native_interoperability() -> None:
    workflow = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    rust_test_step = workflow.split("- name: Test Rust workspace", maxsplit=1)[1].split(
        "- name: Deny Clippy warnings", maxsplit=1
    )[0]

    assert "image: chromadb/chroma:1.5.9" in workflow
    assert "KOGWISTAR_TEST_CHROMA_URL: http://localhost:8000" in workflow
    assert "Wait for Chroma service" in workflow
    assert "curl --silent --fail http://127.0.0.1:8000/api/v2/heartbeat" in workflow
    assert "cargo test --workspace --all-targets --locked --" in workflow
    assert "--include-ignored" in workflow
    assert (
        "tests/server/test_rust_api_chroma_interop_live.py::"
        "test_python_chroma_projection_is_read_and_reconciled_by_rust_server"
    ) in workflow
    assert (
        "tests/server/test_rust_api_chroma_interop_live.py::"
        "test_python_stage1_is_promoted_by_rust_native_worker"
    ) in workflow
    assert "tests/server/test_rust_api_postgres_worker_interop_live.py::" in workflow
    assert "test_rust_native_promotion_and_python_recovery_are_both_available" in workflow
    assert "Set up Python for Rust/Python PostgreSQL interop" in workflow
    assert 'open("../pyproject.toml", "rb")' in workflow
    assert 'project["dependencies"]' in workflow
    assert 'project["optional-dependencies"]["pgvector"]' in workflow
    assert 'project["optional-dependencies"]["server"]' in workflow
    assert '"-m", "pip", "install", *dependencies' in workflow
    assert "KOGWISTAR_PYTHON: python" in rust_test_step
    assert "--skip" not in rust_test_step
    assert "cargo test --workspace --all-targets --locked -- --include-ignored" in rust_test_step
    assert "if tests != 3 or skipped:" in workflow


def test_ci_uses_persisted_inspectable_python_smoke_scripts() -> None:
    workflow = CI_WORKFLOW_PATH.read_text(encoding="utf-8")

    assert "python scripts/package_import_provenance_smoke.py" in workflow
    assert "python scripts/native_wheel_contract_smoke.py --wheelhouse wheelhouse" in workflow
    assert "python scripts/pypy_pydantic_core_smoke.py --metadata-version" in workflow
    assert "python scripts/pypy_ffi_symbol_audit.py" in workflow
    assert "python scripts/pypy_native_extension_dlopen.py" in workflow
    assert 'python "$GITHUB_WORKSPACE/scripts/pypy_native_extension_smoke.py"' in workflow
    assert (
        "python scripts/pypy_pydantic_core_smoke.py \\\n"
        '            --verify --expected-version "$version"'
    ) in workflow
    assert "python -c" not in workflow
    assert "python -P -c" not in workflow


def test_rust_port_manifest_has_required_authority_and_suite_gates() -> None:
    manifest = _manifest()

    assert manifest["manifest_version"] == 1
    assert manifest["status"] == "frozen-for-port"
    assert manifest["implementation_modes"] == ["python", "shadow", "rust"]
    assert [item["name"] for item in manifest["suite_layers"]] == [
        "core",
        "parser",
        "sink",
        "application",
    ]
    assert manifest["storage_contracts"]["automatic_startup_mutations"] is False
    assert manifest["storage_contracts"]["chroma_single_writer_preserved"] is True
    assert manifest["storage_contracts"]["postgres_pgvector_same_transaction"] is True
    assert {
        "resolved_package_file",
        "package_version",
        "implementation_mode",
        "rust_extension_version",
        "core_commit",
        "application_commit",
        "parser_commit",
        "sink_commit",
        "backend",
        "storage_root",
        "candidate_source_sha256",
    } <= set(
        manifest["reference_application"]["candidate_identity_fields"]
    )
    evidence = manifest["phase_0_evidence"]
    for relative_path in [
        evidence["consumer_import_inventory"],
        evidence["benchmark_baseline"],
        *evidence["golden_fixtures"],
    ]:
        assert (ROOT / relative_path).is_file(), relative_path
    assert set(evidence["ci_jobs"]) == {
        "rust",
        "native-wheel-smoke",
        "rust-port-four-layer-compat",
    }
    assert all(
        len(commit) == 40
        for commit in manifest["reference_application"]["pinned_commits"].values()
    )


def test_legacy_hybrid_benchmark_is_diagnostic_while_public_routing_remains_enabled() -> None:
    manifest = _manifest()
    persistent = manifest["current_persistent_evidence"]
    runtime = manifest["runtime_serving_evidence"]

    persistent_report = json.loads(
        (ROOT / persistent["benchmark_report"]).read_text(encoding="utf-8")
    )
    assert persistent["gate_status"] == "diagnostic_only"
    assert "not a CI performance guarantee" in persistent["scope"]
    assert persistent["cutover_use"] == "sqlite-meta-authority-verified"
    assert persistent_report["gate"]["status"] == "passed"
    sqlite_owner = next(
        item
        for item in manifest["capability_ownership"]
        if item["capability"] == "sqlite-meta"
    )
    assert sqlite_owner["rust_cutover_ready"] is True
    runtime_report = json.loads((ROOT / runtime["benchmark_report"]).read_text(encoding="utf-8"))
    assert runtime_report["gate"]["status"] == "passed"
    assert runtime_report["history_multiplier"] == 100


def test_test_parallelism_evidence_keeps_xdist_opt_in() -> None:
    manifest = _manifest()
    evidence = manifest["test_parallelism_evidence"]
    report = json.loads((ROOT / evidence["benchmark_report"]).read_text())

    assert evidence["gate_status"] == report["status"] == "passed"
    assert evidence["container_default"] == {
        "shards": 3,
        "pytest_xdist_workers": 0,
    }
    assert report["results"]["application_container_shards"]["speedup"] > 1
    assert report["results"]["core_pytest_xdist"]["speedup"] < 1


def test_four_layer_ci_uses_persisted_three_container_fast_profiles() -> None:
    workflow = (ROOT / ".github" / "workflows" / "rust-port-compat.yml").read_text(
        encoding="utf-8"
    )

    assert "scripts/rust_port_build_wheel.py" in workflow
    assert workflow.count("scripts/rust_port_container_compat.py") == 2
    assert 'for PROFILE in feature regression; do' in workflow
    assert '--profile "$PROFILE"' in workflow
    assert workflow.count("--shards 3") == 2
    assert "--pytest-workers" not in workflow


def test_four_layer_ci_core_pin_matches_reference_application_contract() -> None:
    manifest = _manifest()
    workflow = RUST_PORT_WORKFLOW_PATH.read_text(encoding="utf-8")
    core_pin = manifest["reference_application"]["pinned_commits"]["core_pin"]

    assert f"ref: {core_pin}" in workflow
    assert core_pin == "3a9dfb8951175a35f7be9299208ac31d849c288f"


def test_server_cutover_ledger_count_matches_rust_frozen_route_inventory() -> None:
    deferrals = _manifest()["server_operation_deferrals"]
    pending_count = sum(
        len(group["operations"]) for group in deferrals["route_groups"]
    )
    status = (ROOT / "kogwistar" / "docs" / "ADR-015-implementation-status.md").read_text(
        encoding="utf-8"
    )

    assert pending_count == 0
    assert "zero currently frozen HTTP operations" in status


def test_closed_server_cutover_inventory_matches_rust_frozen_inventory() -> None:
    manifest = _manifest()
    deferrals = manifest["server_operation_deferrals"]
    assert deferrals["contract_version"] == 2
    assert deferrals["status"] == "closed-no-active-deferrals"
    assert deferrals["owner"] == "kogwistar-rust-server"
    assert "no route or syscall is deferred" in deferrals["rule"].lower()
    assert "explicit rust selection" in deferrals["execution_policy"].lower()

    build_script = RUST_API_BUILD_SCRIPT_PATH.read_text(encoding="utf-8")
    manifest_routes = {
        (operation["method"], operation["path"])
        for group in deferrals["route_groups"]
        for operation in group["operations"]
    }
    manifest_syscalls = set(deferrals["syscall_group"]["operations"])

    assert len(manifest_routes) == sum(
        len(group["operations"]) for group in deferrals["route_groups"]
    )
    assert len(manifest_syscalls) == len(deferrals["syscall_group"]["operations"])
    assert 'join("../../../contracts/rust-port-v1.json")' in build_script
    assert '"server_operation_deferrals"' in build_script
    assert "PENDING_SERVER_CUTOVER_ROUTES" in build_script
    assert "PENDING_SYSCALL_CUTOVER_OPS" in build_script
    assert "duplicate deferred route" in build_script
    assert "duplicate deferred syscall operation" in build_script
    assert "closed cutover inventory must contain no pending operations" in build_script
    gate_path = ROOT / "scripts" / "rust_port_release_gate.py"
    gate_source = gate_path.read_text(encoding="utf-8")
    assert manifest_routes == set()
    assert manifest_syscalls == set()
    assert "SERVER_DEFERRAL_ROUTE_COUNT_V2 = 0" in gate_source
    assert "SERVER_DEFERRAL_SYSCALL_COUNT_V2 = 0" in gate_source
    assert deferrals["syscall_group"]["status"] == "verified"
    assert deferrals["syscall_group"]["required_authority"] == []
    assert deferrals["syscall_group"]["exit_evidence"]
    verified = deferrals["syscall_group"]["verified_operations"]
    assert {item["name"] for item in verified} == {
        "send_message",
        "receive_message",
        "mount_memory",
        "invoke_tool",
    }
    rust_test_sources = "\n".join(
        path.read_text(encoding="utf-8")
        for path in (ROOT / "rust" / "crates" / "kogwistar-api" / "src" / "tests").rglob("*.rs")
    )
    assert all(item["test_selector"] in rust_test_sources for item in verified)


def test_dual_language_crosswalk_matches_frozen_ownership_and_rust_gaps() -> None:
    port_manifest = _manifest()
    crosswalk = json.loads(
        DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8")
    )
    assert crosswalk["schema_version"] == 1
    assert crosswalk["status"] == "conformance-in-progress"
    port_capabilities = {
        item["capability"]: item for item in port_manifest["capability_ownership"]
    }
    crosswalk_capabilities = {
        item["id"]: item for item in crosswalk["capabilities"]
    }
    assert crosswalk_capabilities.keys() == port_capabilities.keys()
    profiles = crosswalk["conformance_profiles"]
    merged_ci_capabilities = {
        "postgres-sequence-event-log",
        "projections-snapshots-run-registry",
        "queues-leases-lanes",
        "graph-pgvector",
        "workflow-runtime",
        "server-rest-sse-mcp-cli",
    }
    for capability_id, item in crosswalk_capabilities.items():
        ownership = port_capabilities[capability_id]
        assert item["rust_port_manifest_id"] == capability_id
        assert item["conformance_profile"] == capability_id
        assert profiles[capability_id]
        assert all(isinstance(suite, str) and suite for suite in profiles[capability_id])
        expected_rust_coverage = (
            "python-only"
            if ownership["target_authoritative_writer"] == "python-adapter"
            else "cutover-ready"
            if ownership["rust_cutover_ready"]
            else "not-cutover-ready"
        )
        assert item["rust_coverage"] == expected_rust_coverage
        assert item["native_python_path"] == "not-verified"
        if expected_rust_coverage != "python-only":
            expected_native_rust_path = (
                "verified-by-CI-859"
                    if capability_id in merged_ci_capabilities
                else "not-verified"
            )
            assert item["native_rust_path"] == expected_native_rust_path

    deferrals = port_manifest["server_operation_deferrals"]
    expected_routes = {
        (operation["method"], operation["path"])
        for group in deferrals["route_groups"]
        for operation in group["operations"]
    }
    expected_syscalls = set(deferrals["syscall_group"]["operations"])
    gaps = crosswalk["rust_server_gaps"]
    assert {tuple(route) for route in gaps["pending_routes"]} == expected_routes
    assert set(gaps["pending_syscalls"]) == expected_syscalls
    assert deferrals["syscall_group"]["required_authority"] == []


def test_capability_evidence_links_reject_missing_stale_duplicate_and_route_refs(
) -> None:
    crosswalk = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    checklist_rows = {
        row[0]: " | ".join(row[1:])
        for row in _markdown_table_rows(DUAL_LANGUAGE_CHECKLIST_PATH, "| DL-")
    }
    crosswalk_capabilities = crosswalk["capabilities"]
    matrix_capabilities = matrix["capabilities"]

    assert not _capability_link_errors(
        crosswalk_capabilities, matrix_capabilities, checklist_rows
    )

    assert "missing or unexpected capability evidence link" in _capability_link_errors(
        crosswalk_capabilities, matrix_capabilities[:-1], checklist_rows
    )
    assert "duplicate support-matrix capability id" in _capability_link_errors(
        crosswalk_capabilities,
        [*matrix_capabilities, matrix_capabilities[0]],
        checklist_rows,
    )
    assert "duplicate crosswalk capability id" in _capability_link_errors(
        [*crosswalk_capabilities, crosswalk_capabilities[0]],
        matrix_capabilities,
        checklist_rows,
    )

    stale_matrix = [dict(item) for item in matrix_capabilities]
    stale_matrix[0] = {
        **stale_matrix[0],
        "python": {"status": "enabled", "evidence": "DL-999"},
    }
    assert any(
        "stale evidence DL-999" in error
        for error in _capability_link_errors(
            crosswalk_capabilities, stale_matrix, checklist_rows
        )
    )

    route_matrix = [dict(item) for item in matrix_capabilities]
    route_matrix[0] = {
        **route_matrix[0],
        "rust": {"status": "opt-in", "evidence": "POST /api/workflow/runs"},
    }
    assert any(
        "has non-gate evidence" in error
        for error in _capability_link_errors(
            crosswalk_capabilities, route_matrix, checklist_rows
        )
    )

    advertisement_matrix = [dict(item) for item in matrix_capabilities]
    advertisement_matrix[-1] = {
        **advertisement_matrix[-1],
        "rust": {"status": "opt-in", "evidence": "DL-16N"},
    }
    assert any(
        "route-advertisement-only evidence" in error
        for error in _capability_link_errors(
            crosswalk_capabilities, advertisement_matrix, checklist_rows
        )
    )


def test_dual_language_surface_inventory_is_current() -> None:
    inventory_path = ROOT / "contracts" / "dual-language-surface-inventory-v1.json"
    generator = ROOT / "scripts" / "generate_dual_language_surface_inventory.py"
    crosswalk = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))

    assert (
        crosswalk["sources_of_truth"]["public_operation_inventory"]
        == "contracts/dual-language-surface-inventory-v1.json"
    )
    assert inventory["schema_version"] == 1
    assert inventory["status"] == "inventory-complete"
    assert "does not assert behavioral parity" in inventory["interpretation"]["status"]
    assert inventory["counts"]["http_operations"] == len(inventory["http_operations"])
    assert inventory["counts"]["mcp_operations"] == len(inventory["mcp_operations"])
    http_operations = inventory["http_operations"]
    http_keys = [
        (operation["method"], operation["path"]) for operation in http_operations
    ]
    openapi = json.loads(
        (ROOT / "contracts" / "golden" / "openapi.json").read_text(encoding="utf-8")
    )
    expected_http = {
        (method.upper(), path)
        for path, path_item in openapi["paths"].items()
        for method in path_item
        if method.lower()
        in {"get", "post", "put", "patch", "delete", "head", "options", "trace"}
    }
    assert len(http_keys) == len(set(http_keys))
    assert set(http_keys) == expected_http
    assert all(operation["python"] == "openapi" for operation in http_operations)

    route_map = json.loads(
        (ROOT / "contracts" / "http-route-tasklet-map-v1.json").read_text(
            encoding="utf-8"
        )
    )
    worklist = DUAL_LANGUAGE_WORKLIST_PATH.read_text(encoding="utf-8")
    implementation_tasklets = (
        ROOT / "kogwistar" / "docs" / "ADR-015-implementation-tasklets.md"
    ).read_text(encoding="utf-8")
    mappings = route_map["operations"]
    mapping_keys = [(item["method"], item["path"]) for item in mappings]
    assert route_map["schema_version"] == 1
    assert len(mapping_keys) == len(set(mapping_keys))
    assert set(mapping_keys) == set(http_keys)
    tasklet_ids = [item["tasklet_id"] for item in mappings]
    assert len(tasklet_ids) == len(set(tasklet_ids))
    for tasklet_id in tasklet_ids:
        source = implementation_tasklets if tasklet_id == "SRV-01" else worklist
        assert len(re.findall(rf"^\| {re.escape(tasklet_id)} \|", source, re.M)) == 1

    unsupported = [item for item in mappings if item.get("classification") == "unsupported"]
    assert unsupported == []
    supported_tasklet_ids = {
        item["tasklet_id"]
        for item in mappings
        if item["tasklet_id"].startswith("FW-03-03A-HTTP-")
    }
    declared_route_tasklet_ids = set(
        re.findall(r"^\| (FW-03-03A-HTTP-(?:GET|POST|DELETE)-[0-9a-f]{8}) \|", worklist, re.M)
    )
    assert declared_route_tasklet_ids == supported_tasklet_ids
    rust_by_key = {
        (item["method"], item["path"]): item["rust"] for item in http_operations
    }
    for item in mappings:
        key = (item["method"], item["path"])
        if item["tasklet_id"] == "SRV-01":
            assert key == ("DELETE", "/admin/doc/{doc_id}")
            assert item["classification"] == "application-route-in-cutover-inventory"
            assert rust_by_key[key] != "pending"
        else:
            assert item["tasklet_id"].startswith("FW-03-03A-HTTP-")
            assert rust_by_key[key] != "pending"

    mcp_names = {item["name"] for item in inventory["mcp_operations"]}
    for prefix in ("FW-03-04A-MCP-", "FW-03-04B-MCP-"):
        expected_ids = {
            prefix + name.upper().replace(".", "-").replace("_", "-")
            for name in mcp_names
        }
        declared_ids = set(
            re.findall(rf"^\| ({re.escape(prefix)}[^ |]+) \|", worklist, re.M)
        )
        assert len(expected_ids) == len(mcp_names)
        assert declared_ids == expected_ids
        for tasklet_id in expected_ids:
            assert len(re.findall(rf"^\| {re.escape(tasklet_id)} \|", worklist, re.M)) == 1

    deferrals = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))[
        "server_operation_deferrals"
    ]
    deferred_routes = {
        (operation["method"], operation["path"])
        for group in deferrals["route_groups"]
        for operation in group["operations"]
    }
    cutover_source = (
        ROOT / "rust" / "crates" / "kogwistar-api" / "src" / "cutover.rs"
    ).read_text(encoding="utf-8")
    transport_block = re.search(
        r"pub const TRANSPORT_OWNED_HTTP_ROUTES:.*?= &\[(.*?)\];",
        cutover_source,
        flags=re.DOTALL,
    )
    assert transport_block is not None
    transport_routes = set(
        re.findall(r'\("([A-Z]+)",\s*"([^"]+)"\)', transport_block.group(1))
    )
    statuses = {operation["rust"] for operation in http_operations}
    expected_statuses = {
        "application-route-in-cutover-inventory",
        "transport-owned",
    }
    if deferred_routes:
        expected_statuses.add("pending")
    assert statuses == expected_statuses
    assert {
        (operation["method"], operation["path"])
        for operation in http_operations
        if operation["rust"] == "pending"
    } == deferred_routes
    assert {
        (operation["method"], operation["path"])
        for operation in http_operations
        if operation["rust"] == "transport-owned"
    } == transport_routes
    assert {
        (operation["method"], operation["path"])
        for operation in http_operations
        if operation["rust"] == "application-route-in-cutover-inventory"
    } == expected_http - deferred_routes - transport_routes

    assert inventory["counts"]["pending_http_operations"] == sum(
        operation["rust"] == "pending" for operation in http_operations
    )
    assert inventory["counts"]["allowlisted_mcp_operations"] == sum(
        operation["rust"] == "allowlisted-subject-to-runtime-gates"
        for operation in inventory["mcp_operations"]
    )
    mcp_fixture = json.loads(
        (ROOT / "contracts" / "golden" / "mcp-tools.json").read_text(encoding="utf-8")
    )
    expected_mcp = {
        (surface, tool["name"])
        for surface, tools in mcp_fixture["surfaces"].items()
        for tool in tools
    }
    mcp_operations = inventory["mcp_operations"]
    mcp_keys = [
        (operation["surface"], operation["name"]) for operation in mcp_operations
    ]
    assert len(mcp_keys) == len(set(mcp_keys))
    assert set(mcp_keys) == expected_mcp
    assert all(operation["python"] == "frozen-catalog" for operation in mcp_operations)
    assert {operation["rust"] for operation in mcp_operations} <= {
        "allowlisted-subject-to-runtime-gates",
        "not-allowlisted",
    }
    syscall_catalogs = inventory["syscall_catalogs"]
    python_syscalls = syscall_catalogs["python"]["operations"]
    rust_syscalls = syscall_catalogs["rust"]["operations"]
    assert inventory["counts"]["python_syscalls"] == len(python_syscalls) == 11
    assert inventory["counts"]["rust_syscalls"] == len(rust_syscalls) == 11
    assert len(python_syscalls) == len(set(python_syscalls))
    assert len(rust_syscalls) == len(set(rust_syscalls))
    assert syscall_catalogs["python_only"] == []
    assert syscall_catalogs["rust_only"] == []
    deferred_syscalls = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))[
        "server_operation_deferrals"
    ]["syscall_group"]["operations"]
    assert set(deferred_syscalls) <= set(rust_syscalls)
    backend_syscalls = inventory["rust_backend_syscalls"]
    assert set(backend_syscalls) == {
        "postgresql",
        "sqlite-metadata",
        "sqlite-chroma",
        "in-memory",
    }
    for backend in backend_syscalls.values():
        dispatched = set(backend["dispatches"])
        unavailable = set(backend["unavailable"])
        assert dispatched.isdisjoint(unavailable)
        assert dispatched | unavailable == set(rust_syscalls)
        assert set(backend["cutover_deferred"]) <= set(deferred_syscalls)
        assert set(backend.get("explicit_unavailable", [])) <= unavailable
        source_path = ROOT / backend["source"].split("#", 1)[0]
        assert source_path.is_file()
        assert backend["dispatch_scope"] == (
            "source-level dispatch only; not behavioral parity evidence"
        )
    assert set(backend_syscalls["postgresql"]["dispatches"]) == set(rust_syscalls)
    assert set(backend_syscalls["sqlite-chroma"]["dispatches"]) == set(rust_syscalls)
    assert set(backend_syscalls["sqlite-metadata"]["dispatches"]) == {
        "spawn_process",
        "terminate_process",
        "checkpoint",
        "project_view",
        "resume",
        "request_approval",
    }
    assert backend_syscalls["sqlite-metadata"]["explicit_unavailable"] == [
        "mount_memory",
        "receive_message",
    ]
    assert backend_syscalls["in-memory"]["dispatches"] == [
        "checkpoint",
        "create_conversation",
        "invoke_tool",
        "mount_memory",
        "project_view",
        "receive_message",
        "request_approval",
        "resume",
        "send_message",
        "spawn_process",
        "terminate_process",
    ]

    result = subprocess.run(
        [sys.executable, str(generator), "--check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout

    mcp_contract_check = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "freeze_mcp_tools.py"), "--check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert mcp_contract_check.returncode == 0, (
        mcp_contract_check.stderr or mcp_contract_check.stdout
    )


def test_syscall_backend_ledger_matches_surface_inventory() -> None:
    inventory = json.loads(
        (ROOT / "contracts" / "dual-language-surface-inventory-v1.json").read_text(
            encoding="utf-8"
        )
    )
    worklist = (
        ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-goal-fine-checklist.md"
    ).read_text(encoding="utf-8")
    lines = worklist.splitlines()
    header = "| Syscall | PostgreSQL | SQLite metadata | SQLite + Chroma | In-memory |"
    header_index = lines.index(header)
    backends = [
        "postgresql",
        "sqlite-metadata",
        "sqlite-chroma",
        "in-memory",
    ]
    rows: dict[str, list[str]] = {}
    for line in lines[header_index + 2 :]:
        if not line.startswith("| `"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        operation = cells[0].strip("`")
        assert operation not in rows, f"duplicate syscall ledger row: {operation}"
        assert len(cells) == len(backends) + 1, line
        rows[operation] = cells[1:]

    operations = inventory["syscall_catalogs"]["python"]["operations"]
    assert set(rows) == set(operations)
    assert len(rows) == len(operations) == 11
    assert sum(map(len, rows.values())) == 44
    for backend_name in backends:
        backend = inventory["rust_backend_syscalls"][backend_name]
        dispatched = set(backend["dispatches"])
        unavailable = set(backend["unavailable"])
        assert dispatched.isdisjoint(unavailable)
        assert dispatched | unavailable == set(operations)
        column = backends.index(backend_name)
        for operation, statuses in rows.items():
            expected = (
                "PASS: supported (live)"
                if operation in dispatched
                else "PASS: fail closed"
            )
            assert statuses[column] == expected, f"{backend_name}/{operation}"


def test_public_http_and_mcp_tasklets_name_executable_tests() -> None:
    inventory = json.loads(
        (ROOT / "contracts" / "dual-language-surface-inventory-v1.json").read_text(
            encoding="utf-8"
        )
    )
    route_map = json.loads(
        (ROOT / "contracts" / "http-route-tasklet-map-v1.json").read_text(
            encoding="utf-8"
        )
    )
    worklist = DUAL_LANGUAGE_WORKLIST_PATH.read_text(encoding="utf-8")
    implementation_tasklets = (
        ROOT / "kogwistar" / "docs" / "ADR-015-implementation-tasklets.md"
    ).read_text(encoding="utf-8")
    tasklet_rows = {
        cells[0].strip(): line
        for line in (worklist + "\n" + implementation_tasklets).splitlines()
        if line.startswith(("| FW-", "| SRV-"))
        for cells in [line.strip().strip("|").split("|")]
    }
    expected_tasklets = {item["tasklet_id"] for item in route_map["operations"]}
    for operation in inventory["mcp_operations"]:
        suffix = operation["name"].upper().replace(".", "-").replace("_", "-")
        expected_tasklets.update(
            {f"FW-03-04A-MCP-{suffix}", f"FW-03-04B-MCP-{suffix}"}
        )

    python_test_names: set[str] = set()
    for path in (ROOT / "tests").rglob("*.py"):
        python_test_names.update(
            re.findall(
                r"(?m)^\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(",
                path.read_text(encoding="utf-8"),
            )
        )
    rust_test_names: set[str] = set()
    for path in (ROOT / "rust" / "crates").rglob("*.rs"):
        if "tests" not in path.parts:
            continue
        rust_test_names.update(
            re.findall(
                r"(?m)^\s*(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                path.read_text(encoding="utf-8"),
            )
        )

    missing_rows = sorted(expected_tasklets - tasklet_rows.keys())
    missing_python_tests = []
    missing_rust_tests = []
    for operation in route_map["operations"]:
        tasklet_id = operation["tasklet_id"]
        tokens = set(
            re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", tasklet_rows.get(tasklet_id, ""))
        )
        if not tokens.intersection(python_test_names):
            missing_python_tests.append(tasklet_id)
        if not tokens.intersection(rust_test_names):
            missing_rust_tests.append(tasklet_id)

    missing_mcp_python_tests = []
    missing_mcp_rust_tests = []
    for operation in inventory["mcp_operations"]:
        suffix = operation["name"].upper().replace(".", "-").replace("_", "-")
        tasklet_ids = (
            f"FW-03-04A-MCP-{suffix}",
            f"FW-03-04B-MCP-{suffix}",
        )
        tokens = set(
            re.findall(
                r"\b[A-Za-z_][A-Za-z0-9_]*\b",
                " ".join(tasklet_rows.get(tasklet_id, "") for tasklet_id in tasklet_ids),
            )
        )
        if not tokens.intersection(python_test_names):
            missing_mcp_python_tests.append(operation["name"])
        if not tokens.intersection(rust_test_names):
            missing_mcp_rust_tests.append(operation["name"])

    assert not missing_rows, f"public operation tasklets missing: {missing_rows}"
    assert not missing_python_tests, (
        "HTTP tasklets lack executable Python test selectors: "
        f"{missing_python_tests}"
    )
    assert not missing_rust_tests, (
        "HTTP tasklets lack executable Rust test selectors: "
        f"{missing_rust_tests}"
    )
    assert not missing_mcp_python_tests, (
        "MCP operations lack executable Python test selectors: "
        f"{missing_mcp_python_tests}"
    )
    assert not missing_mcp_rust_tests, (
        "MCP operations lack executable Rust test selectors: "
        f"{missing_mcp_rust_tests}"
    )


def test_conversation_list_parity_tasklet_references_rust_route_assertions() -> None:
    worklist = DUAL_LANGUAGE_WORKLIST_PATH.read_text(encoding="utf-8")
    tasklet_id = "FW-03-03A-HTTP-GET-e0dc6609"
    row = next(
        line for line in worklist.splitlines() if line.startswith(f"| {tasklet_id} |")
    )
    rust_test_names = (
        "sqlite_chroma_receive_message_returns_scoped_acl_filtered_transcript",
        "postgres_conversation_routes_project_authorized_summary_and_"
        "transcript_when_dsn_available",
    )
    sqlite_source = (ROOT / "rust/crates/kogwistar-api/src/tests/sqlite_transcript_reads.rs").read_text(
        encoding="utf-8"
    )
    postgres_source = (
        ROOT / "rust/crates/kogwistar-api/src/tests/postgres_conversation_reads.rs"
    ).read_text(encoding="utf-8")

    assert "test_conversation_list_is_user_scoped_and_has_stable_response_shape" in row
    assert all(test_name in row for test_name in rust_test_names)
    assert 'read_request("/api/conversations"' in sqlite_source
    assert 'path_and_query: "/api/conversations".to_owned()' in postgres_source
    assert '"conversations": [{' in postgres_source
    assert (
        "rust_test=rust/crates/kogwistar-api/src/tests/postgres_conversation_reads.rs#"
        "postgres_conversation_routes_project_authorized_summary_and_"
        "transcript_when_dsn_available"
    ) in postgres_source


def test_add_index_entries_parity_tasklet_points_to_http_assertions() -> None:
    worklist = DUAL_LANGUAGE_WORKLIST_PATH.read_text(encoding="utf-8")
    tasklet_id = "FW-03-03A-HTTP-POST-7437a87e"
    row = next(
        line for line in worklist.splitlines() if line.startswith(f"| {tasklet_id} |")
    )
    rust_source = (
        ROOT / "rust/crates/kogwistar-api/src/tests/in_memory_semantic_retrieval.rs"
    ).read_text(encoding="utf-8")

    assert "test_add_index_entries_requires_write_role_and_keeps_payload" in row
    assert "in_memory_search_index_hybrid_is_scoped_and_acl_filtered" in row
    assert '"/api/add_index_entries"' in rust_source
    assert '"search_index.upsert"' in rust_source
    assert 'json!({"ok":true})' in rust_source
    assert '"an HTTP retry must not duplicate search-index events"' in rust_source
    assert "exactly two `search_index.upsert` events" in row
    assert (
        "python=kogwistar/server_mcp_with_admin.py#add_index_entries; "
        "fixture=contracts/golden/search-index-entry-v1.json"
    ) in rust_source


def test_dual_language_support_matrix_is_complete_and_conservative() -> None:
    crosswalk = json.loads(
        DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8")
    )
    matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))

    assert matrix["schema_version"] == 1
    assert matrix["status"] == "evidence-gated"
    assert matrix["policy"]["unverified_is_not_enabled"] is True
    assert matrix["policy"]["python_and_rust_are_maintained"] is True
    assert matrix["policy"]["deprecation_requires_separate_adr"] is True

    expected = {item["id"] for item in crosswalk["capabilities"]}
    entries = {item["id"]: item for item in matrix["capabilities"]}
    ownership = {
        item["capability"]: item
        for item in json.loads(
            (ROOT / "contracts" / "rust-port-v1.json").read_text(encoding="utf-8")
        )["capability_ownership"]
    }
    assert set(entries) == expected
    allowed = {"enabled", "opt-in", "disabled", "not-applicable"}
    for capability in entries.values():
        assert set(capability) == {"id", "python", "rust", "mixed"}
        for lane in ("python", "rust", "mixed"):
            decision = capability[lane]
            assert set(decision) == {"status", "evidence"}
            assert decision["status"] in allowed
            assert decision["evidence"].startswith("DL-")

    for item in crosswalk["capabilities"]:
        matrix_item = entries[item["id"]]
        if item["native_rust_path"] == "not-verified":
            assert matrix_item["rust"]["status"] != "enabled"

    checklist_path = ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-capability-checklist.md"
    checklist_entries = {
        line.split("|", 2)[1].strip(): line.split("|", 3)[2].strip()
        for line in checklist_path.read_text(encoding="utf-8").splitlines()
        if line.startswith("| DL-")
    }
    checklist_statuses = {
        evidence_id: status.split(" (", 1)[0]
        for evidence_id, status in checklist_entries.items()
    }
    worklist_rows = [
        line.split("|", 4)
        for line in DUAL_LANGUAGE_WORKLIST_PATH.read_text(encoding="utf-8").splitlines()
        if line.startswith("| FW-")
    ]
    fine_statuses_by_gate: dict[str, list[tuple[str, str, str]]] = {}
    for columns in worklist_rows:
        if len(columns) >= 5:
            fine_statuses_by_gate.setdefault(columns[2].strip(), []).append(
                (columns[1].strip(), columns[3].strip(), columns[4].strip(" |"))
            )

    for capability in entries.values():
        for lane in ("python", "rust", "mixed"):
            decision = capability[lane]
            evidence_id = decision["evidence"]
            assert evidence_id in checklist_entries, (
                f"{capability['id']}/{lane} references missing evidence {evidence_id}"
            )
            if lane == "mixed" and decision["status"] == "opt-in":
                assert _mixed_evidence_is_executable(
                    evidence_id, checklist_statuses, fine_statuses_by_gate
                ), (
                    f"{capability['id']}/mixed is opt-in but {evidence_id} "
                    "has no passing executable fine-grained evidence"
                )
            if decision["status"] == "enabled":
                if lane == "python":
                    assert ownership[capability["id"]][
                        "current_authoritative_writer"
                    ] == "python"


def test_mixed_opt_in_evidence_rejects_unstarted_or_unproven_gates() -> None:
    checklist = {
        "DL-14": "IN PROGRESS",
        "DL-15": "NOT STARTED",
    }
    worklist = {
        "DL-14": [("FW-14-01A", "PASS", "test_runtime.py::test_mixed_path")],
        "DL-15": [("FW-15-01", "NOT STARTED", "")],
    }

    assert _mixed_evidence_is_executable("DL-14", checklist, worklist)
    assert not _mixed_evidence_is_executable("DL-15", checklist, worklist)
    assert not _mixed_evidence_is_executable("DL-404", checklist, worklist)


def test_mixed_runtime_backend_combinations_are_frozen_to_passing_evidence() -> None:
    matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    profiles = matrix.get("mixed_execution_profiles")
    assert isinstance(profiles, list)
    assert len(profiles) == 1
    profile = profiles[0]
    assert profile["id"] == "rust-server-python-worker-v1"
    assert profile["status"] == "opt-in"
    assert set(profile["capabilities"]) == {"queues-leases-lanes", "workflow-runtime"}
    assert profile["worker_modes"] == ["sync", "async"]

    entries = {item["id"]: item for item in matrix["capabilities"]}
    for capability_id in profile["capabilities"]:
        assert entries[capability_id]["mixed"]["status"] == "enabled"

    expected_cells = {
        (runtime, backend)
        for runtime in ("CPython 3.12", "CPython 3.13", "CPython 3.14")
        for backend in ("sqlite", "sqlite-chroma", "pg")
    } | {
        ("PyPy 3.11", "sqlite"),
        ("PyPy 3.11", "sqlite-chroma"),
        ("PyPy 3.11", "pg"),
    }
    cells = profile["cells"]
    assert {(cell["python_runtime"], cell["backend"]) for cell in cells} == expected_cells

    worklist = {
        line.split("|", 4)[1].strip(): line.split("|", 4)
        for line in DUAL_LANGUAGE_WORKLIST_PATH.read_text(encoding="utf-8").splitlines()
        if line.startswith("| FW-")
    }
    for cell in cells:
        evidence_ids = cell["evidence"]
        assert evidence_ids
        for evidence_id in evidence_ids:
            columns = worklist[evidence_id]
            assert columns[2].strip() == "DL-14A"
            assert columns[3].strip() == "PASS"
            assert "test_python_worker_and_rust_native_step_interoperate_over_real_server" in columns[4]


def test_dual_language_checklist_ids_are_unique() -> None:
    checklist = (
        ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-capability-checklist.md"
    ).read_text(encoding="utf-8")
    rows = [line for line in checklist.splitlines() if line.startswith("| DL-")]
    gate_pattern = re.compile(
        r"\|\s*(DL-[A-Z0-9-]+)\s*\|\s*"
        r"(PASS|IN PROGRESS|NOT STARTED|FAIL|BLOCKED)"
        r"(?:\s*\([^|]*\))?\s*\|"
    )
    gates = [gate_pattern.match(row) for row in rows]
    ids = [gate.group(1) for gate in gates if gate is not None]

    assert rows
    assert all(gates), "every checklist row must use a recognized status"
    assert len(ids) == len(set(ids)), "dual-language checklist IDs must be unique"


def test_dual_language_checklist_counts_match_current_rows_and_baseline() -> None:
    checklist_path = (
        ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-capability-checklist.md"
    )
    checklist = checklist_path.read_text(encoding="utf-8")
    scope = checklist.split("## Scope Accounting", 1)[1].split(
        "## Design and inventory", 1
    )[0]
    row_pattern = re.compile(
        r"^\| (DL-[A-Z0-9-]+) \| (PASS|IN PROGRESS|NOT STARTED|FAIL|BLOCKED)"
        r"(?:\s*\([^|]*\))? \|",
        re.MULTILINE,
    )
    current = dict(row_pattern.findall(checklist))
    assert len(current) == len(row_pattern.findall(checklist))

    inventory = re.search(
        r"Current (?:(?:fine-grained )?evidence )?inventory: \*\*(\d+) items\*\* "
        r"\(\*\*(\d+) PASS, (\d+) IN PROGRESS, (\d+) NOT STARTED, "
        r"(\d+) FAIL, (\d+) BLOCKED; ([\d.]+)% PASS\*\*\)",
        scope,
    )
    assert inventory is not None
    total, passes, in_progress, not_started, failures, blocked = map(
        int, inventory.groups()[:6]
    )
    assert (total, passes, in_progress, not_started, failures, blocked) == (
        len(current),
        sum(status == "PASS" for status in current.values()),
        sum(status == "IN PROGRESS" for status in current.values()),
        sum(status == "NOT STARTED" for status in current.values()),
        sum(status == "FAIL" for status in current.values()),
        sum(status == "BLOCKED" for status in current.values()),
    )
    assert float(inventory.group(7)) == round(100 * passes / total, 1)

    baseline = subprocess.run(
        [
            "git",
            "show",
            "6130d04:kogwistar/docs/ADR-022-dual-language-capability-checklist.md",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
    )
    if baseline.returncode != 0:
        # Hosted CI uses a shallow checkout; current-row accounting still runs.
        return

    baseline_rows = dict(row_pattern.findall(baseline.stdout))
    assert len(baseline_rows) == 130
    assert set(baseline_rows) <= set(current)
    assert all(current[item_id] == "PASS" for item_id, status in baseline_rows.items() if status == "PASS")


def test_dual_language_goal_case_table_matches_pivot_rows() -> None:
    checklist = (
        ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-goal-closure-checklist.md"
    ).read_text(encoding="utf-8")
    table_header = "| Goal | Test case / selector | Status | Evidence or gap |"
    table = checklist.partition(table_header)[2]
    rows = []
    for line in table.splitlines():
        if line.startswith("| GOAL-"):
            rows.append(line)
        elif not line.startswith("|") and rows:
            break
    parsed = [[part.strip() for part in row.strip("|").split("|")] for row in rows]

    assert all(len(row) == 4 for row in parsed)
    assert all(row[2] in {"PASS", "IN PROGRESS", "NOT STARTED"} for row in parsed)
    counts = {
        status: sum(row[2] == status for row in parsed)
        for status in ("PASS", "IN PROGRESS", "NOT STARTED")
    }
    summary = re.search(
        r"Current: \*\*(\d+) PASS / (\d+) IN PROGRESS / "
        r"(\d+) NOT STARTED / (\d+) listed cases\*\*",
        checklist.partition("## Pivoted Test-Case Status")[2].split(
            "## Known Parity Gaps Outside Closed Tasklets", maxsplit=1
        )[0],
    )
    assert summary is not None
    assert tuple(map(int, summary.groups())) == (
        counts["PASS"],
        counts["IN PROGRESS"],
        counts["NOT STARTED"],
        len(parsed),
    )


def test_dual_language_goal_fine_summary_matches_tasklet_rows() -> None:
    path = ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-goal-fine-checklist.md"
    checklist = path.read_text(encoding="utf-8")
    rows = [line for line in checklist.splitlines() if line.startswith("| DLFC-")]
    statuses = [line.strip("|").split("|")[2].strip() for line in rows]
    counts = {
        status: statuses.count(status)
        for status in ("PASS", "IN PROGRESS", "NOT STARTED", "FAIL", "BLOCKED")
    }
    summary = re.search(
        r"\*\*Progress:\*\* \*\*(\d+)/(\d+) tasklets PASS \([^)]+\); "
        r"(\d+) IN PROGRESS; (\d+) NOT STARTED; (\d+) FAIL; (\d+) BLOCKED\.?\*\*",
        checklist,
    )

    assert summary is not None
    assert len(rows) == 18
    assert tuple(map(int, summary.groups())) == (
        counts["PASS"],
        len(rows),
        counts["IN PROGRESS"],
        counts["NOT STARTED"],
        counts["FAIL"],
        counts["BLOCKED"],
    )


def test_dlfc10_uses_fixed_selectors_not_an_unenumerated_matrix() -> None:
    path = ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-goal-fine-checklist.md"
    rows = _markdown_table_rows(path, "| DLFC-")
    dlfc10 = next(row for row in rows if row[0] == "DLFC-10")

    assert dlfc10[2] == "PASS"
    assert "fixed documented selectors passed" in dlfc10[3]
    assert "no separate operation/backend matrix gate" in dlfc10[3]
    assert re.search(r"matrix.{0,80}(?:open|remain)", dlfc10[3], re.IGNORECASE) is None

    closure_path = ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-goal-closure-checklist.md"
    closure_text = closure_path.read_text(encoding="utf-8")
    criteria = closure_text.split("## Closure Criteria", maxsplit=1)[1].split("\n## ", maxsplit=1)[0]
    fine_status = {row[0]: row[2] for row in rows}
    closure_rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in criteria.splitlines()
        if line.startswith("| GOAL-")
    ]
    closure = {row[0]: row[2].split()[0] for row in closure_rows}
    goal06_pass = all(fine_status[f"DLFC-{number:02d}"] == "PASS" for number in range(1, 13))
    goal08_pass = goal06_pass and all(
        fine_status[f"DLFC-{number:02d}"] == "PASS" for number in range(13, 18)
    )
    assert closure["GOAL-06"] == ("PASS" if goal06_pass else "OPEN")
    assert closure["GOAL-08"] == ("PASS" if goal08_pass else "OPEN")


def test_passed_fine_gates_name_existing_executable_tests() -> None:
    checklist = ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-goal-fine-checklist.md"
    checklist_text = checklist.read_text(encoding="utf-8")
    rows = _markdown_table_rows(checklist, "| DLFC-")
    python_tests = {
        name
        for path in (ROOT / "tests").rglob("*.py")
        for name in re.findall(
            r"(?m)^\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(",
            path.read_text(encoding="utf-8"),
        )
    }
    rust_tests = {
        name
        for path in (ROOT / "rust" / "crates").rglob("*.rs")
        for name in re.findall(
            r"(?m)^\s*#\[(?:tokio::)?test\b[^\]]*\]\s*"
            r"(?:(?:#\[[^\]]+\])\s*)*(?:async\s+)?fn\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*\(",
            path.read_text(encoding="utf-8"),
        )
    }

    missing_selectors = []
    for row in rows:
        gate_id, _goal, status, evidence = row[:4]
        if status != "PASS":
            continue
        evidence_scope = evidence
        if "detailed selector evidence remains in the dated entries below" in evidence.lower():
            section = re.search(
                rf"(?ms)^### {re.escape(gate_id)} Evidence Update.*?(?=^### |\Z)",
                checklist_text,
            )
            if section is not None:
                evidence_scope += section.group()
        python_refs = set(re.findall(r"\btest_[A-Za-z0-9_]+\b", evidence_scope)) & python_tests
        rust_refs = set(re.findall(r"\btests::([A-Za-z_][A-Za-z0-9_]*)\b", evidence_scope)) & rust_tests
        if not python_refs and not rust_refs:
            missing_selectors.append(gate_id)
    assert not missing_selectors, (
        "PASS fine gates must name an existing executable test selector: "
        f"{missing_selectors}"
    )


def test_dual_language_progress_snapshot_distinguishes_inventory_from_cutover() -> None:
    checklist = (
        ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-capability-checklist.md"
    ).read_text(encoding="utf-8")
    worklist = DUAL_LANGUAGE_WORKLIST_PATH.read_text(encoding="utf-8")
    manifest = json.loads(
        (ROOT / "contracts" / "rust-port-v1.json").read_text(encoding="utf-8")
    )
    adr015 = (ROOT / "docs" / "ADR-015-rust-port-capability-cutover.md").read_text(
        encoding="utf-8"
    )
    rust_targets = [
        item
        for item in manifest["capability_ownership"]
        if item["target_authoritative_writer"] == "rust"
    ]
    ready = [
        item["capability"] for item in rust_targets if item["rust_cutover_ready"]
    ]
    not_ready = [
        item["capability"] for item in rust_targets if not item["rust_cutover_ready"]
    ]

    assert len(ready) == 8
    assert set(ready) == {
        "deterministic-contracts",
        "sqlite-meta",
        "postgres-sequence-event-log",
        "projections-snapshots-run-registry",
        "queues-leases-lanes",
        "graph-pgvector",
        "workflow-runtime",
        "server-rest-sse-mcp-cli",
    }
    assert not_ready == []
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    server_support = next(
        item for item in support_matrix["capabilities"]
        if item["id"] == "server-rest-sse-mcp-cli"
    )
    assert server_support["rust"]["status"] == "enabled"
    assert "Full dual-language objective remains **NOT COMPLETE**" in checklist
    assert "All eight Rust-targeted manifest flags are now true" in checklist
    assert "server cutover readiness independently" in checklist
    assert "not unfinished implementation or overall migration progress" in worklist
    assert "**Declared Rust capability flags:** **8/8 Rust-targeted `rust_cutover_ready` flags are true**" in worklist
    assert "no syscall operations remain deferred" in worklist

    adr015_flags = {
        capability: value == "true"
        for capability, value in re.findall(
            r"(?m)^\| ([a-z0-9-]+) \| (true|false) \|", adr015
        )
    }
    assert adr015_flags == {
        item["capability"]: item["rust_cutover_ready"]
        for item in manifest["capability_ownership"]
    }
    assert "no route/syscall is pending" in adr015
    assert "does not claim universal Python/Rust parity" in adr015
    assert "**Overall status:** **NOT COMPLETE**" in (
        ROOT / "kogwistar" / "docs" / "ADR-022-dual-language-goal-closure-checklist.md"
    ).read_text(encoding="utf-8")


def test_adr015_capability_worklist_covers_fixed_incomplete_scope() -> None:
    worklist_path = (
        ROOT
        / "kogwistar"
        / "docs"
        / "ADR-015-capability-completion-worklist.md"
    )
    worklist = worklist_path.read_text(encoding="utf-8")
    tasklet_section = worklist.partition("## Tasklets")[2].partition("## Closure")[0]
    all_rows = [
        line
        for line in tasklet_section.splitlines()
        if re.match(r"\| (?:PGS|PRJ|QLL|GRF|WFR|SRV|REL)-[A-Z0-9-]+ \|", line)
    ]
    parents = [line for line in all_rows if "children:" in line]
    row_by_id = {
        re.match(r"\| ([A-Z0-9-]+) \|", line).group(1): line
        for line in all_rows
    }
    parent_ids = {re.match(r"\| ([A-Z0-9-]+) \|", line).group(1) for line in parents}
    rows = [
        line
        for line in all_rows
        if re.match(r"\| ([A-Z0-9-]+) \|", line).group(1) not in parent_ids
    ]
    referenced_children: set[str] = set()
    for parent in parents:
        parent_id = re.match(r"\| ([A-Z0-9-]+) \|", parent).group(1)
        child_match = re.search(r"children: ([A-Z0-9,-]+)", parent)
        assert child_match is not None, parent
        child_ids = child_match.group(1).split(",")
        assert len(child_ids) >= 2
        assert all(child_id in row_by_id for child_id in child_ids), parent
        assert not referenced_children.intersection(child_ids), parent
        referenced_children.update(child_ids)
        expected_children = {
            row_id
            for row_id in row_by_id
            if row_id.startswith(f"{parent_id}") and row_id != parent_id
        }
        assert set(child_ids) == expected_children, parent
        child_statuses = {
            re.search(
                r"\| (PASS|IN PROGRESS|NOT STARTED) \|", row_by_id[child_id]
            ).group(1)
            for child_id in child_ids
        }
        parent_status = re.search(r"\| (PASS|PARENT) \|", parent).group(1)
        if child_statuses == {"PASS"}:
            assert parent_status == "PASS", parent
        else:
            assert parent_status == "PARENT", parent
    detailed_children = {
        row_id for row_id in row_by_id if re.search(r"-\d+[A-Z]$", row_id)
    }
    assert referenced_children == detailed_children
    statuses = []
    for line in rows:
        match = re.search(r"\| (PASS|IN PROGRESS|NOT STARTED) \|", line)
        assert match is not None, line
        statuses.append(match.group(1))
    capability_ids = {
        re.search(r"\| ([A-Z]{3})-\d+ \| `([^`]+)` \|", line).group(2)
        for line in rows
        if re.match(r"\| (?:PGS|PRJ|QLL|GRF|WFR|SRV)-\d+ \|", line)
    }
    manifest = json.loads(
        (ROOT / "contracts" / "rust-port-v1.json").read_text(encoding="utf-8")
    )
    tracked_capabilities = {
        "postgres-sequence-event-log",
        "projections-snapshots-run-registry",
        "queues-leases-lanes",
        "graph-pgvector",
        "workflow-runtime",
        "server-rest-sse-mcp-cli",
    }

    assert len(parents) == 16
    assert len(rows) == 68
    pass_count = statuses.count("PASS")
    in_progress_count = statuses.count("IN PROGRESS")
    not_started_count = statuses.count("NOT STARTED")
    assert pass_count + in_progress_count + not_started_count == 68
    assert capability_ids == tracked_capabilities
    dual_language_contract = json.loads(
        (ROOT / "contracts" / "dual-language-capabilities-v1.json").read_text(
            encoding="utf-8"
        )
    )
    closure_section = worklist.partition("## Capability Gate Closure")[2].partition(
        "## Tasklets"
    )[0]
    closure_rows = [
        line.strip().strip("|").split("|")
        for line in closure_section.splitlines()
        if line.startswith("| `")
    ]
    expected_clauses = {
        (capability_id, clause)
        for capability_id in tracked_capabilities
        for clause in dual_language_contract["conformance_profiles"][capability_id]
    }
    actual_clauses = {
        (parts[0].strip().strip("`"), parts[1].strip().strip("`"))
        for parts in closure_rows
    }
    assert actual_clauses == expected_clauses
    assert len(closure_rows) == 22
    assert all(parts[2].strip() in {"OPEN", "PASS"} for parts in closure_rows)
    closed_clauses = sum(parts[2].strip() == "PASS" for parts in closure_rows)
    open_clauses = len(closure_rows) - closed_clauses
    assert (
        f"**Gate-clause progress:** **{closed_clauses}/22 PASS "
        f"({100 * closed_clauses / 22:.1f}%)**; **{open_clauses}/22 OPEN**."
    ) in worklist
    closure_status = {
        (parts[0].strip().strip("`"), parts[1].strip().strip("`")): parts[2].strip()
        for parts in closure_rows
    }
    assert sum(status == "PASS" for status in closure_status.values()) == 22
    assert sum(status == "OPEN" for status in closure_status.values()) == 0
    assert all(
        status == "PASS"
        for (capability, _clause), status in closure_status.items()
        if capability == "postgres-sequence-event-log"
    )
    assert all(
        status == "PASS"
        for (capability, _clause), status in closure_status.items()
        if capability == "projections-snapshots-run-registry"
    )
    assert all(
        status == "PASS"
        for (capability, _clause), status in closure_status.items()
        if capability == "queues-leases-lanes"
    )
    assert all(
        status == "PASS"
        for (capability, _clause), status in closure_status.items()
        if capability in {"graph-pgvector", "workflow-runtime"}
    )
    assert all(
        status == "PASS"
        for (capability, _clause), status in closure_status.items()
        if capability == "server-rest-sse-mcp-cli"
    )
    expected_progress = (
        f"**Tasklet progress:** **{pass_count}/68 PASS ({100 * pass_count / 68:.1f}%)**; "
        f"**{in_progress_count} IN PROGRESS**; **{not_started_count} NOT STARTED**."
    )
    assert expected_progress in worklist
    assert "| QLL-03 | `queues-leases-lanes` | PASS |" in worklist
    assert "| QLL-03A | `queues-leases-lanes` | PASS |" in worklist
    assert "| QLL-03B | `queues-leases-lanes` | PASS |" in worklist
    assert "| QLL-04 | `queues-leases-lanes` | PASS |" in worklist
    assert "| QLL-04A | `queues-leases-lanes` | PASS |" in worklist
    assert "| QLL-04B | `queues-leases-lanes` | PASS |" in worklist
    assert "| SRV-02B | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-02 | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-02C | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-03 | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-03C | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-04B | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-04 | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-04C | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-04D | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-05B | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-05 | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-05C | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-06A | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-06 | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-06B | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| SRV-06C | `server-rest-sse-mcp-cli` | PASS |" in worklist
    assert "| REL-04B | All six | PASS |" in worklist
    assert (
        "No separate customer traffic fleet or percentage canary is required"
        in worklist
    )


def test_unverified_runtime_matrix_lanes_are_not_enabled() -> None:
    matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    entries = {item["id"]: item for item in matrix["capabilities"]}

    for capability_id in ("chroma-adapter", "server-rest-sse-mcp-cli"):
        assert entries[capability_id]["python"]["status"] != "enabled"


def test_each_capability_gate_clause_names_an_executable_test() -> None:
    worklist_path = ROOT / "kogwistar" / "docs" / "ADR-015-capability-completion-worklist.md"
    worklist = worklist_path.read_text(encoding="utf-8")
    closure_section = worklist.partition("## Capability Gate Closure")[2].partition(
        "## Tasklets"
    )[0]
    rows = [
        line.strip().strip("|").split("|")
        for line in closure_section.splitlines()
        if line.startswith("| `")
    ]
    python_tests = {
        name
        for path in (ROOT / "tests").rglob("*.py")
        for name in re.findall(
            r"(?m)^\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(",
            path.read_text(encoding="utf-8"),
        )
    }
    python_tests_by_path = {
        path.relative_to(ROOT).as_posix(): set(
            re.findall(
                r"(?m)^\s*(?:async\s+)?def\s+(test_[A-Za-z0-9_]+)\s*\(",
                path.read_text(encoding="utf-8"),
            )
        )
        for path in (ROOT / "tests").rglob("*.py")
    }
    python_markers_by_path = {
        selector: markers
        for path in (ROOT / "tests").rglob("*.py")
        for selector, markers in _python_test_markers(
            path.read_text(encoding="utf-8"), path.relative_to(ROOT).as_posix()
        ).items()
    }
    python_gate_paths = (
        "scripts/durable_store_capability_gate.py",
        "scripts/runtime_authority_gate.py",
        "scripts/server_contract_gate.py",
    )
    python_gate_selectors = {
        value
        for path in python_gate_paths
        for value in (
            node.value
            for node in ast.walk(
                ast.parse((ROOT / path).read_text(encoding="utf-8"))
            )
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        )
        if value.startswith("tests/")
    }
    rust_ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    rust_ci_skips = set(re.findall(r"--skip\s+([A-Za-z_][A-Za-z0-9_]*)", rust_ci))
    ci_runs_fast_tests = bool(
        re.search(r'-m\s+"ci\s+and\s+not\s+ci_full', rust_ci)
    )
    ci_runs_full_tests = bool(re.search(r'-m\s+"ci_full\b', rust_ci))
    rust_test_files = [
        path
        for path in (ROOT / "rust" / "crates").rglob("*.rs")
        if "tests" in path.parts
    ]
    rust_tests_by_path = {
        path.relative_to(ROOT).as_posix(): set(
            re.findall(
                r"(?m)^\s*(?:async\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                path.read_text(encoding="utf-8"),
            )
        )
        for path in rust_test_files
    }

    assert len(rows) == 22
    for row in rows:
        capability, clause, status, evidence = (cell.strip() for cell in row[:4])
        evidence = evidence.strip()
        python_refs = re.findall(
            r"`(tests/[^`]+?\.py)::(test_[A-Za-z0-9_]+)`", evidence
        )
        rust_refs = re.findall(
            r"`(rust/[^`]+?\.rs)::([A-Za-z_][A-Za-z0-9_]*)`", evidence
        )
        for path, name in python_refs:
            source_path = ROOT / path
            assert source_path.is_file(), f"{capability}/{clause}: missing {path}"
            source = source_path.read_text(encoding="utf-8")
            assert re.search(
                rf"(?m)^\s*(?:async\s+)?def\s+{re.escape(name)}\s*\(", source
            ), f"{capability}/{clause}: missing pytest test {path}::{name}"
        for path, name in rust_refs:
            assert name in rust_tests_by_path.get(path, set()), (
                f"{capability}/{clause}: missing Rust test {path}::{name}"
            )

        mentioned_python_tests = set(
            re.findall(r"\btest_[A-Za-z0-9_]+\b", evidence)
        ) & python_tests
        mentioned_rust_tests = set(
            re.findall(r"\btests::([A-Za-z_][A-Za-z0-9_]*)", evidence)
        )
        mentioned_rust_tests.update(name for _, name in rust_refs)
        declared_rust_tests = {
            name for names in rust_tests_by_path.values() for name in names
        }
        assert mentioned_python_tests or mentioned_rust_tests & declared_rust_tests, (
            f"{capability}/{clause} {status}: evidence lacks a declared test selector"
        )
        selected_explicit_python_refs = all(
            _python_test_is_selected(
                path,
                name,
                python_gate_selectors,
                python_markers_by_path,
                ci_runs_fast_tests=ci_runs_fast_tests,
                ci_runs_full_tests=ci_runs_full_tests,
            )
            for path, name in python_refs
        )
        explicit_python_names = {name for _, name in python_refs}
        unqualified_python_tests = mentioned_python_tests - explicit_python_names
        selected_unqualified_python_tests = all(
            any(
                _python_test_is_selected(
                    path,
                    name,
                    python_gate_selectors,
                    python_markers_by_path,
                    ci_runs_fast_tests=ci_runs_fast_tests,
                    ci_runs_full_tests=ci_runs_full_tests,
                )
                for path, names in python_tests_by_path.items()
                if name in names
            )
            for name in unqualified_python_tests
        )
        selected_python_tests = (
            selected_explicit_python_refs and selected_unqualified_python_tests
        )
        selected_rust_tests = (
            bool(rust_refs)
            and "cargo test --workspace" in rust_ci
            and not any(name in rust_ci_skips for _, name in rust_refs)
        )
        assert selected_python_tests or selected_rust_tests, (
            f"{capability}/{clause}: cited tests are not selected by a capability gate or CI"
        )


def test_each_authoritative_capability_has_owner_and_rollback() -> None:
    manifest = _manifest()
    capabilities = manifest["capability_ownership"]
    expected = {
        "deterministic-contracts",
        "sqlite-meta",
        "postgres-sequence-event-log",
        "projections-snapshots-run-registry",
        "queues-leases-lanes",
        "graph-pgvector",
        "chroma-adapter",
        "workflow-runtime",
        "server-rest-sse-mcp-cli",
    }

    assert {item["capability"] for item in capabilities} == expected
    for item in capabilities:
        assert item["configuration"].startswith("KOGWISTAR_IMPL_")
        assert item["current_authoritative_writer"]
        assert item["target_authoritative_writer"]
        assert isinstance(item.get("rust_cutover_ready"), bool)
        assert item["rollback"]


def test_projection_snapshot_registry_is_cutover_ready_after_merged_acceptance() -> None:
    capability_id = "projections-snapshots-run-registry"
    ownership = next(
        item
        for item in _manifest()["capability_ownership"]
        if item["capability"] == capability_id
    )
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item for item in support_matrix["capabilities"] if item["id"] == capability_id
    )
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    coverage = next(
        item for item in conformance["capabilities"] if item["id"] == capability_id
    )

    assert ownership["configuration"] == "KOGWISTAR_IMPL_META_STORE"
    assert ownership["current_authoritative_writer"] == "python"
    assert ownership["target_authoritative_writer"] == "rust"
    assert ownership["rust_cutover_ready"] is True
    assert support["python"]["status"] == "enabled"
    assert support["rust"]["status"] == "enabled"
    assert support["mixed"]["status"] == "enabled"
    assert coverage["rust_coverage"] == "cutover-ready"
    assert "CI #859" in coverage["mixed_coverage"]
    assert {
        "projection-rebuild-and-snapshot-parity",
        "restart-resume-and-stale-state",
    } <= set(conformance["conformance_profiles"]["projections-snapshots-run-registry"])


def test_queue_capability_is_enabled_after_merged_conformance_gates_pass() -> None:
    capability_id = "queues-leases-lanes"
    ownership = next(
        item
        for item in _manifest()["capability_ownership"]
        if item["capability"] == capability_id
    )
    selector = next(
        item
        for item in _manifest()["implementation_selectors"]
        if item["name"] == ownership["configuration"]
    )
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item for item in support_matrix["capabilities"] if item["id"] == capability_id
    )
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    coverage = next(
        item for item in conformance["capabilities"] if item["id"] == capability_id
    )

    assert ownership["configuration"] == "KOGWISTAR_IMPL_META_STORE"
    assert ownership["current_authoritative_writer"] == "python"
    assert ownership["target_authoritative_writer"] == "rust"
    assert ownership["rust_cutover_ready"] is True
    assert selector["default"] == "python"
    assert set(selector["accepted_modes"]) == {"python", "shadow", "rust"}
    assert support["python"]["status"] == "enabled"
    assert support["rust"]["status"] == "enabled"
    assert support["mixed"]["status"] == "enabled"
    assert coverage["rust_coverage"] == "cutover-ready"
    assert "CI #859" in coverage["mixed_coverage"]


def test_merged_ci_refresh_covers_all_four_and_promotes_cutover() -> None:
    expected_capabilities = {
        "postgres-sequence-event-log",
        "projections-snapshots-run-registry",
        "queues-leases-lanes",
        "graph-pgvector",
    }
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = {item["id"]: item for item in support_matrix["capabilities"]}
    coverage = {item["id"]: item for item in conformance["capabilities"]}

    for capability_id in expected_capabilities:
        assert coverage[capability_id]["rust_coverage"] == "cutover-ready"
        assert "CI #859" in coverage[capability_id]["mixed_coverage"]
        assert support[capability_id]["rust"]["status"] == "enabled"
        assert support[capability_id]["mixed"]["status"] == "enabled"


def test_graph_pgvector_capability_is_enabled_after_graph_conformance_passes() -> None:
    capability_id = "graph-pgvector"
    ownership = next(
        item
        for item in _manifest()["capability_ownership"]
        if item["capability"] == capability_id
    )
    selector = next(
        item
        for item in _manifest()["implementation_selectors"]
        if item["name"] == ownership["configuration"]
    )
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item for item in support_matrix["capabilities"] if item["id"] == capability_id
    )
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    coverage = next(
        item for item in conformance["capabilities"] if item["id"] == capability_id
    )

    assert ownership["configuration"] == "KOGWISTAR_IMPL_GRAPH_STORE"
    assert ownership["current_authoritative_writer"] == "python"
    assert ownership["target_authoritative_writer"] == "rust"
    assert ownership["rust_cutover_ready"] is True
    assert selector["default"] == "python"
    assert set(selector["accepted_modes"]) == {"python", "shadow", "rust"}
    assert support["python"]["status"] == "enabled"
    assert support["rust"]["status"] == "enabled"
    assert support["mixed"]["status"] == "enabled"
    assert coverage["rust_coverage"] == "cutover-ready"
    assert {
        "graph-acl-namespace-and-source-evidence-parity",
        "transaction-and-vector-index-reopen-parity",
    } <= set(conformance["conformance_profiles"][capability_id])


def test_python_chroma_facade_and_rust_chroma_service_are_distinct() -> None:
    capability_id = "chroma-adapter"
    ownership = next(
        item
        for item in _manifest()["capability_ownership"]
        if item["capability"] == capability_id
    )
    selector = next(
        item
        for item in _manifest()["implementation_selectors"]
        if item["name"] == ownership["configuration"]
    )
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item for item in support_matrix["capabilities"] if item["id"] == capability_id
    )
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    coverage = next(
        item for item in conformance["capabilities"] if item["id"] == capability_id
    )

    assert ownership["configuration"] == "KOGWISTAR_IMPL_GRAPH_STORE"
    assert ownership["target_authoritative_writer"] == "python-adapter"
    assert ownership["rust_cutover_ready"] is False
    assert selector["default"] == "python"
    assert set(selector["accepted_modes"]) == {"python", "shadow", "rust"}
    assert support["python"]["status"] == "opt-in"
    assert support["rust"]["status"] == "not-applicable"
    assert support["mixed"]["status"] == "disabled"
    assert coverage["rust_coverage"] == "python-only"
    assert coverage["mixed_coverage"] == (
        "verified-by-current-source-chroma-interop-suite"
    )
    assert set(conformance["conformance_profiles"][capability_id]) == {
        "python-chroma-contract",
        "single-writer-and-isolated-shadow-read",
    }
    rust_service = next(
        item
        for item in _manifest()["capability_ownership"]
        if item["capability"] == "server-rest-sse-mcp-cli"
    )
    assert rust_service["rust_cutover_ready"] is True
    assert rust_service["target_authoritative_writer"] == "rust"
    rust_sqlite_service = (
        ROOT / "rust" / "crates" / "kogwistar-api" / "src" / "sections" / "sqlite_service.rs"
    ).read_text(encoding="utf-8")
    assert "ChromaGraphStore::connect_entity_collections" in rust_sqlite_service
    rust_runtime_config = (
        ROOT
        / "rust"
        / "crates"
        / "kogwistar-api"
        / "src"
        / "sections"
        / "contracts_and_runtime.rs"
    ).read_text(encoding="utf-8")
    assert "KOGWISTAR_CHROMA_ENDPOINT" in rust_runtime_config
    chroma_tests = (
        ROOT / "tests" / "server" / "test_rust_api_chroma_interop_live.py"
    ).read_text(encoding="utf-8")
    assert "def test_rust_graph_mutation_is_readable_by_python_over_chroma" in chroma_tests
    assert "def test_python_chroma_projection_is_read_and_reconciled_by_rust_server" in chroma_tests
    assert "def test_python_stage1_is_promoted_by_rust_native_worker" in chroma_tests
    assert "def test_rust_metadata_stage1_is_promoted_by_python_worker" in chroma_tests


def test_sqlite_meta_mixed_coverage_matches_ci_runtime_matrix() -> None:
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    coverage = next(
        item for item in conformance["capabilities"] if item["id"] == "sqlite-meta"
    )["mixed_coverage"]
    workflow = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    invariant_tests = (ROOT / "tests" / "core" / "test_sqlite_context_invariant.py").read_text(
        encoding="utf-8"
    )
    handoff_tests = (
        ROOT / "tests" / "core" / "test_rust_meta_sqlite_authority.py"
    ).read_text(encoding="utf-8")
    pypy_requirements = (
        ROOT / "requirements-pypy-3.11-experimental.txt"
    ).read_text(encoding="utf-8")

    assert "Windows CPython/Rust cross-process ownership" in coverage
    assert "POSIX CPython matrix (Ubuntu 3.12-3.14, macOS 3.13) passed CI #859" in coverage
    assert "PyPy 3.11 Rust-server/Python-worker HTTP interoperability passed CI #860" in coverage
    assert "Direct in-process PyO3 SQLite-meta binding remains unsupported" in coverage
    assert "sqlite-architectural-invariants:" in workflow
    assert "os: ubuntu-latest" in workflow
    assert "python-version: \"3.12\"" in workflow
    assert "python-version: \"3.13\"" in workflow
    assert "python-version: \"3.14\"" in workflow
    assert "os: macos-latest" in workflow
    assert "tests/core/test_sqlite_context_invariant.py -q" in workflow
    assert "tests/core/test_rust_meta_sqlite_authority.py" in workflow
    assert "test_cross_process_store_open_race_on_new_database_has_one_owner" in invariant_tests
    assert "test_manifest_advertised_sqlite_meta_run_round_trip_and_python_rollback" in handoff_tests
    assert "native extension" in pypy_requirements


def test_workflow_runtime_selector_keeps_python_default_with_rust_enabled() -> None:
    capability_id = "workflow-runtime"
    ownership = next(
        item
        for item in _manifest()["capability_ownership"]
        if item["capability"] == capability_id
    )
    selector = next(
        item
        for item in _manifest()["implementation_selectors"]
        if item["name"] == ownership["configuration"]
    )
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item for item in support_matrix["capabilities"] if item["id"] == capability_id
    )
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    coverage = next(
        item for item in conformance["capabilities"] if item["id"] == capability_id
    )

    assert ownership["configuration"] == "KOGWISTAR_IMPL_RUNTIME"
    assert ownership["current_authoritative_writer"] == "python"
    assert ownership["target_authoritative_writer"] == "rust"
    assert ownership["rust_cutover_ready"] is True
    assert selector["default"] == "python"
    assert set(selector["accepted_modes"]) == {"python", "shadow", "rust"}
    assert support["python"]["status"] == "enabled"
    assert support["rust"]["status"] == "enabled"
    assert support["mixed"]["status"] == "enabled"
    assert coverage["rust_coverage"] == "cutover-ready"
    assert {
        "transition-route-and-checkpoint-parity",
        "worker-version-environment-and-replay-contract",
        "trace-provenance-and-cancellation",
    } <= set(conformance["conformance_profiles"][capability_id])


def test_rest_capability_is_cutover_ready_without_deferred_routes() -> None:
    capability_id = "server-rest-sse-mcp-cli"
    ownership = next(
        item
        for item in _manifest()["capability_ownership"]
        if item["capability"] == capability_id
    )
    selector = next(
        item
        for item in _manifest()["implementation_selectors"]
        if item["name"] == ownership["configuration"]
    )
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item for item in support_matrix["capabilities"] if item["id"] == capability_id
    )
    server_gaps = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))[
        "rust_server_gaps"
    ]

    assert ownership["configuration"] == "KOGWISTAR_IMPL_SERVER"
    assert ownership["rust_cutover_ready"] is True
    assert selector["default"] == "python"
    assert set(selector["accepted_modes"]) == {"python", "rust"}
    assert support["python"]["status"] == "opt-in"
    assert support["rust"]["status"] == "enabled"
    assert support["mixed"]["status"] == "enabled"
    assert server_gaps["status"] == "closed"
    assert ["DELETE", "/admin/doc/{doc_id}"] not in server_gaps["pending_routes"]


def test_sse_support_is_enabled_after_ordering_and_resume_parity() -> None:
    capability_id = "server-rest-sse-mcp-cli"
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item for item in support_matrix["capabilities"] if item["id"] == capability_id
    )
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    coverage = next(
        item for item in conformance["capabilities"] if item["id"] == capability_id
    )

    assert support["rust"]["status"] == "enabled"
    assert support["mixed"]["status"] == "enabled"
    assert coverage["rust_coverage"] == "cutover-ready"
    assert "sse-ordering-and-resume" in conformance["conformance_profiles"][capability_id]


def test_mcp_support_has_no_pending_syscalls_after_cutover_acceptance() -> None:
    capability_id = "server-rest-sse-mcp-cli"
    manifest = _manifest()
    selector = next(
        item
        for item in manifest["implementation_selectors"]
        if item["name"] == "KOGWISTAR_IMPL_SERVER"
    )
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item for item in support_matrix["capabilities"] if item["id"] == capability_id
    )
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    coverage = next(
        item for item in conformance["capabilities"] if item["id"] == capability_id
    )
    deferred_syscalls = set(manifest["server_operation_deferrals"]["syscall_group"]["operations"])

    assert selector["default"] == "python"
    assert set(selector["accepted_modes"]) == {"python", "rust"}
    assert support["rust"]["status"] == "enabled"
    assert support["mixed"]["status"] == "enabled"
    assert coverage["rust_coverage"] == "cutover-ready"
    assert {
        "openapi-and-mcp-contract-parity",
        "authentication-acl-namespace-and-capability-parity",
    } <= set(conformance["conformance_profiles"][capability_id])
    assert deferred_syscalls == set()
    assert conformance["rust_server_gaps"]["status"] == "closed"
    assert set(conformance["rust_server_gaps"]["pending_syscalls"]) == set()


def test_python_cli_remains_http_client_for_rust_selected_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from kogwistar.cli import main

    monkeypatch.setenv("KOGWISTAR_IMPL_SERVER", "rust")
    request: dict[str, object] = {}

    def record_request(**kwargs: object) -> dict[str, object]:
        request.update(kwargs)
        return {"conversation_id": "conv-1", "turns": []}

    def native_must_not_load() -> object:
        raise AssertionError("HTTP client CLI must not load the in-process Rust extension")

    monkeypatch.setattr("kogwistar.cli._request_json", record_request)
    monkeypatch.setattr("kogwistar._rust_bridge._load_extension", native_must_not_load)

    assert main(
        [
            "api",
            "conversation",
            "conversation.get_transcript",
            "--conversation-id",
            "conv-1",
            "--base-url",
            "http://rust-server",
        ]
    ) == 0

    assert request == {
        "method": "GET",
        "url": "http://rust-server/api/conversations/conv-1/turns",
    }
    assert json.loads(capsys.readouterr().out) == {"conversation_id": "conv-1", "turns": []}


def test_python_cli_http_client_sends_optional_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    from kogwistar.cli import _request_json

    monkeypatch.setenv("KOGWISTAR_API_TOKEN", "secret-test-token")
    seen: dict[str, str | None] = {}

    def respond(request: httpx.Request) -> httpx.Response:
        seen["authorization"] = request.headers.get("authorization")
        return httpx.Response(200, json={"ok": True})

    original_client = httpx.Client
    monkeypatch.setattr(
        "kogwistar.cli.httpx.Client",
        lambda *, timeout: original_client(
            timeout=timeout, transport=httpx.MockTransport(respond)
        ),
    )

    assert _request_json(method="GET", url="http://rust-server/health") == {"ok": True}
    assert seen["authorization"] == "Bearer secret-test-token"


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            [
                "conversation.create",
                "--user-id",
                "alice",
                "--conversation-id",
                "c-2",
                "--start-node-id",
                "n-start",
            ],
            {
                "method": "POST",
                "url": "http://rust-server/api/conversations",
                "json_body": {
                    "user_id": "alice",
                    "conversation_id": "c-2",
                    "start_node_id": "n-start",
                },
            },
        ),
        (
            [
                "conversation.ask",
                "--conversation-id",
                "c-3",
                "--text",
                "hello",
            ],
            {
                "method": "POST",
                "url": "http://rust-server/api/conversations/c-3/turns:answer",
                "json_body": {
                    "text": "hello",
                    "user_id": None,
                    "workflow_id": "agentic_answering.v2",
                },
            },
        ),
        (
            ["conversation.run_status", "--run-id", "r-4"],
            {"method": "GET", "url": "http://rust-server/api/runs/r-4"},
        ),
        (
            ["conversation.cancel_run", "--run-id", "r-5"],
            {"method": "POST", "url": "http://rust-server/api/runs/r-5/cancel"},
        ),
    ],
)
def test_python_cli_conversation_operations_match_rust_http_contract(
    command: list[str], expected: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}

    def record_request(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr("kogwistar.cli._request_json", record_request)

    assert main(["api", "conversation", *command, "--base-url", "http://rust-server"]) == 0
    assert observed == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            ["workflow.run_status", "--run-id", "r-6"],
            {"method": "GET", "url": "http://rust-server/api/workflow/runs/r-6"},
        ),
        (
            ["workflow.run_cancel", "--run-id", "r-7"],
            {
                "method": "POST",
                "url": "http://rust-server/api/workflow/runs/r-7/cancel",
            },
        ),
        (
            [
                "workflow.run_events",
                "--run-id",
                "r-8",
                "--after-seq",
                "4",
                "--limit",
                "9",
            ],
            {
                "method": "GET",
                "url": "http://rust-server/api/workflow/runs/r-8/events",
                "params": {"after_seq": 4},
            },
        ),
    ],
)
def test_python_cli_workflow_run_operations_match_rust_http_contract(
    command: list[str], expected: dict[str, object], monkeypatch: pytest.MonkeyPatch
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}

    def record_request(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr("kogwistar.cli._request_json", record_request)

    assert main(["api", "workflow", *command, "--base-url", "http://rust-server"]) == 0
    assert observed == expected


@pytest.mark.parametrize(
    ("command", "expected_body"),
    [
        (
            ["--workflow-id", "agent.v1", "--conversation-id", "c-9"],
            {
                "workflow_id": "agent.v1",
                "conversation_id": "c-9",
                "turn_node_id": None,
                "user_id": None,
                "initial_state": {},
                "priority_class": "foreground",
                "token_budget": None,
                "time_budget_ms": None,
            },
        ),
        (
            [
                "--workflow-id",
                "agent.v1",
                "--conversation-id",
                "c-10",
                "--turn-node-id",
                "n-10",
                "--user-id",
                "alice",
                "--initial-state",
                '{"answer":7,"nested":[true]}',
                "--priority-class",
                "background",
                "--token-budget",
                "128",
                "--time-budget-ms",
                "5000",
            ],
            {
                "workflow_id": "agent.v1",
                "conversation_id": "c-10",
                "turn_node_id": "n-10",
                "user_id": "alice",
                "initial_state": {"answer": 7, "nested": [True]},
                "priority_class": "background",
                "token_budget": 128,
                "time_budget_ms": 5000,
            },
        ),
    ],
)
def test_python_cli_workflow_run_submit_matches_rust_http_contract(
    command: list[str],
    expected_body: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}

    def record_request(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"run_id": "r-test", "status": "queued"}

    monkeypatch.setattr("kogwistar.cli._request_json", record_request)

    assert (
        main(
            [
                "api",
                "workflow",
                "workflow.run_submit",
                *command,
                "--base-url",
                "http://rust-server",
            ]
        )
        == 0
    )
    assert observed == {
        "method": "POST",
        "url": "http://rust-server/api/workflow/runs",
        "json_body": expected_body,
    }


def test_python_cli_workflow_checkpoint_get_matches_rust_http_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}

    def record_request(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"run_id": "r-11", "step_seq": 6, "state": {"answer": 42}}

    monkeypatch.setattr("kogwistar.cli._request_json", record_request)

    assert (
        main(
            [
                "api",
                "workflow",
                "workflow.run_checkpoint_get",
                "--run-id",
                "r-11",
                "--step-seq",
                "6",
                "--base-url",
                "http://rust-server",
            ]
        )
        == 0
    )
    assert observed == {
        "method": "GET",
        "url": "http://rust-server/api/workflow/runs/r-11/checkpoints/6",
    }


def test_python_cli_workflow_resume_contract_matches_rust_http_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}

    def record_request(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"run_id": "r-12", "resumable": True}

    monkeypatch.setattr("kogwistar.cli._request_json", record_request)

    assert (
        main(
            [
                "api",
                "workflow",
                "workflow.run_resume_contract",
                "--run-id",
                "r-12",
                "--base-url",
                "http://rust-server",
            ]
        )
        == 0
    )
    assert observed == {
        "method": "GET",
        "url": "http://rust-server/api/workflow/runs/r-12/resume-contract",
    }


def test_python_cli_workflow_replay_matches_rust_http_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}

    def record_request(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"run_id": "r-13", "target_step_seq": 8, "state": {}}

    monkeypatch.setattr("kogwistar.cli._request_json", record_request)

    assert (
        main(
            [
                "api",
                "workflow",
                "workflow.run_replay",
                "--run-id",
                "r-13",
                "--target-step-seq",
                "8",
                "--base-url",
                "http://rust-server",
            ]
        )
        == 0
    )
    assert observed == {
        "method": "GET",
        "url": "http://rust-server/api/workflow/runs/r-13/replay",
        "params": {"target_step_seq": 8},
    }


def test_python_cli_workflow_resume_matches_rust_http_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}

    def record_request(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"run_id": "r-14", "status": "queued"}

    monkeypatch.setattr("kogwistar.cli._request_json", record_request)

    assert (
        main(
            [
                "api",
                "workflow",
                "workflow.run_resume",
                "--run-id",
                "r-14",
                "--suspended-node-id",
                "node-3",
                "--suspended-token-id",
                "token-4",
                "--workflow-id",
                "wf-5",
                "--conversation-id",
                "c-6",
                "--turn-node-id",
                "turn-7",
                "--client-result",
                '{"approved":true,"count":2}',
                "--base-url",
                "http://rust-server",
            ]
        )
        == 0
    )
    assert observed == {
        "method": "POST",
        "url": "http://rust-server/api/workflow/runs/r-14/resume",
        "json_body": {
            "suspended_node_id": "node-3",
            "suspended_token_id": "token-4",
            "client_result": {"approved": True, "count": 2},
            "workflow_id": "wf-5",
            "conversation_id": "c-6",
            "turn_node_id": "turn-7",
            "user_id": None,
        },
    }


@pytest.mark.parametrize("limit", [100, 23])
def test_python_cli_workflow_process_table_matches_rust_http_contract(
    limit: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}

    def record_request(**kwargs: object) -> dict[str, object]:
        observed.update(kwargs)
        return {"items": [{"run_id": "r-15"}]}

    monkeypatch.setattr("kogwistar.cli._request_json", record_request)
    command = [
        "api",
        "workflow",
        "workflow.process_table",
        "--status",
        "completed",
        "--workflow-id",
        "wf-15",
        "--conversation-id",
        "c-15",
    ]
    if limit != 100:
        command.extend(["--limit", str(limit)])

    assert main([*command, "--base-url", "http://rust-server"]) == 0
    assert observed == {
        "method": "GET",
        "url": "http://rust-server/api/workflow/operator/dashboard",
        "params": {"limit": limit},
    }


def test_python_cli_workflow_operator_dashboard_matches_rust_http_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {"items": []},
    )
    assert (
        main(
            [
                "api",
                "workflow",
                "workflow.operator_dashboard",
                "--limit",
                "17",
                "--base-url",
                "http://rust-server",
            ]
        )
        == 0
    )
    assert observed == {
        "method": "GET",
        "url": "http://rust-server/api/workflow/operator/dashboard",
        "params": {"limit": 17},
    }


def test_python_cli_workflow_visibility_snapshot_matches_rust_http_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {"visible": True},
    )
    assert (
        main(
            [
                "api",
                "workflow",
                "workflow.visibility_snapshot",
                "--base-url",
                "http://rust-server",
            ]
        )
        == 0
    )
    assert observed == {
        "method": "GET",
        "url": "http://rust-server/api/workflow/visibility",
    }


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            ["workflow.scheduler_timeline", "--run-id", "r-16", "--limit", "31"],
            {
                "method": "GET",
                "url": "http://rust-server/api/workflow/scheduler/timeline",
                "params": {"run_id": "r-16", "limit": 31},
            },
        ),
        (
            ["workflow.budget_snapshot"],
            {"method": "GET", "url": "http://rust-server/api/workflow/budget"},
        ),
        (
            ["workflow.budget_history"],
            {
                "method": "GET",
                "url": "http://rust-server/api/workflow/budget/history",
                "params": {"limit": 200},
            },
        ),
        (
            ["workflow.tool_audit", "--conversation-id", "c-16", "--limit", "41"],
            {
                "method": "GET",
                "url": "http://rust-server/api/workflow/tools/audit",
                "params": {"conversation_id": "c-16", "limit": 41},
            },
        ),
    ],
)
def test_python_cli_workflow_diagnostics_reads_match_rust_http_contract(
    command: list[str],
    expected: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert main(["api", "workflow", *command, "--base-url", "http://rust-server"]) == 0
    assert observed == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        (
            ["workflow.service_list"],
            {
                "method": "GET",
                "url": "http://rust-server/api/workflow/services",
                "params": {"limit": 200},
            },
        ),
        (
            ["workflow.service_get", "--service-id", "svc-17"],
            {"method": "GET", "url": "http://rust-server/api/workflow/services/svc-17"},
        ),
        (
            ["workflow.service_events", "--service-id", "svc-18", "--limit", "29"],
            {
                "method": "GET",
                "url": "http://rust-server/api/workflow/services/svc-18/events",
                "params": {"limit": 29},
            },
        ),
    ],
)
def test_python_cli_workflow_service_reads_match_rust_http_contract(
    command: list[str],
    expected: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert main(["api", "workflow", *command, "--base-url", "http://rust-server"]) == 0
    assert observed == expected


@pytest.mark.parametrize(
    ("command", "endpoint"),
    [
        ("workflow.service_enable", "enable"),
        ("workflow.service_disable", "disable"),
    ],
)
def test_python_cli_workflow_service_toggle_matches_rust_http_contract(
    command: str,
    endpoint: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert (
        main(
            [
                "api",
                "workflow",
                command,
                "--service-id",
                "svc-19",
                "--base-url",
                "http://rust-server",
            ]
        )
        == 0
    )
    assert observed == {
        "method": "POST",
        "url": f"http://rust-server/api/workflow/services/svc-19/{endpoint}",
    }


@pytest.mark.parametrize(
    ("command", "args", "path", "body"),
    [
        (
            "workflow.service_heartbeat",
            ["--service-id", "svc-21", "--instance-id", "worker-2", "--payload", '{"load":0.4}'],
            "/api/workflow/services/svc-21/heartbeat",
            {"instance_id": "worker-2", "payload": {"load": 0.4}},
        ),
        (
            "workflow.service_trigger",
            ["--service-id", "svc-22", "--trigger-type", "manual", "--payload", '{"source":"cli"}'],
            "/api/workflow/services/svc-22/trigger",
            {"trigger_type": "manual", "payload": {"source": "cli"}},
        ),
    ],
)
def test_python_cli_workflow_service_actions_match_rust_http_contract(
    command: str,
    args: list[str],
    path: str,
    body: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {"accepted": True},
    )
    assert (
        main(["api", "workflow", command, *args, "--base-url", "http://rust-server"])
        == 0
    )
    assert observed == {
        "method": "POST",
        "url": f"http://rust-server{path}",
        "json_body": body,
    }


@pytest.mark.parametrize(
    ("command", "args", "path", "params"),
    [
        (
            "workflow.services_repair",
            ["--limit", "37"],
            "/api/workflow/services/repair",
            {"limit": 37},
        ),
        (
            "workflow.message_orphans_repair",
            ["--inbox-id", "inbox-23", "--limit", "18"],
            "/api/workflow/messages/repair-orphans",
            {"inbox_id": "inbox-23", "limit": 18},
        ),
    ],
)
def test_python_cli_workflow_repairs_match_rust_http_contract(
    command: str,
    args: list[str],
    path: str,
    params: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert (
        main(["api", "workflow", command, *args, "--base-url", "http://rust-server"])
        == 0
    )
    assert observed == {
        "method": "POST",
        "url": f"http://rust-server{path}",
        "params": params,
    }


@pytest.mark.parametrize(
    ("command", "args", "path", "params"),
    [
        (
            "workflow.dead_letters",
            ["--limit", "33"],
            "/api/workflow/dead-letters",
            {"limit": 33},
        ),
        (
            "workflow.capabilities_snapshot",
            ["--subject", "alice"],
            "/api/workflow/capabilities",
            {"subject": "alice"},
        ),
    ],
)
def test_python_cli_workflow_queue_reads_match_rust_http_contract(
    command: str,
    args: list[str],
    path: str,
    params: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert (
        main(["api", "workflow", command, *args, "--base-url", "http://rust-server"])
        == 0
    )
    assert observed == {
        "method": "GET",
        "url": f"http://rust-server{path}",
        "params": params,
    }


def test_python_cli_workflow_blocked_runs_is_declared_but_not_dispatched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    requests: list[dict[str, object]] = []
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: requests.append(kwargs) or {},
    )
    with pytest.raises(SystemExit) as error:
        main(["api", "workflow", "workflow.blocked_runs", "--base-url", "http://rust-server"])

    assert error.value.code == 2
    assert requests == []


def test_python_cli_workflow_service_declare_matches_rust_payload_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert main(
        [
            "api",
            "workflow",
            "workflow.service_declare",
            "--service-id",
            "svc-31",
            "--service-kind",
            "maintenance",
            "--target-kind",
            "workflow",
            "--target-ref",
            "wf-31",
            "--target-config",
            '{"batch":4}',
            "--no-enabled",
            "--autostart",
            "--restart-policy",
            '{"max_retries":2}',
            "--heartbeat-ttl-ms",
            "45000",
            "--trigger-specs",
            '[{"kind":"manual"}]',
            "--base-url",
            "http://rust-server",
        ]
    ) == 0
    assert observed == {
        "method": "POST",
        "url": "http://rust-server/api/workflow/services",
        "json_body": {
            "service_id": "svc-31",
            "service_kind": "maintenance",
            "target_kind": "workflow",
            "target_ref": "wf-31",
            "target_config": {"batch": 4},
            "enabled": False,
            "autostart": True,
            "restart_policy": {"max_retries": 2},
            "heartbeat_ttl_ms": 45000,
            "trigger_specs": [{"kind": "manual"}],
        },
    }


@pytest.mark.parametrize(
    ("command", "args", "path", "body"),
    [
        (
            "workflow.capability_approve",
            [
                "--action",
                "workflow.run.submit",
                "--capabilities",
                '["workflow.run.submit","read_graph"]',
                "--subject",
                "alice",
            ],
            "/api/workflow/capabilities/approve",
            {
                "action": "workflow.run.submit",
                "capabilities": ["workflow.run.submit", "read_graph"],
                "subject": "alice",
            },
        ),
        (
            "workflow.capability_revoke",
            ["--capability", "read_graph"],
            "/api/workflow/capabilities/revoke",
            {"capability": "read_graph", "subject": None},
        ),
    ],
)
def test_python_cli_workflow_capability_mutations_match_rust_contract(
    command: str,
    args: list[str],
    path: str,
    body: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert (
        main(["api", "workflow", command, *args, "--base-url", "http://rust-server"])
        == 0
    )
    assert observed == {
        "method": "POST",
        "url": f"http://rust-server{path}",
        "json_body": body,
    }


def test_python_cli_workflow_dead_letter_replay_matches_rust_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert (
        main(
            [
                "api",
                "workflow",
                "workflow.dead_letter_replay",
                "--run-id",
                "run-32",
                "--base-url",
                "http://rust-server",
            ]
        )
        == 0
    )
    assert observed == {
        "method": "POST",
        "url": "http://rust-server/api/workflow/dead-letters/run-32/replay",
    }


@pytest.mark.parametrize(
    ("command", "args", "method", "path", "body"),
    [
        (
            "workflow.design_history",
            ["--workflow-id", "wf-41"],
            "GET",
            "/api/workflow/design/wf-41/history",
            None,
        ),
        (
            "workflow.design_undo",
            ["--workflow-id", "wf-42", "--designer-id", "designer-a"],
            "POST",
            "/api/workflow/design/wf-42/undo",
            {"designer_id": "designer-a"},
        ),
        (
            "workflow.design_redo",
            ["--workflow-id", "wf-43", "--designer-id", "designer-b"],
            "POST",
            "/api/workflow/design/wf-43/redo",
            {"designer_id": "designer-b"},
        ),
    ],
)
def test_python_cli_workflow_design_history_actions_match_rust_contract(
    command: str,
    args: list[str],
    method: str,
    path: str,
    body: dict[str, object] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert (
        main(["api", "workflow", command, *args, "--base-url", "http://rust-server"])
        == 0
    )
    expected: dict[str, object] = {"method": method, "url": f"http://rust-server{path}"}
    if body is not None:
        expected["json_body"] = body
    assert observed == expected


@pytest.mark.parametrize(
    ("command", "args", "method", "path", "body"),
    [
        (
            "workflow.design_node_upsert",
            [
                "--workflow-id",
                "wf-44",
                "--designer-id",
                "designer-c",
                "--label",
                "review",
                "--node-id",
                "node-7",
                "--op",
                "validate",
                "--start",
                "--terminal",
                "--no-fanout",
                "--metadata",
                '{"color":"blue"}',
            ],
            "POST",
            "/api/workflow/design/wf-44/nodes",
            {
                "designer_id": "designer-c",
                "node_id": "node-7",
                "label": "review",
                "op": "validate",
                "start": True,
                "terminal": True,
                "fanout": False,
                "metadata": {"color": "blue"},
            },
        ),
        (
            "workflow.design_edge_upsert",
            [
                "--workflow-id",
                "wf-45",
                "--designer-id",
                "designer-d",
                "--src",
                "node-a",
                "--dst",
                "node-b",
                "--edge-id",
                "edge-9",
                "--relation",
                "wf_branch",
                "--predicate",
                "approved",
                "--priority",
                "17",
                "--is-default",
                "--multiplicity",
                "many",
                "--metadata",
                '{"reason":"test"}',
            ],
            "POST",
            "/api/workflow/design/wf-45/edges",
            {
                "designer_id": "designer-d",
                "edge_id": "edge-9",
                "src": "node-a",
                "dst": "node-b",
                "relation": "wf_branch",
                "predicate": "approved",
                "priority": 17,
                "is_default": True,
                "multiplicity": "many",
                "metadata": {"reason": "test"},
            },
        ),
        (
            "workflow.design_node_delete",
            ["--workflow-id", "wf-46", "--designer-id", "designer-e", "--node-id", "node-8"],
            "DELETE",
            "/api/workflow/design/wf-46/nodes/node-8",
            {"designer_id": "designer-e"},
        ),
        (
            "workflow.design_edge_delete",
            ["--workflow-id", "wf-47", "--designer-id", "designer-f", "--edge-id", "edge-10"],
            "DELETE",
            "/api/workflow/design/wf-47/edges/edge-10",
            {"designer_id": "designer-f"},
        ),
    ],
)
def test_python_cli_workflow_design_mutations_match_rust_contract(
    command: str,
    args: list[str],
    method: str,
    path: str,
    body: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar.cli import main

    observed: dict[str, object] = {}
    monkeypatch.setattr(
        "kogwistar.cli._request_json",
        lambda **kwargs: observed.update(kwargs) or {},
    )
    assert (
        main(["api", "workflow", command, *args, "--base-url", "http://rust-server"])
        == 0
    )
    assert observed == {
        "method": method,
        "url": f"http://rust-server{path}",
        "json_body": body,
    }


def test_python_cli_invalid_api_arguments_exit_with_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from kogwistar.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(["api", "conversation", "conversation.get_transcript"])

    assert exit_info.value.code == 2
    assert "--conversation-id" in capsys.readouterr().err


def test_python_cli_missing_api_option_value_is_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from kogwistar.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "api",
                "conversation",
                "conversation.get_transcript",
                "--conversation-id",
                "--base-url",
                "http://127.0.0.1:1",
            ]
        )

    assert exit_info.value.code == 2
    assert "argument --conversation-id: expected one argument" in capsys.readouterr().err


def test_python_cli_unknown_api_option_is_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from kogwistar.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main(
            [
                "api",
                "conversation",
                "conversation.get_transcript",
                "--conversation-id",
                "conversation-1",
                "--mystery",
                "value",
            ]
        )

    assert exit_info.value.code == 2
    assert "unrecognized arguments: --mystery value" in capsys.readouterr().err


def test_cli_parity_remains_a_server_release_gate() -> None:
    capability_id = "server-rest-sse-mcp-cli"
    conformance = json.loads(DUAL_LANGUAGE_MANIFEST_PATH.read_text(encoding="utf-8"))
    coverage = next(
        item for item in conformance["capabilities"] if item["id"] == capability_id
    )

    assert coverage["rust_coverage"] == "cutover-ready"
    assert "cli-operation-and-error-parity" in conformance["conformance_profiles"][capability_id]


def test_implementation_selector_manifest_matches_runtime_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar import _rust_bridge as bridge
    from kogwistar import implementation_selection as selection

    manifest = _manifest()
    selector_rows = manifest["implementation_selectors"]
    selectors = {item["name"]: item for item in selector_rows}
    assert len(selectors) == len(selector_rows)
    assert set(selectors) == set(selection._IMPLEMENTATION_ENV_NAMES)
    assert set(manifest["implementation_modes"]) == {"python", "shadow", "rust"}
    capability_selectors = {
        item["configuration"] for item in manifest["capability_ownership"]
    }
    assert capability_selectors <= set(selectors)
    matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    assert not _rust_selector_link_errors(
        manifest["capability_ownership"], selectors, matrix["capabilities"]
    )

    rust_capability = next(
        item
        for item in matrix["capabilities"]
        if item["rust"]["status"] in {"enabled", "opt-in"}
    )
    rust_ownership = next(
        item
        for item in manifest["capability_ownership"]
        if item["capability"] == rust_capability["id"]
    )
    missing_selector = dict(selectors)
    missing_selector.pop(rust_ownership["configuration"])
    assert any(
        "references missing runtime selector" in error
        for error in _rust_selector_link_errors(
            manifest["capability_ownership"],
            missing_selector,
            matrix["capabilities"],
        )
    )

    selector_without_rust = {
        name: {
            **selector,
            "accepted_modes": [
                mode for mode in selector["accepted_modes"] if mode != "rust"
            ],
        }
        for name, selector in selectors.items()
    }
    assert any(
        "supports Rust without selector mode" in error
        for error in _rust_selector_link_errors(
            manifest["capability_ownership"],
            selector_without_rust,
            matrix["capabilities"],
        )
    )
    assert all(
        item["owner"] == "kogwistar.implementation_selection"
        and item["default"] == "python"
        for item in selector_rows
    )
    for item in selector_rows:
        fallback = item["fallback_selector"]
        assert fallback is None or fallback in selectors
        assert set(item["accepted_modes"]) <= set(manifest["implementation_modes"])

    readers = {
        "KOGWISTAR_IMPL_CONTRACTS": bridge.contract_implementation_mode,
        "KOGWISTAR_IMPL_META_STORE": bridge.meta_store_implementation_mode,
        "KOGWISTAR_IMPL_GRAPH_STORE": bridge.graph_store_implementation_mode,
        "KOGWISTAR_IMPL_RUNTIME": bridge.runtime_implementation_mode,
        "KOGWISTAR_IMPL_SERVER": bridge.server_implementation_mode,
        "KOGWISTAR_IMPL_POSTGRES_AUTHORITY": bridge.postgres_authority_implementation_mode,
    }
    for env_name in selection._IMPLEMENTATION_ENV_NAMES:
        monkeypatch.delenv(env_name, raising=False)

    for env_name, reader in readers.items():
        row = selectors[env_name]
        for mode in row["accepted_modes"]:
            for selector in selection._IMPLEMENTATION_ENV_NAMES:
                monkeypatch.delenv(selector, raising=False)
            monkeypatch.setenv(env_name, mode)
            assert reader() == mode, f"{env_name}={mode}"

        for selector in selection._IMPLEMENTATION_ENV_NAMES:
            monkeypatch.delenv(selector, raising=False)
        monkeypatch.setenv(env_name, "")
        with pytest.raises(ValueError):
            reader()

    for global_mode in manifest["implementation_modes"]:
        for selector in selection._IMPLEMENTATION_ENV_NAMES:
            monkeypatch.delenv(selector, raising=False)
        monkeypatch.setenv("KOGWISTAR_IMPL_MODE", global_mode)
        for env_name, reader in readers.items():
            row = selectors[env_name]
            if row["fallback_selector"] != "KOGWISTAR_IMPL_MODE":
                assert reader() == row["default"], f"{env_name} is independent"
            elif global_mode in row["accepted_modes"]:
                assert reader() == global_mode, f"{env_name} inherits {global_mode}"
            else:
                with pytest.raises(ValueError):
                    reader()

    for env_name, reader in readers.items():
        row = selectors[env_name]
        if row["fallback_selector"] != "KOGWISTAR_IMPL_MODE":
            continue
        for inherited_mode in manifest["implementation_modes"]:
            for explicit_mode in row["accepted_modes"]:
                for selector in selection._IMPLEMENTATION_ENV_NAMES:
                    monkeypatch.delenv(selector, raising=False)
                monkeypatch.setenv("KOGWISTAR_IMPL_MODE", inherited_mode)
                monkeypatch.setenv(env_name, explicit_mode)
                assert reader() == explicit_mode, f"{env_name} overrides {inherited_mode}"

    for selector in selection._IMPLEMENTATION_ENV_NAMES:
        monkeypatch.delenv(selector, raising=False)
    monkeypatch.setenv("KOGWISTAR_IMPL_MODE", "")
    for env_name, reader in readers.items():
        if selectors[env_name]["fallback_selector"] == "KOGWISTAR_IMPL_MODE":
            with pytest.raises(ValueError):
                reader()
        else:
            assert reader() == selectors[env_name]["default"]

    for selector in selection._IMPLEMENTATION_ENV_NAMES:
        monkeypatch.delenv(selector, raising=False)
    assert all(reader() == "python" for reader in readers.values())


def test_implementation_fallback_inventory_has_owned_behavior_and_evidence() -> None:
    inventory_path = ROOT / "contracts" / "implementation-fallbacks-v1.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    entries = inventory["entries"]
    expected = {
        "explicit-python-selection": "explicit_mode_selection",
        "shadow-oracle-result": "shadow_oracle_return",
        "metadata-filter-non-json": "python_compatibility_semantics",
        "short-id-non-json": "python_compatibility_semantics",
        "runtime-state-non-json": "python_compatibility_semantics",
        "rust-extension-unavailable": "fail_closed_error",
        "rust-postgres-projection-read-unsupported-shape": "fail_closed_error",
    }

    assert inventory["contract_version"] == 1
    assert {item["id"]: item["class"] for item in entries} == expected
    for item in entries:
        assert item["owner"]
        assert item["owner_symbol"]
        assert item["behavior"]
        assert item["source_marker"]
        assert item["evidence"]
        assert (ROOT / item["site"]).is_file()
        owner_module = importlib.import_module(item["owner"])
        assert Path(owner_module.__file__).resolve() == (ROOT / item["site"]).resolve()
        assert item["source_marker"] in (ROOT / item["site"]).read_text(encoding="utf-8")
        owner = owner_module
        for component in item["owner_symbol"].split("."):
            owner = getattr(owner, component)
        assert callable(owner), f"{item['owner']}:{item['owner_symbol']}"
        for evidence in item["evidence"]:
            test_path, test_name = evidence.split("::", 1)
            test_source = (ROOT / test_path).read_text(encoding="utf-8")
            assert f"def {test_name.split('[')[0]}(" in test_source


def test_manifest_deterministic_contract_selector_modes_and_unsupported_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kogwistar import _rust_bridge as bridge

    manifest = _manifest()
    capability = next(
        item
        for item in manifest["capability_ownership"]
        if item["capability"] == "deterministic-contracts"
    )
    selector = next(
        item
        for item in manifest["implementation_selectors"]
        if item["name"] == capability["configuration"]
    )
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item
        for item in support_matrix["capabilities"]
        if item["id"] == "deterministic-contracts"
    )

    assert capability["rust_cutover_ready"] is True
    assert capability["current_authoritative_writer"] == "python"
    assert support["python"]["status"] == "enabled"
    assert support["rust"]["status"] == "opt-in"
    assert support["mixed"]["status"] == "opt-in"
    assert selector["accepted_modes"] == ["python", "shadow", "rust"]

    expected = '{"key":"value"}'

    class CanonicalJsonExtension:
        def canonical_json(self, _payload: str) -> str:
            return expected

    for mode in selector["accepted_modes"]:
        monkeypatch.setenv(capability["configuration"], mode)
        monkeypatch.setattr(
            bridge,
            "_load_extension",
            lambda: CanonicalJsonExtension(),
        )
        assert bridge.contract_canonical_json(
            value={"key": "value"}, python_value=expected
        ) == expected

    monkeypatch.setenv(capability["configuration"], "native")

    def native_must_not_load() -> None:
        pytest.fail("unsupported selector loaded native code")

    monkeypatch.setattr(bridge, "_load_extension", native_must_not_load)
    with pytest.raises(ValueError, match="KOGWISTAR_IMPL_CONTRACTS"):
        bridge.contract_canonical_json(
            value={"key": "value"}, python_value=expected
        )


def test_manifest_postgres_event_log_selector_rejects_split_authority_cells() -> None:
    from kogwistar.implementation_selection import postgres_authority_selectors_aligned

    manifest = _manifest()
    capability = next(
        item
        for item in manifest["capability_ownership"]
        if item["capability"] == "postgres-sequence-event-log"
    )
    selectors = {item["name"]: item for item in manifest["implementation_selectors"]}
    support_matrix = json.loads(SUPPORT_MATRIX_PATH.read_text(encoding="utf-8"))
    support = next(
        item
        for item in support_matrix["capabilities"]
        if item["id"] == "postgres-sequence-event-log"
    )

    assert capability["configuration"] == "KOGWISTAR_IMPL_META_STORE"
    assert capability["rust_cutover_ready"] is True
    assert support["python"]["status"] == "enabled"
    assert support["rust"]["status"] == "enabled"
    assert support["mixed"]["status"] == "enabled"
    meta_modes = selectors["KOGWISTAR_IMPL_META_STORE"]["accepted_modes"]
    graph_modes = selectors["KOGWISTAR_IMPL_GRAPH_STORE"]["accepted_modes"]
    authority_modes = selectors["KOGWISTAR_IMPL_POSTGRES_AUTHORITY"]["accepted_modes"]

    assert postgres_authority_selectors_aligned(
        meta_mode="python", graph_mode="python", authority_mode="python"
    )
    assert postgres_authority_selectors_aligned(
        meta_mode="rust", graph_mode="rust", authority_mode="rust"
    )
    for meta_mode in meta_modes:
        for graph_mode in graph_modes:
            for authority_mode in authority_modes:
                aligned = meta_mode == graph_mode == authority_mode
                assert (
                    postgres_authority_selectors_aligned(
                        meta_mode=meta_mode,
                        graph_mode=graph_mode,
                        authority_mode=authority_mode,
                    )
                    is aligned
                ), (meta_mode, graph_mode, authority_mode)


def test_rust_port_manifest_preserves_consumer_event_envelopes() -> None:
    manifest = _manifest()
    events = {item["type"]: item for item in manifest["event_contracts"]}

    assert {"entity.upsert", "entity.tombstone", "entity_event"} <= events.keys()
    assert set(events["entity.tombstone"]["accepted_aliases"]) == {
        "entity.delete",
        "entity.remove",
    }
    assert events["entity_event"]["idempotency_key"] == "event_id"


def test_consumer_import_classifications_use_approved_statuses() -> None:
    manifest = _manifest()
    approved = {
        "preserved",
        "adapter-backed",
        "deprecated",
        "intentionally-deferred",
    }
    entries = manifest["consumer_import_classifications"]

    assert entries
    assert all(item["status"] in approved for item in entries)
    keys = [(item["module"], item["symbol"]) for item in entries]
    assert len(keys) == len(set(keys))


def test_committed_consumer_import_inventory_is_fully_classified() -> None:
    inventory = json.loads(
        CONSUMER_IMPORT_INVENTORY_PATH.read_text(encoding="utf-8")
    )

    assert inventory["contract_version"] == _manifest()["contract_version"]
    assert inventory["summary"]["records"] > 0
    assert inventory["summary"]["unclassified"] == 0
    assert all(
        details["commit"] for details in inventory["repositories"].values()
    )


def test_committed_non_openapi_goldens_have_no_drift() -> None:
    from scripts.rust_port_goldens import GOLDEN_ROOT, _encoded, golden_payloads

    for name, payload in golden_payloads(include_openapi=False).items():
        assert (GOLDEN_ROOT / name).read_text(encoding="utf-8") == _encoded(payload)


def test_committed_database_ddl_baseline_has_no_drift() -> None:
    from scripts.rust_port_schema_baseline import OUTPUT, _encoded, build_baseline

    baseline = build_baseline()
    assert baseline["sqlite"]["objects"]
    assert baseline["postgresql"]["statements"]
    assert OUTPUT.read_text(encoding="utf-8") == _encoded(baseline)


def test_grounded_parser_golden_validates_and_preserves_offsets() -> None:
    from kogwistar.engine_core.models import Document, Edge, Node

    fixture = json.loads(
        (ROOT / "contracts" / "golden" / "parser-grounded-output.json").read_text(
            encoding="utf-8"
        )
    )
    document = Document.model_validate(fixture["document"])
    nodes = [Node.model_validate(item) for item in fixture["nodes"]]
    edges = [Edge.model_validate(item) for item in fixture["edges"]]

    assert [node.mentions[0].spans[0].excerpt for node in nodes] == ["Alpha", "Beta"]
    assert document.content[0:5] == nodes[0].mentions[0].spans[0].excerpt
    assert document.content[12:16] == nodes[1].mentions[0].spans[0].excerpt
    assert document.content[6:11] == edges[0].mentions[0].spans[0].excerpt


def test_consumer_projection_goldens_cover_scope_delete_rebuild_and_drift() -> None:
    scoped = json.loads(
        (ROOT / "contracts" / "golden" / "scoped-graph-snapshot.json").read_text(
            encoding="utf-8"
        )
    )
    vault = json.loads(
        (ROOT / "contracts" / "golden" / "vault-projection.json").read_text(
            encoding="utf-8"
        )
    )

    assert all(
        entity["metadata"]["workspace_id"] == scoped["workspace_id"]
        and entity["metadata"]["graph_space"] == scoped["graph_space"]
        for entity in [*scoped["nodes"], *scoped["edges"]]
    )
    assert vault["expected"]["deleted_paths"]
    assert vault["expected"]["full_rebuild_equals_incremental"] is True
    assert vault["expected"]["drift"] == []


@pytest.mark.ci_full
def test_committed_openapi_golden_has_no_drift() -> None:
    from scripts.rust_port_goldens import GOLDEN_ROOT, _encoded, golden_payloads

    openapi = golden_payloads(include_openapi=True)["openapi.json"]
    assert (GOLDEN_ROOT / "openapi.json").read_text(encoding="utf-8") == _encoded(
        openapi
    )


def test_compat_report_identity_fingerprint_is_canonical() -> None:
    from scripts.rust_port_compat import _identity_fingerprint

    left = {"mode": "shadow", "commits": {"core": "abc", "app": "def"}}
    right = {"commits": {"app": "def", "core": "abc"}, "mode": "shadow"}
    expected = hashlib.sha256(
        json.dumps(
            left, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()

    assert _identity_fingerprint(left) == expected
    assert _identity_fingerprint(right) == expected


def test_compat_candidate_source_fingerprint_is_stable() -> None:
    from scripts.rust_port_compat import _candidate_source_fingerprint

    first = _candidate_source_fingerprint()
    assert len(first) == 64
    assert _candidate_source_fingerprint() == first


def test_consumer_inventory_scans_and_classifies_imports(tmp_path: Path) -> None:
    from scripts.rust_port_inventory import _classification_index, _scan_file

    source = tmp_path / "consumer.py"
    source.write_text(
        "import kogwistar.runtime\n"
        "from kogwistar import Node\n"
        "from kogwistar.runtime import WorkflowRuntime\n",
        encoding="utf-8",
    )
    manifest = _manifest()
    index = _classification_index(manifest)

    assert _scan_file(source) == [
        ("kogwistar.runtime", "<module>", 1),
        ("kogwistar", "Node", 2),
        ("kogwistar.runtime", "WorkflowRuntime", 3),
    ]
    assert index[("kogwistar", "Node")] == "preserved"
    assert index[("kogwistar.runtime", "WorkflowRuntime")] == "preserved"


@pytest.mark.parametrize(
    ("module_name", "symbol"),
    [
        (item["module"], symbol)
        for item in _manifest()["python_facade"]["modules"]
        for symbol in item["symbols"]
    ],
)
def test_frozen_python_facade_symbols_are_importable(
    module_name: str, symbol: str
) -> None:
    module = importlib.import_module(module_name)
    assert hasattr(module, symbol), f"missing frozen contract: {module_name}.{symbol}"

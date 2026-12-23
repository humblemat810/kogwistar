from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = [pytest.mark.ci, pytest.mark.core]


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
PYPI_WORKFLOW = ROOT / ".github" / "workflows" / "pypi-release.yml"
PYPI_REQUIREMENTS = ROOT / "requirements-pypy-3.11-experimental.txt"
CONSTRAINTS = ROOT / "constraints-pypy-3.12.txt"
ABI_AUDIT = ROOT / "scripts" / "pypy_ffi_symbol_audit.py"
DLOPEN_PROBE = ROOT / "scripts" / "pypy_native_extension_dlopen.py"


def test_pypy_local_runner_installs_dependencies_into_requested_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import run_pypy311_ci as runner

    calls: list[list[str]] = []

    def check_call(command: list[str], **_: object) -> None:
        calls.append(command)

    monkeypatch.setattr(runner.subprocess, "check_call", check_call)
    monkeypatch.setattr(runner.subprocess, "call", lambda *args, **kwargs: 0)
    monkeypatch.setattr(
        runner.sys,
        "argv",
        [str(ROOT / "scripts" / "run_pypy311_ci.py"), "--venv", str(tmp_path / "pypy")],
    )
    monkeypatch.delenv("KOGWISTAR_PYPY_VENV_ACTIVE", raising=False)

    assert runner.main() == 0
    assert calls[0][1:3] == ["-m", "venv"]
    assert calls[1][1:5] == ["-m", "pip", "install", "--upgrade"]
    assert calls[2][1:5] == ["-m", "pip", "install", "-r"]
    assert calls[2][-1] == str(ROOT / "requirements-pypy-3.11-experimental.txt")


def test_ci_keeps_automatic_nonblocking_pypy_native_probe() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")

    assert "pypy-beta-best-effort:" in workflow
    assert "continue-on-error: true" in workflow
    assert "pypy3.12-v8.0.1-linux64.tar.gz" in workflow
    assert 'sha256sum "$archive"' in workflow
    assert 'stat --format=' in workflow
    assert 'test -x "$pypy_home/bin/pypy3"' in workflow
    assert 'assert sys.implementation.name == "pypy"' in workflow
    assert 'assert sys.version_info[:2] == (3, 12)' in workflow
    assert 'constraints-pypy-3.12.txt' in workflow
    assert "'pydantic-extension>=0.0.8' 'pydantic>=2.6' 'anyio>=4.0' 'Jinja2>=3.1'" in workflow
    assert "'fastapi>=0.111' 'mcp>=2.2.0,<3' 'httpx>=0.28.1'" in workflow
    assert "'python-jose[cryptography]>=3.3' 'PyJWT>=2.8' 'RapidFuzz>=3.13.0'" in workflow
    assert "'pytest>=8' pytest-asyncio pytest-dotenv pytest-xdist sqlalchemy" in workflow
    assert "Audit installed pydantic-core Python ABI" in workflow
    assert "Dlopen installed pydantic-core extension" in workflow
    assert "Verify installed pydantic-core wheel" in workflow
    assert "--verify --expected-version 2.50.5" in workflow
    assert "Audit built Kogwistar Python ABI" in workflow
    assert "Dlopen built Kogwistar extension" in workflow
    assert "scripts/pypy_ffi_symbol_audit.py" in workflow
    assert "::error title=PyPy pydantic-core ABI::" in workflow
    assert "::error title=Kogwistar PyPy ABI::" in workflow
    assert "PYPY_SHA256" in workflow
    assert "actual_sha256" in workflow
    assert "pypy3.12-v8.0.1-linux64.tar.gz" in workflow
    assert "--extension" in workflow
    assert "scripts/pypy_native_extension_dlopen.py" in workflow
    assert "Build patched pydantic-core wheel" not in workflow
    assert "Import patched pydantic-core wheel" not in workflow
    assert "Supplementary PyO3 source symbol audit" not in workflow
    assert "Apply PyO3 compatibility override for PyPy beta" not in workflow
    assert "--no-binary=pydantic-core" not in workflow
    assert "pyo3-ffi/0.26.0/download" not in workflow
    assert "not(Py_3_12)" not in workflow
    assert "--precise 0.28.3" not in workflow
    assert "0.28.3" not in workflow
    assert "0.26.0" not in workflow
    workspace_manifest = (ROOT / "rust" / "Cargo.toml").read_text(encoding="utf-8")
    store_manifest = (ROOT / "rust" / "crates" / "kogwistar-store-graph" / "Cargo.toml").read_text(encoding="utf-8")
    assert 'pyo3 = { version = "0.29.3", features = ["extension-module", "abi3-py312", "generate-import-lib"] }' in workspace_manifest
    assert "pyo3 = { version = '0.29', features = ['abi3', 'auto-initialize'] }" in store_manifest
    assert 'python -m maturin build --release --locked' in workflow
    assert '--interpreter "$(command -v python)"' in workflow
    assert '--out "$wheelhouse"' in workflow
    assert 'python -m pip install --no-deps --force-reinstall "$wheelhouse"/*.whl' in workflow
    assert 'Directly probe PyPy native extension import' in workflow
    assert 'scripts/pypy_native_extension_smoke.py' in workflow
    assert 'Diagnose PyPy application dependency imports' in workflow
    assert 'import pydantic_core' in workflow
    assert 'pypy-dependency-verification.txt' in workflow
    assert 'traceback.print_exc()' in workflow
    assert 'GITHUB_STEP_SUMMARY' in workflow
    assert 'pypy-native-tests.txt' in workflow
    assert 'pypy-provider-free-tests.txt' in workflow
    assert 'uses: actions/upload-artifact@v6' in workflow
    assert "id: native_verify" in workflow
    assert "id: native_direct_verify" in workflow
    assert "id: pydantic_binary_abi" in workflow
    assert "id: pydantic_dlopen" in workflow
    assert "id: native_binary_abi" in workflow
    assert "id: native_dlopen" in workflow
    assert workflow.index("Audit installed pydantic-core Python ABI") < workflow.index(
        "Verify installed pydantic-core wheel"
    )
    assert workflow.index("Audit built Kogwistar Python ABI") < workflow.index(
        "Directly probe PyPy native extension import"
    )
    assert workflow.count("working-directory: ${{ runner.temp }}") >= 3
    assert '"$GITHUB_WORKSPACE/tests"' in workflow
    assert "Run provider-free PyPy CI tests with Python authorities" in workflow
    assert 'KOGWISTAR_IMPL_MODE: "python"' in workflow
    assert "id: native_build" in workflow
    assert "Stage native extension into source tree for CI tests" in workflow
    staging_step = _workflow_step(workflow, "Stage native extension into source tree for CI tests")
    assert "scripts/pypy_stage_wheel_extension.py" in staging_step
    assert "--wheelhouse" in staging_step
    assert "--package-dir" in staging_step
    native_tests_step = _workflow_step(workflow, "Run provider-free PyPy CI tests with native extension")
    assert "working-directory: ${{ runner.temp }}" not in native_tests_step
    authorities_step = _workflow_step(workflow, "Run provider-free PyPy CI tests with Python authorities")
    assert "working-directory: ${{ runner.temp }}" not in authorities_step
    assert "Keep native PyPy gate visible" in workflow
    assert 'not slow and not manual and not llm_real and not requires_ollama' in workflow
    assert '("numpy", "chromadb")' in workflow
    assert "import kogwistar._rust" in workflow
    assert "-p no:cacheprovider" in workflow
    assert "not slow and not manual" in workflow
    assert "::error title=PyPy native verification::" in workflow
    assert "::error title=PyPy application dependencies::" in workflow
    assert "::error title=PyPy Python-authority tests::" in workflow


def _workflow_step(workflow: str, name: str) -> str:
    start = workflow.index(f"- name: {name}")
    following = workflow.find("- name: ", start + 1)
    return workflow[start:] if following == -1 else workflow[start:following]


def test_pypy_wheel_staging_script_extracts_native_extension(tmp_path) -> None:
    import subprocess
    import sys
    import zipfile

    script = ROOT / "scripts" / "pypy_stage_wheel_extension.py"
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    wheel = wheelhouse / "kogwistar-0.8.9-cp312-cp312-linux_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("kogwistar/__init__.py", "")
        archive.writestr("kogwistar/_rust.abi3.so", b"native-extension")
        archive.writestr("kogwistar-0.8.9.dist-info/METADATA", "Metadata-Version: 2.1")
    package_dir = tmp_path / "source" / "kogwistar"
    package_dir.mkdir(parents=True)

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--wheelhouse",
            str(wheelhouse),
            "--package-dir",
            str(package_dir),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    staged = package_dir / "_rust.abi3.so"
    assert staged.read_bytes() == b"native-extension"
    assert not (package_dir / "__init__.py").exists()


def test_pypy_wheel_staging_script_rejects_missing_wheel(tmp_path) -> None:
    import subprocess
    import sys

    script = ROOT / "scripts" / "pypy_stage_wheel_extension.py"
    assert script.exists(), script
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    package_dir = tmp_path / "source" / "kogwistar"
    package_dir.mkdir(parents=True)

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--wheelhouse",
            str(wheelhouse),
            "--package-dir",
            str(package_dir),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "No such file" not in result.stderr
    assert not list(package_dir.glob("_rust*"))


def test_pypy311_profile_pins_the_supported_mcp_contract() -> None:
    requirements = PYPI_REQUIREMENTS.read_text(encoding="utf-8")

    assert "mcp>=2.2.0,<3" in requirements
    assert "mcp<2" not in requirements


def test_pypy_windows_base_dependencies_omit_unsupported_native_extras() -> None:
    import tomllib
    from packaging.requirements import Requirement

    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = metadata["project"]["dependencies"]
    server_dependencies = metadata["project"]["optional-dependencies"]["server"]

    requirements = [Requirement(item) for item in dependencies]
    mcp = next(requirement for requirement in requirements if requirement.name == "mcp")
    jose = [requirement for requirement in requirements if requirement.name == "python-jose"]
    assert mcp.marker is not None
    assert all(requirement.marker is not None for requirement in jose)

    windows_pypy = {"implementation_name": "pypy", "sys_platform": "win32"}
    linux_pypy = {"implementation_name": "pypy", "sys_platform": "linux"}
    windows_cpython = {"implementation_name": "cpython", "sys_platform": "win32"}
    assert not mcp.marker.evaluate(windows_pypy)
    assert mcp.marker.evaluate(linux_pypy)
    assert mcp.marker.evaluate(windows_cpython)
    assert sum(requirement.marker.evaluate(windows_pypy) for requirement in jose) == 1
    assert not any("cryptography" in requirement.extras for requirement in jose if requirement.marker.evaluate(windows_pypy))
    assert sum(requirement.marker.evaluate(linux_pypy) for requirement in jose) == 1
    assert any("cryptography" in requirement.extras for requirement in jose if requirement.marker.evaluate(linux_pypy))
    assert sum(requirement.marker.evaluate(windows_cpython) for requirement in jose) == 1
    assert any("cryptography" in requirement.extras for requirement in jose if requirement.marker.evaluate(windows_cpython))
    assert "mcp>=2.2.0,<3" in server_dependencies


def test_pypy311_profile_includes_event_agent_schema_validation_dependency() -> None:
    requirements = PYPI_REQUIREMENTS.read_text(encoding="utf-8")

    assert "jsonschema>=4.21,<5" in requirements


def test_first_party_typed_dicts_use_pypy_compatible_typing_extensions() -> None:
    package_root = ROOT / "kogwistar"
    violations: list[str] = []

    for path in package_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or node.module != "typing":
                continue
            if any(alias.name == "TypedDict" for alias in node.names):
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}")

    assert not violations, "Use typing_extensions.TypedDict: " + ", ".join(violations)


def test_pypy_rpds_constraint_is_ci_only_and_exact() -> None:
    constraints = CONSTRAINTS.read_text(encoding="utf-8").splitlines()

    assert "rpds-py==2026.9.1" in constraints
    assert not any(
        line.strip().startswith("rpds-py") and line.strip() != "rpds-py==2026.9.1"
        for line in constraints
    )
    assert "pydantic==2.14.4" in constraints
    assert "pydantic-core==2.50.5" in constraints
    assert "constraints-pypy-3.12.txt" in WORKFLOW.read_text(encoding="utf-8")


def test_pypy_binary_audit_reports_exact_missing_symbols(tmp_path, monkeypatch) -> None:
    from scripts import pypy_ffi_symbol_audit as audit_module

    pyo3_root = tmp_path / "pyo3"
    source = pyo3_root / "src" / "setobject.rs"
    source.parent.mkdir(parents=True)
    source.write_text(
        '#[cfg_attr(PyPy, link_name = "PyPySet_New")]\n'
        'fn new();\n'
        '#[cfg_attr(PyPy, link_name = "PyPySet_Add")]\n'
        'fn add();\n',
        encoding="utf-8",
    )
    pypy_root = tmp_path / "pypy"
    runtime = pypy_root / "bin" / "pypy3"
    runtime.parent.mkdir(parents=True)
    runtime.write_bytes(b"not an ELF file")
    extension = tmp_path / "_rust.pypy312-pp80-x86_64-linux-gnu.so"
    extension.write_bytes(b"not an ELF file")

    monkeypatch.setattr(audit_module.shutil, "which", lambda _: "nm")

    def fake_run(command, **kwargs):
        class Result:
            returncode = 0
            stderr = ""
            stdout = ""

        if command[2] == "--undefined-only":
            Result.stdout = "                 U PyList_GET_SIZE\n                 U PyPySet_New@PYTHON\n"
        else:
            Result.stdout = "000000 T PyPySet_New\n000000 T PyObject_Call\n"
        return Result()

    monkeypatch.setattr(audit_module.subprocess, "run", fake_run)
    result = audit_module.audit(
        extensions=[extension],
        pyo3_root=pyo3_root,
        pypy_root=pypy_root,
    )

    assert result["runtime_paths"] == [str(runtime)]
    assert result["extensions"][0]["required_python_symbols"] == [
        "PyList_GET_SIZE",
        "PyPySet_New",
    ]
    assert result["extensions"][0]["missing_python_symbols"] == ["PyList_GET_SIZE"]
    assert result["extensions"][0]["ok"] is False
    assert result["binary_abi_ok"] is False
    assert result["source_audit"]["missing_symbols"] == ["PyPySet_Add"]


def test_pypy_dlopen_preflight_uses_rtld_now(monkeypatch, tmp_path) -> None:
    from scripts import pypy_native_extension_dlopen as dlopen_module

    extension = tmp_path / "native.so"
    seen: dict[str, object] = {}

    def fake_cdll(path, *, mode):
        seen["path"] = path
        seen["mode"] = mode

    monkeypatch.setattr(dlopen_module.ctypes, "CDLL", fake_cdll)

    assert dlopen_module.preflight(extension) is None
    assert seen == {
        "path": str(extension),
        "mode": getattr(dlopen_module.os, "RTLD_NOW", 2),
    }


def test_pypy_binary_audit_uses_undefined_nm_and_python_abi_filter() -> None:
    audit_source = ABI_AUDIT.read_text(encoding="utf-8")
    dlopen_source = DLOPEN_PROBE.read_text(encoding="utf-8")

    assert '"--undefined-only"' in audit_source
    assert "_PYTHON_ABI_SYMBOL" in audit_source
    assert "split(\"@\", 1)" in audit_source
    assert "ctypes.CDLL" in dlopen_source
    assert "RTLD_NOW" in dlopen_source


def test_main_ci_pypy311_matrix_leg_is_required() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")

    assert "continue-on-error: ${{ matrix.is_pypy }}" not in workflow
    assert "label: pypy311" in workflow
    assert "uses: actions/setup-python@v7" in workflow
    assert "python-version: pypy-3.11-v7.3.20" in workflow
    assert "cache: pip" in workflow
    assert "KOGWISTAR_IMPL_MODE: python" in workflow


def test_main_ci_matrix_uses_hosted_cpython_and_pypy_runtimes() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")

    assert "label: cpython312" in workflow
    assert "label: cpython313" in workflow
    assert "label: cpython314" in workflow
    assert "python-version: pypy-3.11-v7.3.20" in workflow
    assert "uses: actions/setup-python@v7" in workflow
    assert "Install PyPy 3.11 Python-authority dependencies" in workflow
    assert "Run PyPy 3.11 CI tests" in workflow


def test_pypi_release_builds_and_audits_pypy311_pure_wheel() -> None:
    workflow = PYPI_WORKFLOW.read_text(encoding="utf-8")
    smoke = (ROOT / "scripts" / "pypy311_pure_wheel_smoke.py").read_text(
        encoding="utf-8"
    )

    assert 'tags:\n      - "v*.*.*"' in workflow
    assert "workflow_dispatch:" not in workflow
    assert "inputs.publish" not in workflow
    assert "pypy-wheel:" in workflow
    assert "needs: verify-release" in workflow
    assert "python-version: pypy-3.11-v7.3.20" in workflow
    assert "python setup.py bdist_wheel --dist-dir dist" in workflow
    assert "kogwistar-*-py3-none-any.whl" in workflow
    assert "parse_wheel_filename(Path(wheel).name)" in workflow
    assert "name: wheel-pypy311-pure" in workflow
    assert "needs: [verify-release, wheels, sdist, pypy-wheel]" in workflow
    assert 'RELEASE_VERSION="${GITHUB_REF_NAME#v}"' in workflow
    assert 'test "$GITHUB_REF_TYPE" = tag' in workflow
    assert 'SOURCE_REF="$GITHUB_SHA"' in workflow
    assert workflow.count("ref: ${{ needs.verify-release.outputs.source_ref }}") == 5
    assert workflow.count("scripts/audit_pypi_release_artifacts.py") == 2
    assert "scripts/pypy311_pure_wheel_smoke.py" in workflow
    assert "platform.python_implementation() != \"PyPy\"" in smoke
    assert "sys.version_info[:2] != (3, 11)" in smoke
    assert "importlib.metadata.version(\"kogwistar\")" in smoke
    assert "site-packages" in smoke


def test_pypi_release_artifact_audit_requires_pypy_wheel_and_native_matrix(
    tmp_path: Path,
) -> None:
    from io import BytesIO
    from tarfile import TarInfo, open as tar_open
    from zipfile import ZipFile

    from scripts.audit_pypi_release_artifacts import audit_release_artifacts

    version = "0.6.99"
    metadata = (
        "Metadata-Version: 2.1\n"
        "Name: kogwistar\n"
        f"Version: {version}\n"
        "Requires-Python: >=3.11\n\n"
    )
    wheel_names = [
        f"kogwistar-{version}-py3-none-any.whl",
        f"kogwistar-{version}-cp312-abi3-manylinux_2_28_x86_64.whl",
        f"kogwistar-{version}-cp312-abi3-win_amd64.whl",
        f"kogwistar-{version}-cp312-abi3-macosx_14_0_x86_64.whl",
        f"kogwistar-{version}-cp312-abi3-macosx_14_0_arm64.whl",
    ]
    for filename in wheel_names:
        with ZipFile(tmp_path / filename, "w") as archive:
            archive.writestr(f"kogwistar-{version}.dist-info/METADATA", metadata)

    sdist = tmp_path / f"kogwistar-{version}.tar.gz"
    payload = b"source"
    with tar_open(sdist, "w:gz") as archive:
        info = TarInfo(f"kogwistar-{version}/README.md")
        info.size = len(payload)
        archive.addfile(info, BytesIO(payload))

    assert audit_release_artifacts(tmp_path, version) == {
        "sdists": 1,
        "native_wheels": 4,
        "pure_wheels": 1,
    }

    (tmp_path / wheel_names[0]).unlink()
    with pytest.raises(ValueError, match="PyPy-compatible pure wheel"):
        audit_release_artifacts(tmp_path, version)


def test_rust_ci_requires_all_pypy_mixed_worker_backends_without_skips() -> None:
    workflow = WORKFLOW.read_text(encoding="utf-8")

    assert "rust-python-interop:" in workflow
    assert "label: pypy311" in workflow
    assert "python-version: pypy-3.11-v7.3.20" in workflow
    assert "Install PyPy interoperability dependencies" in workflow
    assert "Verify mixed-worker backend matrix" in workflow
    assert "tests/runtime/test_rust_runtime_authority.py" in workflow
    assert (
        "test_python_worker_and_rust_native_step_interoperate_over_real_server[sqlite]"
        in workflow
    )
    assert (
        "test_python_worker_and_rust_native_step_interoperate_over_real_server[sqlite-chroma]"
        in workflow
    )
    assert (
        "test_python_worker_and_rust_native_step_interoperate_over_real_server[pg]"
        in workflow
    )
    assert 'report="$RUNNER_TEMP/${{ matrix.label }}-worker-interop.xml"' in workflow
    assert "if tests != 3 or skipped or failures or errors:" in workflow

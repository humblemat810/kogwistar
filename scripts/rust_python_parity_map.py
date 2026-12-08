"""Annotate high-confidence Rust declarations with Python parity references.

The mapper is deliberately conservative. It only links declarations whose
Python counterpart is unique by symbol name, and never invents a mapping for
an ambiguous symbol. Use --apply to edit Rust files after reviewing --report.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
import difflib
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
RUST_ROOT = ROOT / "rust" / "crates"
PYTHON_ROOTS = (ROOT / "kogwistar", ROOT / "tests")
PARITY_NOTE = "PYTHON_PARITY_NOTE_V1"
IMPLEMENTATION_PREFIXES = {
    "kogwistar-agent": ("kogwistar/agent/", "kogwistar/ontology/"),
    "kogwistar-agent-pglite": ("kogwistar/agent/", "kogwistar/engine_core/"),
    "kogwistar-api": (
        "kogwistar/server/",
        "kogwistar/server_mcp_with_admin.py",
        "kogwistar/engine_core/",
        "kogwistar/graph_query.py",
        "kogwistar/visualization/",
    ),
    "kogwistar-contracts": (
        "kogwistar/ontology/",
        "kogwistar/models.py",
        "kogwistar/contracts.py",
        "kogwistar/graph_model.py",
        "kogwistar/engine_core/models.py",
    ),
    "kogwistar-conversation": ("kogwistar/conversation/", "kogwistar/server/"),
    "kogwistar-engine": ("kogwistar/engine_core/",),
    "kogwistar-python": (
        "kogwistar/_rust_bridge.py",
        "kogwistar/engine_core/",
        "kogwistar/runtime/",
    ),
    "kogwistar-runtime": ("kogwistar/runtime/",),
    "kogwistar-store": ("kogwistar/engine_core/", "kogwistar/visualization/"),
    "kogwistar-store-chroma": ("kogwistar/engine_core/",),
    "kogwistar-store-memory": ("kogwistar/engine_core/",),
    "kogwistar-store-pglite": ("kogwistar/engine_core/",),
    "kogwistar-store-postgres": ("kogwistar/engine_core/",),
    "kogwistar-store-sql": ("kogwistar/engine_core/",),
    "kogwistar-store-sqlite": ("kogwistar/engine_core/",),
    "kogwistar-wasm": ("kogwistar/engine_core/",),
}
TEST_PREFIXES = {
    "kogwistar-agent": ("tests/agent/", "tests/ontology/", "tests/conversation/"),
    "kogwistar-agent-pglite": ("tests/agent/", "tests/core/"),
    "kogwistar-api": (
        "tests/mcp/",
        "tests/server/",
        "tests/core/",
        "tests/primitives/",
        "tests/pg_sql/",
        "tests/conversation/",
    ),
    "kogwistar-contracts": ("tests/core/", "tests/ontology/"),
    "kogwistar-conversation": ("tests/conversation/", "tests/server/", "tests/mcp/"),
    "kogwistar-engine": ("tests/core/", "tests/primitives/", "tests/pg_sql/"),
    "kogwistar-python": ("tests/core/", "tests/pg_sql/", "tests/runtime/"),
    "kogwistar-runtime": ("tests/runtime/",),
    "kogwistar-store": ("tests/core/", "tests/primitives/", "tests/pg_sql/"),
    "kogwistar-store-chroma": ("tests/core/", "tests/primitives/", "tests/pg_sql/"),
    "kogwistar-store-memory": ("tests/core/", "tests/primitives/", "tests/pg_sql/"),
    "kogwistar-store-pglite": ("tests/core/", "tests/primitives/", "tests/pg_sql/"),
    "kogwistar-store-postgres": ("tests/core/", "tests/primitives/", "tests/pg_sql/"),
    "kogwistar-store-sql": ("tests/core/", "tests/primitives/", "tests/pg_sql/"),
    "kogwistar-store-sqlite": ("tests/core/", "tests/primitives/", "tests/pg_sql/"),
    "kogwistar-wasm": ("tests/core/",),
}


@dataclass(frozen=True)
class PythonSymbol:
    path: str
    qualified: str
    kind: str


@dataclass
class RustSymbol:
    path: str
    name: str
    kind: str
    line: int
    owner: str | None
    python_path: str | None = None
    python_symbol: str | None = None

    @property
    def target(self) -> str:
        if self.owner and self.kind == "function":
            return f"{self.path}#{self.owner}::{self.name}"
        if self.owner and self.kind == "impl":
            return f"{self.path}#{self.owner}"
        return f"{self.path}#{self.name}"

    @property
    def python_target(self) -> str | None:
        if self.python_path is None or self.python_symbol is None:
            return None
        return f"{self.python_path}#{self.python_symbol}"


def relative_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def collect_python_symbols() -> dict[str, list[PythonSymbol]]:
    symbols: dict[str, list[PythonSymbol]] = defaultdict(list)
    for python_root in PYTHON_ROOTS:
        for path in sorted(python_root.rglob("*.py")):
            relative = relative_path(path)
            try:
                tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols[node.name].append(PythonSymbol(relative, node.name, "function"))
                elif isinstance(node, ast.ClassDef):
                    symbols[node.name].append(PythonSymbol(relative, node.name, "class"))
                    for member in node.body:
                        if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            qualified = f"{node.name}.{member.name}"
                            symbols[member.name].append(
                                PythonSymbol(relative, qualified, "method")
                            )
    return symbols


def declaration_name(line: str) -> re.Match[str] | None:
    return re.search(
        r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^;{()]*>)?\s*\(", line
    )


def impl_owner(header: str) -> str | None:
    normalized = re.sub(r"<[^<>]*>", "", header)
    match = re.search(r"\bfor\s+([A-Za-z_][A-Za-z0-9_:]*)", normalized)
    if match is None:
        match = re.match(r"\s*impl\s+([A-Za-z_][A-Za-z0-9_:]*)", normalized)
    if match is None:
        return None
    owner = match.group(1).rsplit("::", maxsplit=1)[-1]
    return owner.strip()


def collect_rust_symbols(*, from_head: bool = False) -> list[RustSymbol]:
    symbols: list[RustSymbol] = []
    for path in sorted(RUST_ROOT.rglob("*.rs")):
        relative = relative_path(path)
        if from_head:
            source = subprocess.check_output(
                ["git", "show", f"HEAD:{relative}"], cwd=ROOT, text=True, encoding="utf-8"
            )
        else:
            source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        owner: str | None = None
        owner_depth = 0
        depth = 0
        for index, line in enumerate(lines):
            stripped = line.strip()
            if stripped.startswith("impl") and "{" in stripped:
                owner = impl_owner(stripped)
                owner_depth = depth + 1
                if owner is not None:
                    symbols.append(RustSymbol(relative, owner, "impl", index, owner))
            if owner is not None and depth < owner_depth:
                owner = None
            if re.match(r"(?:pub\s+)?trait\s+", stripped):
                match = re.match(
                    r"(?:pub\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)", stripped
                )
                if match is not None:
                    symbols.append(
                        RustSymbol(relative, match.group(1), "trait", index, None)
                    )
            else:
                match = declaration_name(stripped)
                if match is not None:
                    kind = "test" if any(
                        re.search(r"#\[(?:tokio::)?test\b", previous)
                        for previous in lines[max(0, index - 4) : index]
                    ) else "function"
                    symbols.append(
                        RustSymbol(relative, match.group(1), kind, index, owner)
                    )
            depth += line.count("{") - line.count("}")
    return symbols


def existing_targets(*, from_head: bool = False) -> set[str]:
    targets: set[str] = set()
    for path in RUST_ROOT.rglob("*.rs"):
        relative = relative_path(path)
        if from_head:
            source = subprocess.check_output(
                ["git", "show", f"HEAD:{relative}"], cwd=ROOT, text=True, encoding="utf-8"
            )
        else:
            source = path.read_text(encoding="utf-8")
        for line in source.splitlines():
            if "PYTHON_PARITY" not in line or "rust=" not in line:
                continue
            for match in re.finditer(r"rust=([^;]+)#([^;]+)", line):
                targets.add(f"{match.group(1)}#{match.group(2)}")
    return targets


def map_symbols(
    rust_symbols: list[RustSymbol], python_symbols: dict[str, list[PythonSymbol]]
) -> None:
    python_by_qualified = {
        f"{symbol.path}#{symbol.qualified}": symbol
        for candidates in python_symbols.values()
        for symbol in candidates
    }
    for symbol in rust_symbols:
        candidate_name = f"test_{symbol.name}" if symbol.kind == "test" else symbol.name
        candidates = python_symbols.get(candidate_name, [])
        if len(candidates) != 1:
            continue
        candidate = candidates[0]
        crate = symbol.path.split("/")[2]
        if symbol.kind == "test":
            prefixes = TEST_PREFIXES.get(crate, ())
        else:
            prefixes = IMPLEMENTATION_PREFIXES.get(crate, ())
        if symbol.path.endswith("/auth.rs"):
            prefixes = ("kogwistar/server/auth/",)
        if not candidate.path.startswith(prefixes):
            continue
        if symbol.kind in {"trait", "impl"} and candidate.kind != "class":
            continue
        symbol.python_path = candidate.path
        symbol.python_symbol = candidate.qualified
        if f"{symbol.python_path}#{symbol.python_symbol}" not in python_by_qualified:
            raise AssertionError("Python mapping lost its declaration")


def annotation_for(symbol: RustSymbol) -> str:
    target = symbol.target
    return f"/// {PARITY_NOTE}: rust={target}; python={symbol.python_target}"


def insertion_index(lines: list[str], declaration_index: int) -> int:
    index = declaration_index
    while index > 0:
        stripped = lines[index - 1].strip()
        if stripped.startswith("#[") or stripped.startswith("///"):
            index -= 1
            continue
        break
    return index


def annotated_lines(lines: list[str], file_symbols: list[RustSymbol]) -> list[str]:
    lines = list(lines)
    has_file_annotation = any(
        line.startswith(f"// {PARITY_NOTE}") for line in lines[:8]
    )
    for symbol in sorted(file_symbols, key=lambda item: item.line, reverse=True):
        annotation = annotation_for(symbol)
        if annotation in lines:
            continue
        declaration = lines[symbol.line]
        indentation = declaration[: len(declaration) - len(declaration.lstrip())]
        lines.insert(insertion_index(lines, symbol.line), indentation + annotation)
    mapped_python_files = {symbol.python_path for symbol in file_symbols}
    if len(mapped_python_files) == 1:
        relative = file_symbols[0].path
        if not has_file_annotation:
            python_file = next(iter(mapped_python_files))
            lines.insert(0, f"// {PARITY_NOTE}: rust={relative}; python={python_file}")
    return lines


def grouped_annotations(
    symbols: list[RustSymbol], existing: set[str]
) -> dict[str, list[RustSymbol]]:
    by_file: dict[str, list[RustSymbol]] = defaultdict(list)
    for symbol in symbols:
        if symbol.python_target is not None and symbol.target not in existing:
            by_file[symbol.path].append(symbol)
    return by_file


def apply_annotations(symbols: list[RustSymbol], existing: set[str]) -> None:
    for relative, file_symbols in grouped_annotations(symbols, existing).items():
        path = ROOT / relative
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(annotated_lines(lines, file_symbols)) + "\n", encoding="utf-8")


def emit_patch(symbols: list[RustSymbol], existing: set[str], output: Path) -> None:
    chunks = ["*** Begin Patch"]
    for relative, file_symbols in grouped_annotations(symbols, existing).items():
        original = subprocess.check_output(
            ["git", "show", f"HEAD:{relative}"], cwd=ROOT, text=True, encoding="utf-8"
        ).splitlines()
        updated = annotated_lines(original, file_symbols)
        chunks.append(f"*** Update File: {relative}")
        chunks.extend(
            line
            for line in difflib.unified_diff(
                original,
                updated,
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
                lineterm="",
            )
            if not line.startswith(("---", "+++"))
        )
        chunks = ["@@" if line.startswith("@@ ") else line for line in chunks]
    chunks.append("*** End Patch")
    output.write_text("\n".join(chunks) + "\n", encoding="utf-8")


def emit_patch_directory(
    symbols: list[RustSymbol], existing: set[str], output_directory: Path
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    for index, (relative, file_symbols) in enumerate(
        grouped_annotations(symbols, existing).items(), start=1
    ):
        original = subprocess.check_output(
            ["git", "show", f"HEAD:{relative}"], cwd=ROOT, text=True
        ).splitlines()
        updated = annotated_lines(original, file_symbols)
        chunks = ["*** Begin Patch", f"*** Update File: {relative}"]
        chunks.extend(
            line
            for line in difflib.unified_diff(
                original,
                updated,
                fromfile=f"a/{relative}",
                tofile=f"b/{relative}",
                lineterm="",
            )
            if not line.startswith(("---", "+++"))
        )
        chunks = ["@@" if line.startswith("@@ ") else line for line in chunks]
        chunks.append("*** End Patch")
        (output_directory / f"{index:03d}.patch").write_text(
            "\n".join(chunks) + "\n", encoding="utf-8"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write annotations")
    parser.add_argument("--emit-patch", type=Path, help="Write an apply_patch file")
    parser.add_argument("--emit-patch-dir", type=Path, help="Write per-file patches")
    parser.add_argument("--report", type=Path, help="Write a JSON mapping report")
    args = parser.parse_args()
    python_symbols = collect_python_symbols()
    from_head = args.emit_patch is not None or args.emit_patch_dir is not None
    rust_symbols = collect_rust_symbols(from_head=from_head)
    map_symbols(rust_symbols, python_symbols)
    mapped = [symbol for symbol in rust_symbols if symbol.python_target is not None]
    counts = Counter(symbol.kind for symbol in mapped)
    print(json.dumps({"mapped": len(mapped), "by_kind": counts}, indent=2))
    if args.report is not None:
        report = [
            {
                "rust": symbol.target,
                "python": symbol.python_target,
                "kind": symbol.kind,
            }
            for symbol in mapped
        ]
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.apply:
        apply_annotations(mapped, existing_targets())
    if args.emit_patch is not None:
        emit_patch(mapped, existing_targets(from_head=True), args.emit_patch)
    if args.emit_patch_dir is not None:
        emit_patch_directory(mapped, existing_targets(from_head=True), args.emit_patch_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

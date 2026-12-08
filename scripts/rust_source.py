"""Read Rust source while preserving the contents of local include! facades."""

from __future__ import annotations

from pathlib import Path
import re


INCLUDE_RE = re.compile(r'include!\("([^"]+)"\);?')


def read_rust_source(path: Path, visited: set[Path] | None = None) -> str:
    resolved = path.resolve()
    visited = set() if visited is None else visited
    if resolved in visited:
        raise ValueError(f"cyclic Rust include!: {resolved}")
    visited.add(resolved)
    source = resolved.read_text(encoding="utf-8")

    def expand(match: re.Match[str]) -> str:
        included = resolved.parent / match.group(1)
        return read_rust_source(included, visited)

    return INCLUDE_RE.sub(expand, source)

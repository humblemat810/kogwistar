"""Backward-compatible, provider-neutral OCR batch primitives.

Kogwistar core owns reusable rendering and batching mechanics.  Active Gemini
OCR execution is runtime-backed and belongs to ``kg-doc-parser``; do not add
direct provider orchestration to this compatibility module.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Protocol

from .engine_core.models import OCRClusterResponse

__all__ = [
    "OCRBatchResult",
    "OCRPageProvider",
    "poppler_available",
    "run_ocr_batch",
]

class OCRPageProvider(Protocol):
# Pluggable per-page OCR callable.
# Receives the path to a rendered page image and its one-based page number,
# and returns a validated OCRClusterResponse.
    def __call__(self, image_path: Path, page_number: int) -> OCRClusterResponse: ...

@dataclass
class OCRBatchResult:
# Aggregated outcome of running OCR across every page of one PDF.
    pdf_path: Path
    total_pages: int
    completed: list[OCRClusterResponse] = field(default_factory=list)
    failed: list[tuple[int, str]] = field(default_factory=list)
    output_dir: Path | None = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    @property
    def success_count(self) -> int:
        return len(self.completed)

    @property
    def failure_count(self) -> int:
        return len(self.failed)

def poppler_available() -> bool:
# Return True when the Poppler pdftoppm binary is on PATH.
    return shutil.which("pdftoppm") is not None

def _require_poppler() -> None:
# Raise a clear error when Poppler is unavailable for PDF rendering.
    if not poppler_available():
        raise RuntimeError(
            "Poppler is not installed: the 'pdftoppm' binary was not found on PATH. "
            "Install Poppler (https://poppler.freedesktop.org/) to render PDF pages "
            "for OCR, or supply pre-rendered images and call 'ocr_page' directly."
        )

def run_ocr_batch(
    pdf_path: str | Path,
    ocr_page: OCRPageProvider,
    *,
    output_dir: str | Path | None = None,
    dpi: int = 200,
    first_page: int | None = None,
    last_page: int | None = None,
    poppler_path: str | Path | None = None,
    skip_existing: bool = True,
    allowed_output_root: str | Path | None = None,
) -> OCRBatchResult:
# Render a PDF to page images and run ocr_page on every page.
    _require_poppler()

    pdf_path = Path(pdf_path).resolve()
    if output_dir is None:
        output_dir = pdf_path.with_name(pdf_path.stem + "_ocr_pages")
    output_dir = Path(output_dir).resolve()
    if allowed_output_root is not None:
        # The root must come from trusted application configuration. This keeps
        # compatibility for direct callers while giving agent/LLM wrappers a
        # deterministic filesystem boundary for model-supplied paths.
        resolved_root = Path(allowed_output_root).resolve()
        try:
            output_dir.relative_to(resolved_root)
        except ValueError as exc:
            raise RuntimeError(
                f"Refusing to write OCR output outside allowed root "
                f"'{resolved_root}': '{output_dir}'."
            ) from exc

    try:
        pdf2image = import_module("pdf2image")
    except ImportError as exc:
        raise RuntimeError(
            "pdf2image is not installed; install it with 'pip install pdf2image' "
            "to render PDF pages for OCR."
        ) from exc
    convert_from_path = getattr(pdf2image, "convert_from_path")
    output_dir.mkdir(parents=True, exist_ok=True)

    images = convert_from_path(
        str(pdf_path),
        dpi=dpi,
        first_page=first_page,
        last_page=last_page,
        poppler_path=str(poppler_path) if poppler_path is not None else None,
    )

    result = OCRBatchResult(pdf_path=pdf_path, total_pages=len(images), output_dir=output_dir)

    for index, image in enumerate(images, start=1):
        page_number = index
        image_name = f"page_{page_number:04d}.png"
        image_path = output_dir / image_name
        json_name = f"page_{page_number:04d}.json"
        json_path = output_dir / json_name

        image.save(str(image_path), "PNG")

        if skip_existing and json_path.exists():
            try:
                import json as _json
                payload = _json.loads(json_path.read_text(encoding="utf-8"))
                cluster = OCRClusterResponse.model_validate(payload)
                result.completed.append(cluster)
                continue
            except Exception:
                pass

        try:
            cluster = ocr_page(image_path, page_number)
            result.completed.append(cluster)
            try:
                import json as _json
                json_path.write_text(
                    _json.dumps(cluster.model_dump(), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except OSError:
                pass
        except Exception as exc:
            result.failed.append((page_number, f"{type(exc).__name__}: {exc}"))

    result.finished_at = time.time()
    return result

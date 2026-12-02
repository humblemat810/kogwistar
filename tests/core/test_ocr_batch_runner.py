from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from kogwistar.ocr_batch_runner import (
    OCRBatchResult,
    run_ocr_batch,
)


def test_ocr_batch_result_defaults() -> None:
    result = OCRBatchResult(pdf_path=Path("doc.pdf"), total_pages=3)
    assert result.total_pages == 3
    assert result.completed == []
    assert result.failed == []
    assert result.success_count == 0
    assert result.failure_count == 0
    assert result.output_dir is None
    assert result.finished_at is None


def test_ocr_batch_result_properties() -> None:
    result = OCRBatchResult(
        pdf_path=Path("doc.pdf"),
        total_pages=5,
        completed=[MagicMock(), MagicMock()],
        failed=[(2, "timeout"), (5, "parse error")],
    )
    assert result.success_count == 2
    assert result.failure_count == 2


def _make_mock_image(path: Path) -> MagicMock:
    img = MagicMock()
    img.save = MagicMock()
    return img


def _pdf2image_module(convert_from_path: MagicMock) -> ModuleType:
    module = ModuleType("pdf2image")
    module.convert_from_path = convert_from_path
    return module


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
def test_run_ocr_batch_success(mock_poppler, tmp_path) -> None:
    """All pages succeed; batch aggregates results."""
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    out_dir = tmp_path / "ocr_out"

    img1 = _make_mock_image(tmp_path / "page_0001.png")
    img2 = _make_mock_image(tmp_path / "page_0002.png")
    mock_convert = MagicMock()
    mock_convert.return_value = [img1, img2]

    def fake_ocr(image_path: Path, page_number: int):
        from kogwistar.engine_core.ocr_page_models import OCRClusterResponse
        return OCRClusterResponse.model_construct(
            OCR_text_clusters=[],
            non_text_objects=[],
            meaningful_ordering=[],
            is_empty_page=True,
            printed_page_number=None,
            page_x_min=0.0,
            page_x_max=0.0,
            page_y_min=0.0,
            page_y_max=0.0,
            estimated_rotation_degrees=0.0,
            incomplete_words_on_edge=False,
            incomplete_text=False,
            data_loss_likelihood=0.0,
            scan_quality="high",
            contains_table=False,
        )

    with patch.dict("sys.modules", {"pdf2image": _pdf2image_module(mock_convert)}):
        result = run_ocr_batch(pdf_path, fake_ocr, output_dir=out_dir, dpi=200)

    assert result.total_pages == 2
    assert result.success_count == 2
    assert result.failure_count == 0
    assert len(result.completed) == 2
    assert mock_convert.call_count == 1
    img1.save.assert_called_once()
    img2.save.assert_called_once()


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
def test_run_ocr_batch_one_page_fails(mock_poppler, tmp_path) -> None:
    """One bad page does not abort the whole batch."""
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    out_dir = tmp_path / "ocr_out"

    img1 = _make_mock_image(tmp_path / "page_0001.png")
    img2 = _make_mock_image(tmp_path / "page_0002.png")
    mock_convert = MagicMock()
    mock_convert.return_value = [img1, img2]

    from kogwistar.engine_core.ocr_page_models import OCRClusterResponse

    def flaky_ocr(image_path: Path, page_number: int):
        if page_number == 2:
            raise RuntimeError("OCR engine timeout")
        return OCRClusterResponse.model_construct(
            OCR_text_clusters=[],
            non_text_objects=[],
            meaningful_ordering=[],
            is_empty_page=True,
            printed_page_number=None,
            page_x_min=0.0,
            page_x_max=0.0,
            page_y_min=0.0,
            page_y_max=0.0,
            estimated_rotation_degrees=0.0,
            incomplete_words_on_edge=False,
            incomplete_text=False,
            data_loss_likelihood=0.0,
            scan_quality="high",
            contains_table=False,
        )

    with patch.dict("sys.modules", {"pdf2image": _pdf2image_module(mock_convert)}):
        result = run_ocr_batch(pdf_path, flaky_ocr, output_dir=out_dir, dpi=200)

    assert result.total_pages == 2
    assert result.success_count == 1
    assert result.failure_count == 1
    assert len(result.completed) == 1
    assert len(result.failed) == 1
    assert result.failed[0][0] == 2
    assert "timeout" in result.failed[0][1]


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
def test_run_ocr_batch_skip_existing(mock_poppler, tmp_path) -> None:
    """Cached JSON results are reused when skip_existing=True."""
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    out_dir = tmp_path / "ocr_out"
    out_dir.mkdir(parents=True)

    img1 = _make_mock_image(tmp_path / "page_0001.png")
    mock_convert = MagicMock()
    mock_convert.return_value = [img1]

    cached = {
        "OCR_text_clusters": [],
        "non_text_objects": [],
        "meaningful_ordering": [],
        "is_empty_page": True,
        "printed_page_number": None,
        "page_x_min": 0.0,
        "page_x_max": 0.0,
        "page_y_min": 0.0,
        "page_y_max": 0.0,
        "estimated_rotation_degrees": 0.0,
        "incomplete_words_on_edge": False,
        "incomplete_text": False,
        "data_loss_likelihood": 0.0,
        "scan_quality": "high",
        "contains_table": False,
    }
    (out_dir / "page_0001.json").write_text(json.dumps(cached), encoding="utf-8")

    call_count = 0

    def counting_ocr(image_path: Path, page_number: int):
        nonlocal call_count
        call_count += 1
        raise AssertionError("ocr_page should not be called when cache exists")

    with patch.dict("sys.modules", {"pdf2image": _pdf2image_module(mock_convert)}):
        result = run_ocr_batch(
            pdf_path,
            counting_ocr,
            output_dir=out_dir,
            dpi=200,
            skip_existing=True,
        )

    assert call_count == 0
    assert result.success_count == 1
    assert result.failure_count == 0


def test_ocr_batch_runner_remains_provider_neutral() -> None:
    """Core exposes reusable primitives, not a direct Gemini application path."""
    import kogwistar.ocr_batch_runner as batch_runner

    assert "build_gemini_ocr_page" not in batch_runner.__all__
    assert not hasattr(batch_runner, "build_gemini_ocr_page")


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
def test_run_ocr_batch_rejects_output_outside_allowed_root(mock_poppler, tmp_path) -> None:
    allowed_root = tmp_path / "workspace"
    allowed_root.mkdir()
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    outside_output = tmp_path / "outside"

    with pytest.raises(RuntimeError, match="outside allowed root"):
        run_ocr_batch(
            pdf_path,
            MagicMock(),
            output_dir=outside_output,
            allowed_output_root=allowed_root,
        )

    assert not outside_output.exists()


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
def test_run_ocr_batch_accepts_output_inside_allowed_root(mock_poppler, tmp_path) -> None:
    allowed_root = tmp_path / "workspace"
    allowed_root.mkdir()
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    output_dir = allowed_root / "ocr"
    mock_convert = MagicMock()
    mock_convert.return_value = [_make_mock_image(output_dir / "page_0001.png")]

    from kogwistar.engine_core.ocr_page_models import OCRClusterResponse

    def empty_ocr(image_path: Path, page_number: int):
        return OCRClusterResponse.model_construct(
            OCR_text_clusters=[],
            non_text_objects=[],
            meaningful_ordering=[],
            is_empty_page=True,
            printed_page_number=None,
            page_x_min=0.0,
            page_x_max=0.0,
            page_y_min=0.0,
            page_y_max=0.0,
            estimated_rotation_degrees=0.0,
            incomplete_words_on_edge=False,
            incomplete_text=False,
            data_loss_likelihood=0.0,
            scan_quality="high",
            contains_table=False,
        )

    with patch.dict("sys.modules", {"pdf2image": _pdf2image_module(mock_convert)}):
        result = run_ocr_batch(
            pdf_path,
            empty_ocr,
            output_dir=output_dir,
            allowed_output_root=allowed_root,
        )

    assert result.success_count == 1
    assert output_dir.exists()


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
def test_run_ocr_batch_first_last_page(mock_poppler, tmp_path) -> None:
    """first_page and last_page are passed through to convert_from_path."""
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    out_dir = tmp_path / "ocr_out"

    img1 = _make_mock_image(tmp_path / "page_0003.png")
    mock_convert = MagicMock()
    mock_convert.return_value = [img1]

    from kogwistar.engine_core.ocr_page_models import OCRClusterResponse

    def simple_ocr(image_path: Path, page_number: int):
        return OCRClusterResponse.model_construct(
            OCR_text_clusters=[],
            non_text_objects=[],
            meaningful_ordering=[],
            is_empty_page=True,
            printed_page_number=None,
            page_x_min=0.0,
            page_x_max=0.0,
            page_y_min=0.0,
            page_y_max=0.0,
            estimated_rotation_degrees=0.0,
            incomplete_words_on_edge=False,
            incomplete_text=False,
            data_loss_likelihood=0.0,
            scan_quality="high",
            contains_table=False,
        )

    with patch.dict("sys.modules", {"pdf2image": _pdf2image_module(mock_convert)}):
        run_ocr_batch(
            pdf_path,
            simple_ocr,
            output_dir=out_dir,
            dpi=200,
            first_page=3,
            last_page=3,
        )

    call_kwargs = mock_convert.call_args.kwargs
    assert call_kwargs["first_page"] == 3
    assert call_kwargs["last_page"] == 3

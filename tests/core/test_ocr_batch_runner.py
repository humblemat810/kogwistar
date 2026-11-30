from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from kogwistar.ocr_batch_runner import (
    OCRBatchResult,
    build_gemini_ocr_page,
    poppler_available,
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


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
@patch("pdf2image.convert_from_path")
def test_run_ocr_batch_success(mock_convert, mock_poppler, tmp_path) -> None:
    """All pages succeed; batch aggregates results."""
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    out_dir = tmp_path / "ocr_out"

    img1 = _make_mock_image(tmp_path / "page_0001.png")
    img2 = _make_mock_image(tmp_path / "page_0002.png")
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

    result = run_ocr_batch(pdf_path, fake_ocr, output_dir=out_dir, dpi=200)

    assert result.total_pages == 2
    assert result.success_count == 2
    assert result.failure_count == 0
    assert len(result.completed) == 2
    assert mock_convert.call_count == 1
    img1.save.assert_called_once()
    img2.save.assert_called_once()


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
@patch("pdf2image.convert_from_path")
def test_run_ocr_batch_one_page_fails(mock_convert, mock_poppler, tmp_path) -> None:
    """One bad page does not abort the whole batch."""
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    out_dir = tmp_path / "ocr_out"

    img1 = _make_mock_image(tmp_path / "page_0001.png")
    img2 = _make_mock_image(tmp_path / "page_0002.png")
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

    result = run_ocr_batch(pdf_path, flaky_ocr, output_dir=out_dir, dpi=200)

    assert result.total_pages == 2
    assert result.success_count == 1
    assert result.failure_count == 1
    assert len(result.completed) == 1
    assert len(result.failed) == 1
    assert result.failed[0][0] == 2
    assert "timeout" in result.failed[0][1]


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
@patch("pdf2image.convert_from_path")
def test_run_ocr_batch_skip_existing(mock_convert, mock_poppler, tmp_path) -> None:
    """Cached JSON results are reused when skip_existing=True."""
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    out_dir = tmp_path / "ocr_out"
    out_dir.mkdir(parents=True)

    img1 = _make_mock_image(tmp_path / "page_0001.png")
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

    result = run_ocr_batch(pdf_path, counting_ocr, output_dir=out_dir, dpi=200, skip_existing=True)

    assert call_count == 0
    assert result.success_count == 1
    assert result.failure_count == 0


def test_build_gemini_ocr_page_invalid_key() -> None:
    """build_gemini_ocr_page rejects keys that do not start with "AIza"."""
    with pytest.raises(ValueError, match="AIza"):
        build_gemini_ocr_page("not-a-valid-key")


def test_build_gemini_ocr_page_empty_key() -> None:
    """Empty key raises ValueError."""
    with pytest.raises(ValueError, match="AIza"):
        build_gemini_ocr_page("")


@patch("kogwistar.ocr_batch_runner.get_messages")
@patch("kogwistar.ocr_batch_runner.build_structured_output_runnable")
@patch("langchain_google_genai.ChatGoogleGenerativeAI")
def test_build_gemini_ocr_page_valid_key(mock_llm, mock_runnable, mock_get_messages) -> None:
    """Valid key builds a provider without calling the LLM yet."""
    mock_llm.return_value = MagicMock()
    mock_runnable.return_value = MagicMock()
    mock_get_messages.return_value = (MagicMock(), MagicMock())

    provider = build_gemini_ocr_page("AIzaValidKey123", model_name="gemini-2.5-flash")

    assert callable(provider)


@patch("kogwistar.ocr_batch_runner.poppler_available", return_value=True)
@patch("pdf2image.convert_from_path")
def test_run_ocr_batch_first_last_page(mock_convert, mock_poppler, tmp_path) -> None:
    """first_page and last_page are passed through to convert_from_path."""
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_text("fake pdf")
    out_dir = tmp_path / "ocr_out"

    img1 = _make_mock_image(tmp_path / "page_0003.png")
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

    run_ocr_batch(pdf_path, simple_ocr, output_dir=out_dir, dpi=200, first_page=3, last_page=3)

    call_kwargs = mock_convert.call_args.kwargs
    assert call_kwargs["first_page"] == 3
    assert call_kwargs["last_page"] == 3

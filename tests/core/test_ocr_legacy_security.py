from __future__ import annotations

import inspect

import kogwistar.ocr as legacy_ocr
from kogwistar.ocr_batch_runner import run_ocr_batch


def test_legacy_ocr_does_not_print_response_payload() -> None:
    source = inspect.getsource(legacy_ocr)

    assert "print(response_dict)" not in source


def test_legacy_ocr_does_not_promote_document_text_to_system_messages() -> None:
    source = inspect.getsource(legacy_ocr)

    assert "sys_message_2.content" not in source
    assert "Try to put in as much data as possible" not in source


def test_legacy_ocr_retry_message_excludes_raw_exception_text() -> None:
    source = inspect.getsource(legacy_ocr)

    assert "OCR_RETRYABLE_ERROR" in source
    assert "e_prompt[-10000:]" not in source


def test_ocr_batch_runner_does_not_accept_an_executable_path() -> None:
    assert "poppler_path" not in inspect.signature(run_ocr_batch).parameters

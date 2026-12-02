from __future__ import annotations

import inspect

import kogwistar.ocr as legacy_ocr


def test_legacy_ocr_does_not_print_response_payload() -> None:
    source = inspect.getsource(legacy_ocr)

    assert "print(response_dict)" not in source


def test_legacy_ocr_does_not_promote_document_text_to_system_messages() -> None:
    source = inspect.getsource(legacy_ocr)

    assert "sys_message_2.content" not in source
    assert "Try to put in as much data as possible" not in source

from __future__ import annotations

from typing import cast

from kg_doc_parser.workflow_ingest.providers import (
    EmbeddingProviderConfig,
    build_embedding_function,
)

def test_build_embedding_function_lexical_hash() -> None:
    spec = EmbeddingProviderConfig(provider='fake', dimension=384)
    ef = build_embedding_function(spec)
    assert callable(ef)
    result = ef(['sample document'])
    assert len(result) == 1
    assert len(result[0]) == 384

def test_build_embedding_function_defaults() -> None:
    ef = build_embedding_function()
    assert callable(ef)
    result = ef(['sample document'])
    assert len(result) == 1
    assert len(result[0]) == 2

def test_build_embedding_function_none_spec() -> None:
    ef = build_embedding_function(None)
    assert callable(ef)
    result = ef(['sample document'])
    assert len(result) == 1

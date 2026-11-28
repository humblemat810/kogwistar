import pytest

pytestmark = pytest.mark.core

from tests._helpers.fake_backend import build_fake_backend


class DummyEF:
    def name(self):
        return "DummyEF"

    def __call__(self, documents_or_texts):
        # 2D toy embedding
        return [[float(len(t)), float(t.count(" "))] for t in documents_or_texts]


@pytest.mark.parametrize(
    "backend_kind",
    [
        pytest.param("fake", marks=pytest.mark.ci),
        pytest.param("chroma", marks=pytest.mark.ci_full),
    ],
    indirect=True,
)
def test_custom_embedder(tmp_path, backend_kind):
    # Prove we can inject our own EF into engine and it drives Chroma collections
    from kogwistar.engine_core.engine import GraphKnowledgeEngine
    from kogwistar.engine_core.models import Document
    from tests._kg_factories import kg_document, kg_grounding

    kwargs = {
        "persist_directory": str(tmp_path / "chroma"),
        "embedding_function": DummyEF(),
    }
    if backend_kind == "fake":
        kwargs["backend_factory"] = build_fake_backend
    eng = GraphKnowledgeEngine(**kwargs)

    # Adding a node with embeddings=None uses DummyEF
    from kogwistar.engine_core.models import Node

    doc = kg_document(
        doc_id="doc::test_custom_embedder",
        content="abc def",
        source="test_custom_embedder",
    )
    eng.write.add_document(doc)
    document_result = eng.backend.document_get(
        ids=[doc.id], include=["documents", "embeddings"]
    )
    document_embedding = document_result["embeddings"][0]
    expected_document_embedding = eng._embed_one(document_result["documents"][0])
    assert len(document_embedding) == len(expected_document_embedding)
    assert all(
        abs(actual - expected) < 1e-4
        for actual, expected in zip(document_embedding, expected_document_embedding)
    )

    ocr_document = Document.from_ocr(
        id="doc::test_custom_embedder_ocr",
        ocr_content={
            "scan.pdf": [
                {
                    "pdf_page_num": 1,
                    "OCR_text_clusters": [{"text": "Memory source"}],
                    "non_text_objects": [],
                }
            ]
        },
        type="ocr",
    )
    eng.write.add_document(ocr_document)
    ocr_result = eng.backend.document_get(
        ids=[ocr_document.id], include=["documents", "embeddings", "metadatas"]
    )
    assert ocr_result["documents"][0] == str(ocr_document.content)
    assert ocr_result["metadatas"][0]["type"] == "ocr_document"
    expected_ocr_embedding = eng._embed_one(ocr_result["documents"][0])
    assert all(
        abs(actual - expected) < 1e-4
        for actual, expected in zip(ocr_result["embeddings"][0], expected_ocr_embedding)
    )
    if backend_kind == "chroma":
        retrieved_ocr = eng.backend.document_query(
            query_embeddings=[expected_ocr_embedding],
            n_results=1,
            include=["documents", "metadatas"],
        )
        assert retrieved_ocr["ids"][0] == [ocr_document.id]
        assert retrieved_ocr["documents"][0] == [str(ocr_document.content)]
        assert retrieved_ocr["metadatas"][0][0]["type"] == "ocr_document"
        eng.rollback.rollback_document(ocr_document.id)
        assert eng.backend.document_get(ids=[ocr_document.id])["ids"] == []
        after_rollback = eng.backend.document_query(
            query_embeddings=[expected_ocr_embedding],
            n_results=1,
            where={"type": "ocr_document"},
            include=["documents", "metadatas"],
        )
        assert after_rollback["ids"][0] == []

    node = Node(
        label="X",
        type="entity",
        summary="abc",
        mentions=[kg_grounding(doc.id, end_char=3, excerpt="abc")],
    )
    eng.write.add_node(node, doc_id=doc.id)
    got = eng.backend.node_get(ids=[node.id], include=["embeddings", "documents"])
    emb = got["embeddings"][0]
    expected = eng._embed_one(got["documents"][0])
    assert len(emb) == len(expected)
    assert all(abs(a - b) < 1e-4 for a, b in zip(expected, emb)), (
        f"custom embedding mismatch: expected={expected!r}, actual={emb!r}"
    )


def test_chroma_adapter_preserves_legacy_embedder_parameter_name():
    chroma_types = pytest.importorskip("chromadb.api.types")
    from kogwistar.engine_core.engine import _ChromaInputEmbeddingAdapter

    class LegacyEmbedder:
        @staticmethod
        def name() -> str:
            return "LegacyEmbedder"

        def __call__(self, documents_or_texts: list[str]) -> list[list[float]]:
            return [[float(len(text))] for text in documents_or_texts]

    adapter = _ChromaInputEmbeddingAdapter(LegacyEmbedder())

    chroma_types.validate_embedding_function(adapter)
    assert adapter.name() == "LegacyEmbedder"
    assert adapter(["abc", "xy"]) == [[3.0], [2.0]]
    assert adapter(("abc", "xy")) == [[3.0], [2.0]]

    class UnnamedEmbedder:
        def __call__(self, documents_or_texts: list[str]) -> list[list[float]]:
            return [[float(len(text))] for text in documents_or_texts]

    unnamed_adapter = _ChromaInputEmbeddingAdapter(UnnamedEmbedder())
    chroma_types.validate_embedding_function(unnamed_adapter)
    assert unnamed_adapter.name() == "UnnamedEmbedder"

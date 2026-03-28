from langchain_core.documents import Document

from src.rag_engine import RAGEngine


class FakeVectorStore:
    def __init__(self) -> None:
        self.deleted_ids = None
        self.get_calls = []

    def get(self, **kwargs):
        self.get_calls.append(kwargs)
        return {"ids": ["id-1", "id-2"]}

    def delete(self, ids):
        self.deleted_ids = ids


def test_delete_by_source_removes_matching_documents_from_cache() -> None:
    engine = RAGEngine(config={"use_markdown_headers": False})
    engine.vectorstore = FakeVectorStore()
    engine._documents_cache = [
        Document(page_content="keep", metadata={"source": "keep.md"}),
        Document(page_content="drop", metadata={"source": "drop.md"}),
    ]

    deleted = engine.delete_by_source("drop.md")

    assert deleted == 2
    assert engine.vectorstore.deleted_ids == ["id-1", "id-2"]
    assert [doc.metadata["source"] for doc in engine._documents_cache] == ["keep.md"]


def test_add_to_documents_cache_appends_new_documents() -> None:
    engine = RAGEngine(config={"use_markdown_headers": False})
    existing = Document(page_content="one", metadata={"source": "one.md"})
    new_doc = Document(page_content="two", metadata={"source": "two.md"})
    engine._documents_cache = [existing]

    engine.add_to_documents_cache([new_doc])

    assert [doc.metadata["source"] for doc in engine._documents_cache] == [
        "one.md",
        "two.md",
    ]

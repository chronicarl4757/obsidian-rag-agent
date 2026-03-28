from langchain_core.documents import Document

from src.backends.chroma_store import ChromaDocumentStore


class FakeCollection:
    def __init__(self, count: int) -> None:
        self._count = count

    def count(self) -> int:
        return self._count


class FakeChroma:
    def __init__(self, persist_directory, embedding_function) -> None:
        self.persist_directory = persist_directory
        self.embedding_function = embedding_function
        self._collection = FakeCollection(3)
        self.deleted_ids = None
        self.added = []

    @classmethod
    def from_documents(cls, documents, embedding, persist_directory):
        instance = cls(
            persist_directory=persist_directory,
            embedding_function=embedding,
        )
        instance.added.extend(documents)
        return instance

    def get(self, **kwargs):
        return {"ids": ["id-1"]}

    def delete(self, ids):
        self.deleted_ids = ids

    def add_documents(self, documents):
        self.added.extend(documents)

    def similarity_search_with_score(self, query: str, k: int):
        return []

    def as_retriever(self, **kwargs):
        return ("retriever", kwargs)


def test_chroma_document_store_defers_embedding_factory_until_load(monkeypatch) -> None:
    calls = 0

    def factory():
        nonlocal calls
        calls += 1
        return "embedding-backend"

    monkeypatch.setattr("src.backends.chroma_store.Chroma", FakeChroma)
    store = ChromaDocumentStore(
        persist_directory="/tmp/chroma",
        embedding_factory=factory,
    )

    assert calls == 0
    store.load_vectorstore()

    assert calls == 1
    assert store.vectorstore.embedding_function == "embedding-backend"


def test_chroma_document_store_delete_updates_cache(monkeypatch) -> None:
    monkeypatch.setattr("src.backends.chroma_store.Chroma", FakeChroma)
    store = ChromaDocumentStore(
        persist_directory="/tmp/chroma",
        embedding_factory=lambda: "embedding-backend",
    )
    store.vectorstore = FakeChroma("/tmp/chroma", "embedding-backend")
    store.documents_cache = [
        Document(page_content="keep", metadata={"source": "keep.md"}),
        Document(page_content="drop", metadata={"source": "drop.md"}),
    ]

    deleted = store.delete_by_source("drop.md")

    assert deleted == 1
    assert store.vectorstore.deleted_ids == ["id-1"]
    assert [doc.metadata["source"] for doc in store.documents_cache] == ["keep.md"]

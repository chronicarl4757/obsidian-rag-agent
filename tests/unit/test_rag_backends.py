from langchain_core.documents import Document

from src.backends.rag import RAGSearchBackend, RAGVectorBackend


class FakeSearchRuntime:
    def __init__(self) -> None:
        self.calls = []

    def retrieve_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid: bool | None = None,
        use_reranker: bool | None = None,
        rerank_top_k: int | None = None,
    ):
        self.calls.append(
            (query, top_k, use_hybrid, use_reranker, rerank_top_k),
        )
        return [
            Document(
                page_content="body",
                metadata={"source": "note.md", "filename": "note.md"},
            )
        ]


class FakeDocumentStore:
    def __init__(self) -> None:
        self.vectorstore = None
        self.documents_cache = []
        self.created = []
        self.loaded = 0
        self.deleted = []
        self.added = []

    def create_from_documents(self, documents):
        docs = list(documents)
        self.created.append(docs)
        self.vectorstore = type(
            "VectorStore",
            (),
            {"add_documents": self.added.extend},
        )()
        return docs

    def load_vectorstore(self):
        self.loaded += 1
        self.vectorstore = type(
            "VectorStore",
            (),
            {"add_documents": self.added.extend},
        )()
        return self.vectorstore

    def delete_by_source(self, source: str) -> int:
        self.deleted.append(source)
        return 2

    def add_to_documents_cache(self, documents) -> None:
        self.documents_cache.extend(documents)

    def get_collection_stats(self) -> dict:
        return {"count": 4}


class FakeEngine:
    def __init__(self) -> None:
        self.config = {"use_markdown_headers": False, "child_chunk_size": 123}
        self.search_runtime = FakeSearchRuntime()
        self.document_store = FakeDocumentStore()


def test_rag_search_backend_uses_search_runtime_directly() -> None:
    engine = FakeEngine()
    backend = RAGSearchBackend(engine)

    docs, results = backend.get_relevant_documents(
        "query",
        top_k=3,
        use_hybrid=False,
        use_reranker=True,
    )

    assert engine.search_runtime.calls == [("query", 3, False, True, None)]
    assert [doc.metadata["source"] for doc in docs] == ["note.md"]
    assert results == [
        {
            "rank": 1,
            "score": 1.0,
            "content": "body",
            "source": "note.md",
            "filename": "note.md",
        }
    ]


def test_rag_vector_backend_uses_document_store_directly() -> None:
    engine = FakeEngine()
    backend = RAGVectorBackend(engine)
    docs = [Document(page_content="body", metadata={"source": "note.md"})]

    created = backend.create_vectorstore(docs, use_markdown_headers=False)
    deleted = backend.delete_by_source("note.md")
    backend.add_documents(docs)
    backend.add_to_documents_cache(docs)
    stats = backend.get_collection_stats()

    assert created == docs
    assert deleted == 2
    assert engine.document_store.created == [docs]
    assert engine.document_store.deleted == ["note.md"]
    assert engine.document_store.added == docs
    assert engine.document_store.documents_cache == docs
    assert stats == {"count": 4}


def test_rag_vector_backend_loads_store_before_adding_documents() -> None:
    engine = FakeEngine()
    backend = RAGVectorBackend(engine)
    docs = [Document(page_content="body", metadata={"source": "note.md"})]

    backend.add_documents(docs)

    assert engine.document_store.loaded == 1
    assert engine.document_store.added == docs

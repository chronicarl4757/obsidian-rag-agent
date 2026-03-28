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


class FakeSearchRuntime:
    def __init__(self) -> None:
        self.relevant_calls = []
        self.search_calls = []
        self.retriever_calls = []
        self.docs = [
            Document(page_content="doc", metadata={"source": "one.md", "filename": "one.md"})
        ]

    def get_retriever(self, **kwargs):
        self.retriever_calls.append(kwargs)
        return ("retriever", kwargs)

    def search(self, query: str, top_k: int = 4):
        self.search_calls.append((query, top_k))
        return self.docs[:top_k]

    def retrieve_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid=None,
        use_reranker=None,
        rerank_top_k=None,
    ):
        self.relevant_calls.append(
            {
                "query": query,
                "top_k": top_k,
                "use_hybrid": use_hybrid,
                "use_reranker": use_reranker,
                "rerank_top_k": rerank_top_k,
            }
        )
        return self.docs[:top_k]


class FakeSearchBackend:
    def __init__(self) -> None:
        self.calls = []
        self.docs = [
            Document(page_content="doc", metadata={"source": "one.md", "filename": "one.md"})
        ]

    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid=None,
        use_reranker=None,
    ):
        self.calls.append((query, top_k, use_hybrid, use_reranker))
        return self.docs[:top_k], [
            {
                "rank": 1,
                "score": 1.0,
                "content": "doc",
                "source": "one.md",
                "filename": "one.md",
            }
        ]


class FakeVectorBackend:
    def __init__(self) -> None:
        self.create_calls = []

    def create_vectorstore(self, documents, use_markdown_headers=True):
        docs = list(documents)
        self.create_calls.append((docs, use_markdown_headers))
        return docs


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


def test_get_relevant_documents_delegates_to_search_runtime() -> None:
    runtime = FakeSearchRuntime()
    engine = RAGEngine(
        config={"use_markdown_headers": False},
        search_runtime=runtime,
    )

    docs, results = engine.get_relevant_documents(
        "query",
        top_k=1,
        use_hybrid=True,
        use_reranker=False,
    )

    assert [doc.metadata["source"] for doc in docs] == ["one.md"]
    assert results == [
        {
            "rank": 1,
            "score": 1.0,
            "content": "doc",
            "source": "one.md",
            "filename": "one.md",
        }
    ]
    assert runtime.relevant_calls == [
        {
            "query": "query",
            "top_k": 1,
            "use_hybrid": True,
            "use_reranker": False,
            "rerank_top_k": None,
        }
    ]


def test_search_and_get_retriever_delegate_to_search_runtime() -> None:
    runtime = FakeSearchRuntime()
    engine = RAGEngine(
        config={"use_markdown_headers": False},
        search_runtime=runtime,
    )

    retriever = engine.get_retriever(top_k=3, use_hybrid=False)
    docs = engine.search("query", top_k=2)

    assert retriever == (
        "retriever",
        {
            "search_type": "mmr",
            "top_k": 3,
            "fetch_k": 20,
            "lambda_mult": 0.5,
            "use_hybrid": False,
        },
    )
    assert [doc.metadata["source"] for doc in docs] == ["one.md"]
    assert runtime.search_calls == [("query", 2)]
    assert runtime.retriever_calls == [
        {
            "search_type": "mmr",
            "top_k": 3,
            "fetch_k": 20,
            "lambda_mult": 0.5,
            "use_hybrid": False,
        }
    ]


def test_create_vectorstore_delegates_to_vector_backend() -> None:
    backend = FakeVectorBackend()
    docs = [Document(page_content="doc", metadata={"source": "one.md"})]
    engine = RAGEngine(
        config={"use_markdown_headers": False},
        vector_backend=backend,
    )

    created = engine.create_vectorstore(docs, use_markdown_headers=False)

    assert created == docs
    assert backend.create_calls == [(docs, False)]


def test_get_relevant_documents_can_delegate_to_search_backend() -> None:
    backend = FakeSearchBackend()
    engine = RAGEngine(
        config={"use_markdown_headers": False},
        search_backend=backend,
    )

    docs, results = engine.get_relevant_documents(
        "query",
        top_k=1,
        use_hybrid=True,
        use_reranker=False,
    )

    assert [doc.metadata["source"] for doc in docs] == ["one.md"]
    assert results[0]["source"] == "one.md"
    assert backend.calls == [("query", 1, True, False)]

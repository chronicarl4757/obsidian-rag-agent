from langchain_core.documents import Document

from src.retrieval.service import RetrievalService, SearchRequest


class FakeEnhancer:
    def generate_multi_query(self, query: str, num_queries: int = 3):
        return [query, f"{query} alt"]

    def generate_hyde(self, query: str) -> str:
        return f"{query} hypothetical"


class FakeRAGEngine:
    def __init__(self) -> None:
        self.calls = []
        self.docs_by_query = {}

    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid=None,
        use_reranker=None,
    ):
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "use_hybrid": use_hybrid,
                "use_reranker": use_reranker,
            }
        )
        docs = self.docs_by_query.get(query, [])
        return docs[:top_k], [
            {
                "rank": index + 1,
                "score": 1.0,
                "content": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "filename": doc.metadata.get("filename", "unknown"),
            }
            for index, doc in enumerate(docs[:top_k])
        ]

    def get_collection_stats(self):
        return {"count": 3}


class FakeSearchBackend:
    def __init__(self) -> None:
        self.calls = []

    def get_collection_stats(self):
        return {"count": 11}

    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid=None,
        use_reranker=None,
    ):
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "use_hybrid": use_hybrid,
                "use_reranker": use_reranker,
            }
        )
        docs = [
            Document(
                page_content="backend-doc",
                metadata={"source": "backend.md", "filename": "backend.md"},
            )
        ]
        return docs, [
            {
                "rank": 1,
                "score": 1.0,
                "content": "backend-doc",
                "source": "backend.md",
                "filename": "backend.md",
            }
        ]


def test_retrieval_service_uses_direct_engine_path_without_rewrite() -> None:
    engine = FakeRAGEngine()
    engine.docs_by_query["query"] = [
        Document(page_content="doc1", metadata={"source": "one.md", "filename": "one.md"})
    ]
    service = RetrievalService(rag_engine=engine, enhancer_factory=lambda: FakeEnhancer())

    response = service.search(
        SearchRequest(
            query="query",
            top_k=2,
            use_hybrid=False,
            use_reranker=True,
        )
    )

    assert response.retrieval_mode == "vector"
    assert response.rewrite_mode == "none"
    assert response.reranked is True
    assert len(response.results) == 1
    assert engine.calls == [
        {
            "query": "query",
            "top_k": 2,
            "use_hybrid": False,
            "use_reranker": True,
        }
    ]


def test_retrieval_service_applies_rewrite_queries_without_losing_flags() -> None:
    engine = FakeRAGEngine()
    engine.docs_by_query = {
        "query": [
            Document(page_content="doc1", metadata={"source": "one.md", "filename": "one.md"})
        ],
        "query alt": [
            Document(page_content="doc2", metadata={"source": "two.md", "filename": "two.md"})
        ],
        "query hypothetical": [
            Document(page_content="doc3", metadata={"source": "three.md", "filename": "three.md"})
        ],
    }
    service = RetrievalService(rag_engine=engine, enhancer_factory=lambda: FakeEnhancer())

    response = service.search(
        SearchRequest(
            query="query",
            top_k=3,
            use_hybrid=True,
            use_reranker=False,
            use_multi_query=True,
            use_hyde=True,
        )
    )

    assert response.retrieval_mode == "hybrid"
    assert response.rewrite_mode == "multi_query_hyde"
    assert response.reranked is False
    assert [result["source"] for result in response.results] == [
        "one.md",
        "three.md",
        "two.md",
    ]
    assert engine.calls == [
        {
            "query": "query",
            "top_k": 3,
            "use_hybrid": True,
            "use_reranker": False,
        },
        {
            "query": "query hypothetical",
            "top_k": 3,
            "use_hybrid": True,
            "use_reranker": False,
        },
        {
            "query": "query alt",
            "top_k": 3,
            "use_hybrid": True,
            "use_reranker": False,
        },
    ]


def test_retrieval_service_can_use_injected_search_backend() -> None:
    backend = FakeSearchBackend()
    service = RetrievalService(
        search_backend=backend,
        enhancer_factory=lambda: FakeEnhancer(),
    )

    response = service.search(
        SearchRequest(
            query="backend query",
            top_k=1,
            use_hybrid=False,
            use_reranker=False,
        )
    )

    assert response.total_docs == 11
    assert response.results[0]["source"] == "backend.md"
    assert backend.calls == [
        {
            "query": "backend query",
            "top_k": 1,
            "use_hybrid": False,
            "use_reranker": False,
        }
    ]

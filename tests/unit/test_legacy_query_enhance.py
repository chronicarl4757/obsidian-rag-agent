from langchain_core.documents import Document

from src.retrievers.query_enhance import QueryEnhancer, hyde_retrieve, multi_query_retrieve


class FakeEnhancer(QueryEnhancer):
    def __init__(self) -> None:
        pass

    def generate_multi_query(self, original_query: str, num_queries: int = 3) -> list[str]:
        return [original_query, f"{original_query} alt"]

    def generate_hyde(self, query: str) -> str:
        return f"{query} hypothetical"


class FakeBackend:
    def __init__(self) -> None:
        self.calls = []

    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid=None,
        use_reranker=None,
    ):
        self.calls.append(query)
        docs = {
            "q": [Document(page_content="one", metadata={"source": "one.md"})],
            "q alt": [Document(page_content="two", metadata={"source": "two.md"})],
            "q hypothetical": [Document(page_content="three", metadata={"source": "three.md"})],
        }[query]
        return docs[:top_k], []


class BackendFacade:
    def __init__(self, backend) -> None:
        self.backend = backend

    def get_relevant_documents(self, *args, **kwargs):
        return self.backend.get_relevant_documents(*args, **kwargs)


def test_legacy_multi_query_retrieve_uses_backend_get_relevant_documents() -> None:
    backend = FakeBackend()

    docs = multi_query_retrieve(
        backend,
        "q",
        enhancer=FakeEnhancer(),
        top_k=2,
        num_queries=2,
    )

    assert [doc.metadata["source"] for doc in docs] == ["one.md", "two.md"]
    assert backend.calls == ["q", "q alt"]


def test_legacy_hyde_retrieve_uses_backend_get_relevant_documents() -> None:
    backend = FakeBackend()

    docs = hyde_retrieve(
        backend,
        "q",
        enhancer=FakeEnhancer(),
        top_k=1,
    )

    assert [doc.metadata["source"] for doc in docs] == ["three.md"]
    assert backend.calls == ["q hypothetical"]


def test_legacy_query_helpers_accept_any_backend_with_get_relevant_documents() -> None:
    backend = BackendFacade(FakeBackend())

    docs = multi_query_retrieve(
        backend,
        "q",
        enhancer=FakeEnhancer(),
        top_k=1,
        num_queries=2,
    )

    assert [doc.metadata["source"] for doc in docs] == ["one.md"]

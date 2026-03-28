from dataclasses import dataclass

from langchain_core.documents import Document

from src import evaluator as evaluator_module
from src.evaluator import RAGEvaluator


class FakeIndexingService:
    def __init__(self) -> None:
        self.calls = []

    def build_full_index(self, directory=None, use_markdown_headers=True):
        self.calls.append((directory, use_markdown_headers))
        return {
            "status": "success",
            "total_chunks": 3,
        }


@dataclass
class FakeSearchResponse:
    query: str
    total_docs: int
    results: list[dict]
    retrieval_mode: str
    rewrite_mode: str
    reranked: bool
    documents: list[Document]


class FakeRetrievalService:
    def __init__(self) -> None:
        self.requests = []

    def search(self, request):
        self.requests.append(request)
        docs = [
            Document(page_content="context", metadata={"source": "a.md"}),
            Document(page_content="more", metadata={"source": "b.md"}),
        ]
        return FakeSearchResponse(
            query=request.query,
            total_docs=2,
            results=[
                {"source": "a.md", "content": "context"},
                {"source": "b.md", "content": "more"},
            ],
            retrieval_mode="vector",
            rewrite_mode="none",
            reranked=False,
            documents=docs,
        )


def test_rag_evaluator_uses_injected_services() -> None:
    indexing = FakeIndexingService()
    retrieval = FakeRetrievalService()
    evaluator = RAGEvaluator(
        client=object(),
        indexing_service=indexing,
        retrieval_service=retrieval,
    )
    evaluator.generate_answer = lambda question, docs: "answer [a.md]"
    evaluator.calculate_answer_relevance = lambda question, answer: 5.0

    assert evaluator.build_index("/vault") == 3
    result = evaluator.evaluate_single(
        question="what",
        ground_truth_docs=["a.md"],
        top_k=2,
    )

    assert indexing.calls == [("/vault", True)]
    assert len(retrieval.requests) == 1
    request = retrieval.requests[0]
    assert request.query == "what"
    assert request.top_k == 2
    assert result["retrieved_sources"] == ["a.md", "b.md"]
    assert result["search_results"] == [
        {"source": "a.md", "content": "context"},
        {"source": "b.md", "content": "more"},
    ]


def test_rag_evaluator_builds_default_services_via_application_container(monkeypatch) -> None:
    indexing = FakeIndexingService()
    retrieval = FakeRetrievalService()

    class FakeContainer:
        def get_indexing_service(self):
            return indexing

        def get_retrieval_service(self):
            return retrieval

    monkeypatch.setattr(
        evaluator_module,
        "OpenAI",
        lambda **kwargs: {"kwargs": kwargs},
    )
    monkeypatch.setattr(
        evaluator_module.ApplicationContainer,
        "build_default",
        lambda **kwargs: FakeContainer(),
    )

    evaluator = RAGEvaluator()

    assert evaluator.indexing_service is indexing
    assert evaluator.retrieval_service is retrieval
    assert evaluator.client == {
        "kwargs": {
            "api_key": evaluator.kimi_api_key,
            "base_url": evaluator.kimi_base_url,
        }
    }

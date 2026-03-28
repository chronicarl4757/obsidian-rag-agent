from src import mcp_server


class FakeResponse:
    def __init__(self) -> None:
        self.query = "query"
        self.total_docs = 7
        self.results = [
            {
                "rank": 1,
                "score": 1.0,
                "content": "doc1",
                "source": "one.md",
                "filename": "one.md",
            }
        ]
        self.retrieval_mode = "hybrid"
        self.rewrite_mode = "multi_query"
        self.reranked = False


class FakeRetrievalService:
    def __init__(self) -> None:
        self.requests = []

    def search(self, request):
        self.requests.append(request)
        return FakeResponse()


def test_search_knowledge_delegates_to_retrieval_service(monkeypatch) -> None:
    service = FakeRetrievalService()

    monkeypatch.setattr(mcp_server, "get_retrieval_service", lambda: service)

    result = mcp_server.search_knowledge(
        query="query",
        top_k=5,
        use_hybrid=True,
        use_reranker=False,
        use_multi_query=True,
        use_hyde=False,
    )

    assert result == {
        "status": "success",
        "query": "query",
        "total_docs": 7,
        "results": [
            {
                "rank": 1,
                "score": 1.0,
                "content": "doc1",
                "source": "one.md",
                "filename": "one.md",
            }
        ],
        "retrieval_mode": "hybrid",
        "rewrite_mode": "multi_query",
        "reranked": False,
    }
    assert len(service.requests) == 1
    request = service.requests[0]
    assert request.query == "query"
    assert request.top_k == 5
    assert request.use_hybrid is True
    assert request.use_multi_query is True
    assert request.use_hyde is False

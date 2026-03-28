from src.server.tools import ServerTools


class FakeIndexingService:
    def __init__(self) -> None:
        self.calls = []

    def build_full_index(self, directory: str | None, use_markdown_headers: bool):
        self.calls.append(("build", directory, use_markdown_headers))
        return {"status": "success", "message": "built"}

    def update_incremental(self, directory: str | None, extensions=None):
        self.calls.append(("incremental", directory, extensions))
        return {"status": "success", "message": "incremental"}

    def get_index_status(self):
        self.calls.append(("status",))
        return {"status": "success", "index_state": {"total_files": 1}}


class FakeRetrievalService:
    def __init__(self) -> None:
        self.calls = []

    def search(self, request):
        self.calls.append(request)
        return type(
            "Response",
            (),
            {
                "query": request.query,
                "total_docs": 5,
                "results": [],
                "retrieval_mode": "hybrid",
                "rewrite_mode": "none",
                "reranked": request.use_reranker,
            },
        )()


def test_server_tools_delegate_build_and_incremental_index() -> None:
    indexing = FakeIndexingService()
    tools = ServerTools(indexing_service=indexing, retrieval_service=FakeRetrievalService())

    build = tools.build_index(use_markdown_headers=False)
    incremental = tools.incremental_index(directory="/vault", extensions=[".md"])
    status = tools.index_status()

    assert build == {"status": "success", "message": "built"}
    assert incremental == {"status": "success", "message": "incremental"}
    assert status == {"status": "success", "index_state": {"total_files": 1}}
    assert indexing.calls == [
        ("build", None, False),
        ("incremental", "/vault", [".md"]),
        ("status",),
    ]

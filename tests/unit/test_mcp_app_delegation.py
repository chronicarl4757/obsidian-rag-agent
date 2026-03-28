from src import mcp_server


class FakeTools:
    def search_knowledge(self, **kwargs):
        return {"status": "success", "kind": "search", "kwargs": kwargs}

    def build_index(self, **kwargs):
        return {"status": "success", "kind": "build", "kwargs": kwargs}

    def incremental_index(self, **kwargs):
        return {"status": "success", "kind": "incremental", "kwargs": kwargs}

    def get_stats(self):
        return {"status": "success", "kind": "stats"}

    def index_status(self):
        return {"status": "success", "kind": "index_status"}


class FakeApp:
    def get_server_tools(self):
        return FakeTools()


def test_mcp_server_search_knowledge_delegates_via_app(monkeypatch) -> None:
    monkeypatch.setattr(mcp_server, "get_app", lambda: FakeApp())

    result = mcp_server.search_knowledge(
        query="q",
        top_k=2,
        use_hybrid=False,
        use_reranker=True,
        use_multi_query=True,
        use_hyde=False,
    )

    assert result == {
        "status": "success",
        "kind": "search",
        "kwargs": {
            "query": "q",
            "top_k": 2,
            "use_hybrid": False,
            "use_reranker": True,
            "use_multi_query": True,
            "use_hyde": False,
        },
    }


def test_mcp_server_index_methods_delegate_via_app(monkeypatch) -> None:
    monkeypatch.setattr(mcp_server, "get_app", lambda: FakeApp())

    assert mcp_server.build_index(use_markdown_headers=False) == {
        "status": "success",
        "kind": "build",
        "kwargs": {"use_markdown_headers": False},
    }
    assert mcp_server.incremental_index(directory="/vault", extensions=[".md"]) == {
        "status": "success",
        "kind": "incremental",
        "kwargs": {"directory": "/vault", "extensions": [".md"]},
    }
    assert mcp_server.get_stats() == {"status": "success", "kind": "stats"}
    assert mcp_server.index_status() == {"status": "success", "kind": "index_status"}

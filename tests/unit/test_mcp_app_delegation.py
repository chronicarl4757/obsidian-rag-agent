from src import mcp_server


class FakeTools:
    def list_notes(self):
        return {"status": "success", "kind": "list_notes"}

    def read_note(self, filename: str):
        return {"status": "success", "kind": "read_note", "filename": filename}

    def search_knowledge(self, **kwargs):
        return {"status": "success", "kind": "search", "kwargs": kwargs}

    def build_index(self, **kwargs):
        return {"status": "success", "kind": "build", "kwargs": kwargs}

    def incremental_index(self, **kwargs):
        return {"status": "success", "kind": "incremental", "kwargs": kwargs}

    def get_stats(self):
        return {"status": "success", "kind": "stats"}

    def get_config(self):
        return {"status": "success", "kind": "get_config"}

    def update_config(self, **kwargs):
        return {"status": "success", "kind": "update_config", "kwargs": kwargs}

    def scan_books_directory(self, **kwargs):
        return {"status": "success", "kind": "scan_books", "kwargs": kwargs}

    def cleanup_index(self):
        return {"status": "success", "kind": "cleanup"}

    def index_status(self):
        return {"status": "success", "kind": "index_status"}

    def load_ebook_to_index(self, **kwargs):
        return {"status": "success", "kind": "load_ebook", "kwargs": kwargs}


class FakeApp:
    def get_server_tools(self):
        return FakeTools()


class FailingTools:
    def list_notes(self):
        raise RuntimeError("boom")


class FailingApp:
    def get_server_tools(self):
        return FailingTools()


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


def test_mcp_server_note_and_config_methods_delegate_via_app(monkeypatch) -> None:
    monkeypatch.setattr(mcp_server, "get_app", lambda: FakeApp())

    assert mcp_server.list_notes() == {"status": "success", "kind": "list_notes"}
    assert mcp_server.read_note("folder/a.md") == {
        "status": "success",
        "kind": "read_note",
        "filename": "folder/a.md",
    }
    assert mcp_server.get_config() == {
        "status": "success",
        "kind": "get_config",
    }
    assert mcp_server.update_config(hybrid_enabled=False, hyde_enabled=True) == {
        "status": "success",
        "kind": "update_config",
        "kwargs": {
            "hybrid_enabled": False,
            "hyde_enabled": True,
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
    assert mcp_server.scan_books_directory(directory="/books") == {
        "status": "success",
        "kind": "scan_books",
        "kwargs": {"directory": "/books"},
    }
    assert mcp_server.cleanup_index() == {
        "status": "success",
        "kind": "cleanup",
    }
    assert mcp_server.get_stats() == {"status": "success", "kind": "stats"}
    assert mcp_server.index_status() == {"status": "success", "kind": "index_status"}
    assert mcp_server.load_ebook_to_index(
        file_path="/books/a.epub",
        use_markdown_headers=False,
    ) == {
        "status": "success",
        "kind": "load_ebook",
        "kwargs": {
            "file_path": "/books/a.epub",
            "use_markdown_headers": False,
        },
    }


def test_mcp_server_wraps_tool_errors_consistently(monkeypatch) -> None:
    monkeypatch.setattr(mcp_server, "get_app", lambda: FailingApp())

    assert mcp_server.list_notes() == {
        "status": "error",
        "message": "boom",
    }

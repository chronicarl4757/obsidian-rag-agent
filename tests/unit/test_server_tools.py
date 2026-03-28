from src.server.tools import ServerTools


class FakeIndexingService:
    def __init__(self) -> None:
        self.calls = []

    def ensure_index_ready(self):
        self.calls.append(("ensure_ready",))
        return {"status": "success", "count": 3}

    def build_full_index(self, directory: str | None, use_markdown_headers: bool):
        self.calls.append(("build", directory, use_markdown_headers))
        return {"status": "success", "message": "built"}

    def update_incremental(self, directory: str | None, extensions=None):
        self.calls.append(("incremental", directory, extensions))
        return {"status": "success", "message": "incremental"}

    def get_index_status(self):
        self.calls.append(("status",))
        return {"status": "success", "index_state": {"total_files": 1}}

    def scan_books_directory(self, directory: str | None = None):
        self.calls.append(("scan_books", directory))
        return {"status": "success", "directory": directory, "total_ebooks": 1}

    def cleanup_index(self):
        self.calls.append(("cleanup",))
        return {"status": "success", "deleted_files": ["book.epub"]}

    def load_ebook_to_index(
        self, file_path: str, use_markdown_headers: bool = True
    ):
        self.calls.append(("load_ebook", file_path, use_markdown_headers))
        return {"status": "success", "file": file_path}


class FakeSourceService:
    def __init__(self) -> None:
        self.calls = []

    def list_notes(self):
        self.calls.append(("list_notes",))
        return {"status": "success", "count": 1, "notes": [{"path": "a.md"}]}

    def read_note(self, filename: str):
        self.calls.append(("read_note", filename))
        return {"status": "success", "path": filename, "content": "hello"}


class FakeConfigService:
    def __init__(self) -> None:
        self.calls = []

    def get_config(self):
        self.calls.append(("get_config",))
        return {"status": "success", "config": {"hybrid_enabled": True}}

    def update_config(self, **kwargs):
        self.calls.append(("update_config", kwargs))
        return {"status": "success", "updates": kwargs}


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
    tools = ServerTools(
        indexing_service=indexing,
        retrieval_service=FakeRetrievalService(),
        source_service=FakeSourceService(),
        config_service=FakeConfigService(),
    )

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


def test_server_tools_delegate_source_config_and_ebook_operations() -> None:
    indexing = FakeIndexingService()
    source = FakeSourceService()
    config = FakeConfigService()
    tools = ServerTools(
        indexing_service=indexing,
        retrieval_service=FakeRetrievalService(),
        source_service=source,
        config_service=config,
    )

    assert tools.list_notes() == {
        "status": "success",
        "count": 1,
        "notes": [{"path": "a.md"}],
    }
    assert tools.read_note("folder/a.md") == {
        "status": "success",
        "path": "folder/a.md",
        "content": "hello",
    }
    assert tools.get_config() == {
        "status": "success",
        "config": {"hybrid_enabled": True},
    }
    assert tools.update_config(hybrid_enabled=False, hyde_enabled=True) == {
        "status": "success",
        "updates": {
            "hybrid_enabled": False,
            "hyde_enabled": True,
        },
    }
    assert tools.scan_books_directory("/books") == {
        "status": "success",
        "directory": "/books",
        "total_ebooks": 1,
    }
    assert tools.cleanup_index() == {
        "status": "success",
        "deleted_files": ["book.epub"],
    }
    assert tools.load_ebook_to_index("/books/a.epub", use_markdown_headers=False) == {
        "status": "success",
        "file": "/books/a.epub",
    }

    assert source.calls == [
        ("list_notes",),
        ("read_note", "folder/a.md"),
    ]
    assert config.calls == [
        ("get_config",),
        (
            "update_config",
            {"hybrid_enabled": False, "hyde_enabled": True},
        ),
    ]
    assert indexing.calls == [
        ("scan_books", "/books"),
        ("cleanup",),
        ("load_ebook", "/books/a.epub", False),
    ]


def test_server_tools_search_ensures_index_is_ready_before_retrieval() -> None:
    indexing = FakeIndexingService()
    retrieval = FakeRetrievalService()
    tools = ServerTools(
        indexing_service=indexing,
        retrieval_service=retrieval,
        source_service=FakeSourceService(),
        config_service=FakeConfigService(),
    )

    result = tools.search_knowledge("query", top_k=2, use_hybrid=False)

    assert result["status"] == "success"
    assert indexing.calls == [("ensure_ready",)]
    assert len(retrieval.calls) == 1

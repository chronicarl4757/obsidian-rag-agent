from src.server.app import ApplicationContainer


class FakeRAGEngine:
    def __init__(self) -> None:
        self.config = {}


class FakeIndexManager:
    pass


def test_application_container_builds_server_tools_with_services() -> None:
    engine = FakeRAGEngine()
    manager = FakeIndexManager()

    container = ApplicationContainer(
        rag_engine=engine,
        index_manager=manager,
        note_loader=lambda directory=None: [],
        ebook_loader=lambda file_path: [],
        query_enhancement_factory=lambda: object(),
    )

    tools = container.get_server_tools()

    assert tools.retrieval_service is container.get_retrieval_service()
    assert tools.indexing_service is container.get_indexing_service()
    assert tools.source_service is container.get_source_service()
    assert tools.config_service is container.get_config_service()
    assert container.get_retrieval_service().rag_engine is engine
    assert container.get_indexing_service().index_manager is manager


def test_application_container_build_default_wires_runtime_dependencies(monkeypatch) -> None:
    engine = FakeRAGEngine()
    manager = FakeIndexManager()

    monkeypatch.setattr(
        "src.server.app.load_obsidian_notes",
        lambda directory=None: [],
    )
    monkeypatch.setattr(
        "src.server.app.get_note_list",
        lambda directory=None: [],
    )
    monkeypatch.setattr(
        "src.server.app.load_ebook",
        lambda file_path: [],
    )
    monkeypatch.setattr(
        "src.server.app.get_ebook_list",
        lambda directory=None: [],
    )
    monkeypatch.setattr(
        "src.server.app.build_query_enhancement_service",
        lambda **kwargs: {"kwargs": kwargs},
    )

    container = ApplicationContainer.build_default(
        rag_engine=engine,
        index_manager=manager,
        vault_root="/vault",
        retriever_config={"hybrid_enabled": True},
        kimi_api_key="secret",
        kimi_base_url="https://example.test/v1",
    )

    assert container.rag_engine is engine
    assert container.index_manager is manager
    assert container.vault_root == "/vault"
    assert container.books_root == "/vault/books"
    assert container.retriever_config == {"hybrid_enabled": True}
    assert container.note_loader() == []
    assert container.note_list_loader() == []
    assert container.ebook_loader("/tmp/a.epub") == []
    assert container.ebook_list_loader("/tmp/books") == []
    assert container.query_enhancement_factory() == {
        "kwargs": {
            "api_key": "secret",
            "base_url": "https://example.test/v1",
        }
    }

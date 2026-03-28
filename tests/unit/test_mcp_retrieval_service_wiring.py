from src import mcp_server


class FakeEngine:
    def __init__(self, persist_directory: str) -> None:
        self.persist_directory = persist_directory
        self.config = {}


def test_get_app_tracks_current_rag_engine(monkeypatch) -> None:
    original_app = mcp_server.app_container
    original_engine = mcp_server.rag_engine

    try:
        first_engine = FakeEngine("/tmp/first")
        second_engine = FakeEngine("/tmp/second")
        mcp_server.app_container = None
        mcp_server.rag_engine = first_engine

        monkeypatch.setattr(
            "src.services.query_enhancement.build_query_enhancement_service",
            lambda **kwargs: object(),
        )

        first_app = mcp_server.get_app()
        assert first_app.rag_engine is first_engine

        mcp_server.rag_engine = second_engine
        second_app = mcp_server.get_app()

        assert second_app.rag_engine is second_engine
    finally:
        mcp_server.app_container = original_app
        mcp_server.rag_engine = original_engine


def test_get_app_builds_default_application_container(monkeypatch) -> None:
    original_app = mcp_server.app_container
    original_engine = mcp_server.rag_engine

    class FakeContainer:
        def __init__(self, rag_engine) -> None:
            self.rag_engine = rag_engine

    try:
        engine = object()
        mcp_server.app_container = None
        mcp_server.rag_engine = engine

        monkeypatch.setattr(
            "src.server.app.ApplicationContainer.build_default",
            lambda **kwargs: FakeContainer(kwargs["rag_engine"]),
        )

        app = mcp_server.get_app()

        assert isinstance(app, FakeContainer)
        assert app.rag_engine is engine
    finally:
        mcp_server.app_container = original_app
        mcp_server.rag_engine = original_engine

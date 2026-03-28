from src import mcp_server


def test_get_app_tracks_current_rag_engine(monkeypatch) -> None:
    original_app = mcp_server.app_container
    original_engine = mcp_server.rag_engine

    try:
        first_engine = object()
        second_engine = object()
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

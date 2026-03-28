from src import mcp_server


def test_get_retrieval_service_tracks_current_rag_engine(monkeypatch) -> None:
    original_service = mcp_server.retrieval_service
    original_engine = mcp_server.rag_engine

    try:
        first_engine = object()
        second_engine = object()
        mcp_server.retrieval_service = None
        mcp_server.rag_engine = first_engine

        class FakeEnhancer:
            pass

        monkeypatch.setattr(
            "src.services.query_enhancement.build_query_enhancement_service",
            lambda **kwargs: FakeEnhancer(),
        )

        first_service = mcp_server.get_retrieval_service()
        assert first_service.rag_engine is first_engine

        mcp_server.rag_engine = second_engine
        second_service = mcp_server.get_retrieval_service()

        assert second_service.rag_engine is second_engine
    finally:
        mcp_server.retrieval_service = original_service
        mcp_server.rag_engine = original_engine

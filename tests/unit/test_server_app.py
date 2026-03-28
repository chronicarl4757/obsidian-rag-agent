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
    assert container.get_retrieval_service().rag_engine is engine
    assert container.get_indexing_service().index_manager is manager

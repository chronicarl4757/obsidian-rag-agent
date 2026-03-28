from src.indexing import IndexingService
from src.retrieval import RetrievalService
from src.server.tools import ServerTools


class ApplicationContainer:
    def __init__(
        self,
        rag_engine,
        index_manager,
        note_loader,
        ebook_loader,
        query_enhancement_factory,
    ) -> None:
        self.rag_engine = rag_engine
        self.index_manager = index_manager
        self.note_loader = note_loader
        self.ebook_loader = ebook_loader
        self.query_enhancement_factory = query_enhancement_factory
        self._retrieval_service = None
        self._indexing_service = None
        self._server_tools = None

    def get_retrieval_service(self):
        if self._retrieval_service is None:
            self._retrieval_service = RetrievalService(
                rag_engine=self.rag_engine,
                enhancer_factory=self.query_enhancement_factory,
            )
        return self._retrieval_service

    def get_indexing_service(self):
        if self._indexing_service is None:
            self._indexing_service = IndexingService(
                rag_engine=self.rag_engine,
                index_manager=self.index_manager,
                note_loader=self.note_loader,
                ebook_loader=self.ebook_loader,
            )
        return self._indexing_service

    def get_server_tools(self):
        if self._server_tools is None:
            self._server_tools = ServerTools(
                indexing_service=self.get_indexing_service(),
                retrieval_service=self.get_retrieval_service(),
            )
        return self._server_tools

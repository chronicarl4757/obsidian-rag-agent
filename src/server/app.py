from pathlib import Path

from src.config import KIMI_BASE_URL
from src.indexing import IndexingService
from src.ebook_loader import get_ebook_list, load_ebook
from src.incremental import IncrementalIndexManager
from src.obsidian_loader import get_note_list, load_obsidian_notes
from src.retrieval import RetrievalService
from src.services import (
    ConfigService,
    SourceService,
    build_query_enhancement_service,
)
from src.server.tools import ServerTools


class ApplicationContainer:
    @classmethod
    def build_default(
        cls,
        *,
        rag_engine,
        index_manager=None,
        vault_root: str,
        retriever_config: dict | None = None,
        kimi_api_key: str = "",
        kimi_base_url: str = KIMI_BASE_URL,
    ) -> "ApplicationContainer":
        manager = index_manager or IncrementalIndexManager(rag_engine.persist_directory)
        books_root = str(Path(vault_root) / "books")
        return cls(
            rag_engine=rag_engine,
            index_manager=manager,
            note_loader=load_obsidian_notes,
            note_list_loader=get_note_list,
            ebook_loader=load_ebook,
            ebook_list_loader=get_ebook_list,
            vault_root=vault_root,
            books_root=books_root,
            retriever_config=retriever_config,
            query_enhancement_factory=lambda: build_query_enhancement_service(
                api_key=kimi_api_key,
                base_url=kimi_base_url,
            ),
        )

    def __init__(
        self,
        rag_engine,
        index_manager,
        note_loader,
        ebook_loader,
        query_enhancement_factory,
        note_list_loader=None,
        ebook_list_loader=None,
        vault_root: str | None = None,
        books_root: str | None = None,
        retriever_config: dict | None = None,
    ) -> None:
        self.rag_engine = rag_engine
        self.index_manager = index_manager
        self.note_loader = note_loader
        self.ebook_loader = ebook_loader
        self.query_enhancement_factory = query_enhancement_factory
        self.note_list_loader = note_list_loader or (lambda *_args, **_kwargs: [])
        self.ebook_list_loader = ebook_list_loader
        self.vault_root = vault_root
        self.books_root = books_root
        self.retriever_config = retriever_config if retriever_config is not None else {}
        self._retrieval_service = None
        self._indexing_service = None
        self._source_service = None
        self._config_service = None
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
                ebook_list_loader=self.ebook_list_loader,
                vault_root=self.vault_root,
                books_root=self.books_root,
            )
        return self._indexing_service

    def get_source_service(self):
        if self._source_service is None:
            self._source_service = SourceService(
                vault_root=self.vault_root or ".",
                note_list_loader=self.note_list_loader,
            )
        return self._source_service

    def get_config_service(self):
        if self._config_service is None:
            self._config_service = ConfigService(
                retriever_config=self.retriever_config,
                rag_engine_config=self.rag_engine.config,
            )
        return self._config_service

    def get_server_tools(self):
        if self._server_tools is None:
            self._server_tools = ServerTools(
                indexing_service=self.get_indexing_service(),
                retrieval_service=self.get_retrieval_service(),
                source_service=self.get_source_service(),
                config_service=self.get_config_service(),
            )
        return self._server_tools

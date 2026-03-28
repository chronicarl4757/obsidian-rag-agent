from typing import List, Optional, Tuple

from langchain_core.documents import Document

from src.backends import ChromaDocumentStore, RAGSearchBackend, RAGVectorBackend, SearchRuntime
from src.config import CHROMA_PERSIST_DIRECTORY, RETRIEVER_CONFIG


class RAGEngine:
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        config: Optional[dict] = None,
        document_store: ChromaDocumentStore | None = None,
        embedding_factory=None,
        search_runtime=None,
        search_backend=None,
        vector_backend=None,
    ):
        self.persist_directory = persist_directory or CHROMA_PERSIST_DIRECTORY
        self.retriever = None
        self.config = config or RETRIEVER_CONFIG
        self.document_store = document_store or ChromaDocumentStore(
            persist_directory=self.persist_directory,
            embedding_factory=embedding_factory,
        )
        self.search_runtime = search_runtime or SearchRuntime(
            document_store=self.document_store,
            config=self.config,
        )
        self.search_backend = search_backend or RAGSearchBackend(self)
        self.vector_backend = vector_backend or RAGVectorBackend(self)

    @property
    def vectorstore(self):
        return self.document_store.vectorstore

    @vectorstore.setter
    def vectorstore(self, value) -> None:
        self.document_store.vectorstore = value

    @property
    def _documents_cache(self) -> List[Document]:
        return self.document_store.documents_cache

    @_documents_cache.setter
    def _documents_cache(self, value: List[Document]) -> None:
        self.document_store.documents_cache = value

    def create_vectorstore(
        self,
        documents: List[Document],
        use_markdown_headers: Optional[bool] = None,
    ):
        use_md = (
            use_markdown_headers
            if use_markdown_headers is not None
            else self.config.get("use_markdown_headers", False)
        )
        return self.vector_backend.create_vectorstore(
            documents,
            use_markdown_headers=use_md,
        )

    def load_vectorstore(self):
        return self.document_store.load_vectorstore()

    def get_retriever(
        self,
        search_type: str = "mmr",
        top_k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        use_hybrid: Optional[bool] = None,
    ):
        self.retriever = self.search_runtime.get_retriever(
            search_type=search_type,
            top_k=top_k,
            fetch_k=fetch_k,
            lambda_mult=lambda_mult,
            use_hybrid=use_hybrid,
        )
        return self.retriever

    def search(self, query: str, top_k: int = 4) -> List[Document]:
        return self.search_runtime.search(query, top_k=top_k)

    def delete_by_source(self, source: str) -> int:
        return self.document_store.delete_by_source(source)

    def add_to_documents_cache(self, documents: List[Document]) -> None:
        self.document_store.add_to_documents_cache(documents)

    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
        rerank_top_k: Optional[int] = None,
    ) -> Tuple[List[Document], List[dict]]:
        return self.search_backend.get_relevant_documents(
            query,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )

    def get_collection_stats(self) -> dict:
        return self.document_store.get_collection_stats()

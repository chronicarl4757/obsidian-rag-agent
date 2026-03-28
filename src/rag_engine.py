from typing import List, Optional, Tuple
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.retrievers import BaseRetriever
from src.embeddings import get_embedding_function
from src.config import CHROMA_PERSIST_DIRECTORY, RETRIEVER_CONFIG
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from src.splitters import MarkdownHeaderSplitter
from src.retrievers import ReRanker


class RAGEngine:
    def __init__(
        self, persist_directory: Optional[str] = None, config: Optional[dict] = None
    ):
        self.persist_directory = persist_directory or CHROMA_PERSIST_DIRECTORY
        self.embedding_function = get_embedding_function()
        self.vectorstore = None
        self.retriever = None
        self.config = config or RETRIEVER_CONFIG
        self._documents_cache: List[Document] = []
        self._reranker = None

    def create_vectorstore(
        self,
        documents: List[Document],
        use_markdown_headers: Optional[bool] = None,
    ) -> Chroma:
        use_md = (
            use_markdown_headers
            if use_markdown_headers is not None
            else self.config.get("use_markdown_headers", False)
        )

        if use_md:
            splitter = MarkdownHeaderSplitter(
                chunk_size=self.config.get("child_chunk_size", 500),
                chunk_overlap=50,
            )
            documents = splitter.split_documents(documents)

        self._documents_cache = documents
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embedding_function,
            persist_directory=self.persist_directory,
        )
        return self.vectorstore

    def load_vectorstore(self) -> Chroma:
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embedding_function,
        )
        return self.vectorstore

    def _build_hybrid_retriever(self, top_k: int) -> BaseRetriever:
        if not self._documents_cache:
            raise ValueError(
                "No documents cached. Build index first or load documents."
            )

        vector_retriever = self.vectorstore.as_retriever(search_kwargs={"k": top_k * 2})

        bm25_retriever = BM25Retriever.from_documents(
            self._documents_cache,
            k=top_k * 2,
        )

        return EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[
                self.config.get("hybrid_vector_weight", 0.6),
                self.config.get("hybrid_bm25_weight", 0.4),
            ],
        )

    def _get_reranker(self) -> Optional[ReRanker]:
        if self._reranker is None and self.config.get("reranker_enabled", False):
            self._reranker = ReRanker(
                model_name=self.config.get("reranker_model", "BAAI/bge-reranker-base"),
            )
        return self._reranker

    def get_retriever(
        self,
        search_type: str = "mmr",
        top_k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        use_hybrid: Optional[bool] = None,
    ) -> BaseRetriever:
        if self.vectorstore is None:
            self.load_vectorstore()

        use_hyb = (
            use_hybrid
            if use_hybrid is not None
            else self.config.get("hybrid_enabled", False)
        )

        if use_hyb and self.config.get("hybrid_enabled", False):
            self.retriever = self._build_hybrid_retriever(top_k)
        else:
            self.retriever = self.vectorstore.as_retriever(
                search_type=search_type,
                search_kwargs={
                    "k": top_k,
                    "fetch_k": fetch_k,
                    "lambda_mult": lambda_mult,
                },
            )

        return self.retriever

    def search(self, query: str, top_k: int = 4) -> List[Document]:
        if self.vectorstore is None:
            self.load_vectorstore()

        docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=top_k)
        return [doc for doc, score in docs_with_scores]

    def delete_by_source(self, source: str) -> int:
        if self.vectorstore is None:
            self.load_vectorstore()

        result = self.vectorstore.get(where={"source": source}, include=["documents"])
        ids_to_delete = result.get("ids", [])
        if ids_to_delete:
            self.vectorstore.delete(ids=ids_to_delete)
            self._documents_cache = [
                doc
                for doc in self._documents_cache
                if doc.metadata.get("source") != source
            ]
        return len(ids_to_delete)

    def add_to_documents_cache(self, documents: List[Document]) -> None:
        self._documents_cache.extend(documents)

    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid: Optional[bool] = None,
        use_reranker: Optional[bool] = None,
        rerank_top_k: Optional[int] = None,
    ) -> Tuple[List[Document], List[dict]]:
        if self.vectorstore is None:
            self.load_vectorstore()

        use_hyb = (
            use_hybrid
            if use_hybrid is not None
            else self.config.get("hybrid_enabled", False)
        )
        use_rer = (
            use_reranker
            if use_reranker is not None
            else self.config.get("reranker_enabled", False)
        )
        rerank_k = rerank_top_k or self.config.get("rerank_top_k", 10)

        if use_hyb:
            retriever = self.get_retriever(use_hybrid=True, top_k=rerank_k)
            docs = retriever.invoke(query)
        else:
            docs_with_scores = self.vectorstore.similarity_search_with_score(
                query, k=rerank_k
            )
            docs = [doc for doc, _ in docs_with_scores]

        if use_rer and len(docs) > top_k:
            reranker = self._get_reranker()
            if reranker:
                docs = reranker.rerank(query, docs, top_k=top_k)
        elif len(docs) > top_k:
            docs = docs[:top_k]

        results = []
        for i, doc in enumerate(docs):
            results.append(
                {
                    "rank": i + 1,
                    "score": 1.0,
                    "content": doc.page_content[:200] + "..."
                    if len(doc.page_content) > 200
                    else doc.page_content,
                    "source": doc.metadata.get("source", "unknown"),
                    "filename": doc.metadata.get("filename", "unknown"),
                }
            )

        return docs[:top_k], results

    def get_collection_stats(self) -> dict:
        if self.vectorstore is None:
            try:
                self.load_vectorstore()
            except:
                return {"status": "no_data", "count": 0}

        count = self.vectorstore._collection.count()
        return {
            "status": "ok",
            "count": count,
            "persist_directory": self.persist_directory,
        }

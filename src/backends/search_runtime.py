from langchain_core.retrievers import BaseRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


class SearchRuntime:
    def __init__(
        self,
        document_store,
        config: dict,
        reranker_factory=None,
    ) -> None:
        self.document_store = document_store
        self.config = config
        self.reranker_factory = reranker_factory or self._default_reranker_factory
        self._reranker = None
        self._retriever = None

    def _default_reranker_factory(self):
        from src.retrievers import ReRanker

        return ReRanker(
            model_name=self.config.get("reranker_model", "BAAI/bge-reranker-base"),
        )

    def _build_hybrid_retriever(self, top_k: int) -> BaseRetriever:
        if not self.document_store.documents_cache:
            raise ValueError("No documents cached. Build index first or load documents.")

        vector_retriever = self.document_store.as_retriever(
            search_kwargs={"k": top_k * 2}
        )
        bm25_retriever = BM25Retriever.from_documents(
            self.document_store.documents_cache,
            k=top_k * 2,
        )
        return EnsembleRetriever(
            retrievers=[vector_retriever, bm25_retriever],
            weights=[
                self.config.get("hybrid_vector_weight", 0.6),
                self.config.get("hybrid_bm25_weight", 0.4),
            ],
        )

    def _get_reranker(self):
        if self._reranker is None and self.config.get("reranker_enabled", False):
            self._reranker = self.reranker_factory()
        return self._reranker

    def get_retriever(
        self,
        search_type: str = "mmr",
        top_k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        use_hybrid: bool | None = None,
    ):
        self.document_store.ensure_loaded()
        use_hyb = (
            use_hybrid
            if use_hybrid is not None
            else self.config.get("hybrid_enabled", False)
        )

        if use_hyb and self.config.get("hybrid_enabled", False):
            self._retriever = self._build_hybrid_retriever(top_k)
        else:
            self._retriever = self.document_store.as_retriever(
                search_type=search_type,
                search_kwargs={
                    "k": top_k,
                    "fetch_k": fetch_k,
                    "lambda_mult": lambda_mult,
                },
            )
        return self._retriever

    def search(self, query: str, top_k: int = 4):
        docs_with_scores = self.document_store.similarity_search_with_score(query, k=top_k)
        return [doc for doc, _score in docs_with_scores]

    def retrieve_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid: bool | None = None,
        use_reranker: bool | None = None,
        rerank_top_k: int | None = None,
    ):
        self.document_store.ensure_loaded()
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
            docs_with_scores = self.document_store.similarity_search_with_score(
                query, k=rerank_k
            )
            docs = [doc for doc, _score in docs_with_scores]

        if use_rer and len(docs) > top_k:
            reranker = self._get_reranker()
            if reranker:
                docs = reranker.rerank(query, docs, top_k=top_k)
        elif len(docs) > top_k:
            docs = docs[:top_k]

        return docs[:top_k]

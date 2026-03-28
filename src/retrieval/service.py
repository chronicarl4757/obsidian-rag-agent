from dataclasses import dataclass, field
from typing import Any, Callable

from src.backends import RAGSearchBackend


@dataclass(slots=True)
class SearchRequest:
    query: str
    top_k: int = 4
    use_hybrid: bool = True
    use_reranker: bool = False
    use_multi_query: bool = False
    use_hyde: bool = False


@dataclass(slots=True)
class SearchResponse:
    query: str
    total_docs: int
    results: list[dict[str, Any]]
    retrieval_mode: str
    rewrite_mode: str
    reranked: bool
    documents: list[Any] = field(default_factory=list)


class RetrievalService:
    def __init__(
        self,
        rag_engine=None,
        search_backend=None,
        enhancer_factory: Callable[[], Any] | None = None,
    ) -> None:
        self.rag_engine = rag_engine
        self.search_backend = search_backend or RAGSearchBackend(rag_engine)
        self.enhancer_factory = enhancer_factory

    def _build_rewrite_mode(self, request: SearchRequest) -> str:
        if request.use_multi_query and request.use_hyde:
            return "multi_query_hyde"
        if request.use_multi_query:
            return "multi_query"
        if request.use_hyde:
            return "hyde"
        return "none"

    def _build_retrieval_mode(self, request: SearchRequest) -> str:
        return "hybrid" if request.use_hybrid else "vector"

    def _build_results(self, docs: list[Any]) -> list[dict[str, Any]]:
        results = []
        for index, doc in enumerate(docs):
            results.append(
                {
                    "rank": index + 1,
                    "score": 1.0,
                    "content": doc.page_content[:200] + "..."
                    if len(doc.page_content) > 200
                    else doc.page_content,
                    "source": doc.metadata.get("source", "unknown"),
                    "filename": doc.metadata.get("filename", "unknown"),
                }
            )
        return results

    def _expand_queries(self, request: SearchRequest) -> list[str]:
        queries = [request.query]
        if not (request.use_multi_query or request.use_hyde):
            return queries

        if self.enhancer_factory is None:
            raise ValueError("Query enhancement requested but no enhancer factory configured.")

        enhancer = self.enhancer_factory()
        if request.use_hyde:
            hypothetical = enhancer.generate_hyde(request.query)
            if hypothetical not in queries:
                queries.append(hypothetical)
        if request.use_multi_query:
            for query in enhancer.generate_multi_query(request.query, num_queries=3):
                if query not in queries:
                    queries.append(query)
        return queries

    def search(self, request: SearchRequest) -> SearchResponse:
        rewrite_mode = self._build_rewrite_mode(request)
        retrieval_mode = self._build_retrieval_mode(request)
        total_docs = self.search_backend.get_collection_stats().get("count", 0)

        if rewrite_mode == "none":
            docs, results = self.search_backend.get_relevant_documents(
                request.query,
                top_k=request.top_k,
                use_hybrid=request.use_hybrid,
                use_reranker=request.use_reranker,
            )
            return SearchResponse(
                query=request.query,
                total_docs=total_docs,
                results=results,
                retrieval_mode=retrieval_mode,
                rewrite_mode=rewrite_mode,
                reranked=request.use_reranker,
                documents=docs,
            )

        all_docs = []
        seen = set()
        for query in self._expand_queries(request):
            docs, _ = self.search_backend.get_relevant_documents(
                query,
                top_k=request.top_k,
                use_hybrid=request.use_hybrid,
                use_reranker=request.use_reranker,
            )
            for doc in docs:
                dedupe_key = (
                    doc.metadata.get("source", ""),
                    doc.page_content[:80],
                )
                if dedupe_key in seen:
                    continue
                seen.add(dedupe_key)
                all_docs.append(doc)

        docs = all_docs[: request.top_k]
        return SearchResponse(
            query=request.query,
            total_docs=total_docs,
            results=self._build_results(docs),
            retrieval_mode=retrieval_mode,
            rewrite_mode=rewrite_mode,
            reranked=request.use_reranker,
            documents=docs,
        )

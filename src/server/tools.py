from src.retrieval import SearchRequest


class ServerTools:
    def __init__(self, indexing_service, retrieval_service) -> None:
        self.indexing_service = indexing_service
        self.retrieval_service = retrieval_service

    def search_knowledge(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid: bool = True,
        use_reranker: bool = False,
        use_multi_query: bool = False,
        use_hyde: bool = False,
    ) -> dict:
        response = self.retrieval_service.search(
            SearchRequest(
                query=query,
                top_k=top_k,
                use_hybrid=use_hybrid,
                use_reranker=use_reranker,
                use_multi_query=use_multi_query,
                use_hyde=use_hyde,
            )
        )
        return {
            "status": "success",
            "query": response.query,
            "total_docs": response.total_docs,
            "results": response.results,
            "retrieval_mode": response.retrieval_mode,
            "rewrite_mode": response.rewrite_mode,
            "reranked": response.reranked,
        }

    def build_index(self, use_markdown_headers: bool = True) -> dict:
        return self.indexing_service.build_full_index(
            directory=None,
            use_markdown_headers=use_markdown_headers,
        )

    def incremental_index(
        self,
        directory: str | None = None,
        extensions: list[str] | None = None,
    ) -> dict:
        return self.indexing_service.update_incremental(
            directory=directory,
            extensions=extensions,
        )

    def index_status(self) -> dict:
        return self.indexing_service.get_index_status()

    def get_stats(self) -> dict:
        return self.indexing_service.get_stats()

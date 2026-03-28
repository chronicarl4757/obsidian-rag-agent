from src.splitters import MarkdownHeaderSplitter


class RAGSearchBackend:
    def __init__(self, rag_engine) -> None:
        self.rag_engine = rag_engine

    def _get_document_store(self):
        return getattr(self.rag_engine, "document_store", None)

    def _get_search_runtime(self):
        return getattr(self.rag_engine, "search_runtime", None)

    def get_collection_stats(self) -> dict:
        document_store = self._get_document_store()
        if document_store is not None:
            return document_store.get_collection_stats()
        return self.rag_engine.get_collection_stats()

    def _build_results(self, documents) -> list[dict]:
        results = []
        for index, doc in enumerate(documents):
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

    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid: bool | None = None,
        use_reranker: bool | None = None,
    ):
        search_runtime = self._get_search_runtime()
        if search_runtime is None:
            return self.rag_engine.get_relevant_documents(
                query,
                top_k=top_k,
                use_hybrid=use_hybrid,
                use_reranker=use_reranker,
            )

        documents = search_runtime.retrieve_documents(
            query=query,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )
        return documents[:top_k], self._build_results(documents[:top_k])


class RAGVectorBackend:
    def __init__(self, rag_engine) -> None:
        self.rag_engine = rag_engine

    def _get_document_store(self):
        return getattr(self.rag_engine, "document_store", None)

    def create_vectorstore(self, documents, use_markdown_headers: bool = True):
        document_store = self._get_document_store()
        if document_store is None:
            return self.rag_engine.create_vectorstore(
                documents,
                use_markdown_headers=use_markdown_headers,
            )

        docs = list(documents)
        if use_markdown_headers:
            splitter = MarkdownHeaderSplitter(
                chunk_size=self.rag_engine.config.get("child_chunk_size", 500),
                chunk_overlap=50,
            )
            docs = splitter.split_documents(docs)
        return document_store.create_from_documents(docs)

    def delete_by_source(self, source: str) -> int:
        document_store = self._get_document_store()
        if document_store is not None:
            return document_store.delete_by_source(source)
        return self.rag_engine.delete_by_source(source)

    def ensure_loaded(self) -> None:
        document_store = self._get_document_store()
        if document_store is None:
            if getattr(self.rag_engine, "vectorstore", None) is None:
                self.rag_engine.load_vectorstore()
            return

        if hasattr(document_store, "ensure_loaded"):
            document_store.ensure_loaded()
            return

        if getattr(document_store, "vectorstore", None) is None:
            document_store.load_vectorstore()

    def add_documents(self, documents) -> None:
        self.ensure_loaded()
        document_store = self._get_document_store()
        if document_store is not None:
            if hasattr(document_store, "add_documents"):
                document_store.add_documents(documents)
            else:
                document_store.vectorstore.add_documents(documents)
            return
        self.rag_engine.vectorstore.add_documents(documents)

    def add_to_documents_cache(self, documents) -> None:
        document_store = self._get_document_store()
        if document_store is not None:
            document_store.add_to_documents_cache(documents)
            return
        self.rag_engine.add_to_documents_cache(documents)

    def get_collection_stats(self) -> dict:
        document_store = self._get_document_store()
        if document_store is not None:
            return document_store.get_collection_stats()
        return self.rag_engine.get_collection_stats()

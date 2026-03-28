from typing import Callable

from langchain_chroma import Chroma


def _default_embedding_factory():
    from src.embeddings import get_embedding_function

    return get_embedding_function()


class ChromaDocumentStore:
    def __init__(
        self,
        persist_directory: str,
        embedding_factory: Callable[[], object] | None = None,
    ) -> None:
        self.persist_directory = persist_directory
        self.embedding_factory = embedding_factory or _default_embedding_factory
        self._embedding_function = None
        self.vectorstore = None
        self.documents_cache = []

    def get_embedding_function(self):
        if self._embedding_function is None:
            self._embedding_function = self.embedding_factory()
        return self._embedding_function

    def create_from_documents(self, documents):
        self.documents_cache = list(documents)
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.get_embedding_function(),
            persist_directory=self.persist_directory,
        )
        return self.vectorstore

    def load_vectorstore(self):
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.get_embedding_function(),
        )
        return self.vectorstore

    def ensure_loaded(self):
        if self.vectorstore is None:
            self.load_vectorstore()
        return self.vectorstore

    def as_retriever(self, **kwargs):
        return self.ensure_loaded().as_retriever(**kwargs)

    def similarity_search_with_score(self, query: str, k: int):
        return self.ensure_loaded().similarity_search_with_score(query, k=k)

    def delete_by_source(self, source: str) -> int:
        result = self.ensure_loaded().get(where={"source": source}, include=["documents"])
        ids_to_delete = result.get("ids", [])
        if ids_to_delete:
            self.vectorstore.delete(ids=ids_to_delete)
            self.documents_cache = [
                doc for doc in self.documents_cache if doc.metadata.get("source") != source
            ]
        return len(ids_to_delete)

    def add_documents(self, documents) -> None:
        self.ensure_loaded().add_documents(documents)

    def add_to_documents_cache(self, documents) -> None:
        self.documents_cache.extend(documents)

    def get_collection_stats(self) -> dict:
        try:
            count = self.ensure_loaded()._collection.count()
        except Exception:
            return {"status": "no_data", "count": 0}

        return {
            "status": "ok",
            "count": count,
            "persist_directory": self.persist_directory,
        }

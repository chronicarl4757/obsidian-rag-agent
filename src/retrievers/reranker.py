from typing import List, Optional
from langchain_core.documents import Document


class ReRanker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 4,
    ) -> List[Document]:
        if len(documents) <= top_k:
            return documents

        model = self._load_model()

        pairs = [(query, doc.page_content) for doc in documents]
        scores = model.predict(pairs)

        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return [doc for doc, score in scored_docs[:top_k]]

    def rerank_with_scores(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 4,
    ) -> List[tuple]:
        if len(documents) <= top_k:
            return [(doc, 1.0) for doc in documents]

        model = self._load_model()

        pairs = [(query, doc.page_content) for doc in documents]
        scores = model.predict(pairs)

        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return scored_docs[:top_k]

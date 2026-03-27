from typing import List, Optional
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever


class HybridRetriever:
    def __init__(
        self,
        vectorstore,
        documents: List[Document],
        vector_weight: float = 0.6,
        bm25_weight: float = 0.4,
        top_k: int = 10,
    ):
        self.vectorstore = vectorstore
        self.documents = documents
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.top_k = top_k
        self._ensemble_retriever = None

    def _build_bm25_retriever(self) -> BM25Retriever:
        return BM25Retriever.from_documents(
            self.documents,
            k=self.top_k,
        )

    def get_retriever(self) -> EnsembleRetriever:
        if self._ensemble_retriever is None:
            vector_retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": self.top_k}
            )
            bm25_retriever = self._build_bm25_retriever()

            self._ensemble_retriever = EnsembleRetriever(
                retrievers=[vector_retriever, bm25_retriever],
                weights=[self.vector_weight, self.bm25_weight],
            )

        return self._ensemble_retriever

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Document]:
        retriever = self.get_retriever()
        docs = retriever.invoke(query)
        return docs[: (top_k or self.top_k)]

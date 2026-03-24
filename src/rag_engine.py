from typing import List, Optional, Tuple
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_core.retrievers import BaseRetriever
from src.embeddings import get_embedding_function
from src.config import CHROMA_PERSIST_DIRECTORY
import os


class RAGEngine:
    def __init__(self, persist_directory: Optional[str] = None):
        self.persist_directory = persist_directory or CHROMA_PERSIST_DIRECTORY
        self.embedding_function = get_embedding_function()
        self.vectorstore = None
        self.retriever = None

    def create_vectorstore(self, documents: List[Document]) -> Chroma:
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

    def get_retriever(
        self,
        search_type: str = "mmr",
        top_k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
    ):
        if self.vectorstore is None:
            self.load_vectorstore()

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

    def get_relevant_documents(
        self, query: str, top_k: int = 4
    ) -> Tuple[List[Document], List[dict]]:
        if self.vectorstore is None:
            self.load_vectorstore()

        docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=top_k)

        results = []
        for i, (doc, score) in enumerate(docs_with_scores):
            results.append(
                {
                    "rank": i + 1,
                    "score": float(score),
                    "content": doc.page_content[:200] + "..."
                    if len(doc.page_content) > 200
                    else doc.page_content,
                    "source": doc.metadata.get("source", "unknown"),
                    "filename": doc.metadata.get("filename", "unknown"),
                }
            )

        return [doc for doc, _ in docs_with_scores], results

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

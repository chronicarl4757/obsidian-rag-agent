from typing import List, Protocol

from openai import OpenAI

from src.services.query_enhancement import QueryEnhancementService


class RetrievalBackend(Protocol):
    def get_relevant_documents(
        self,
        query: str,
        top_k: int = 4,
        use_hybrid=None,
        use_reranker=None,
    ):
        ...


class QueryEnhancer(QueryEnhancementService):
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.moonshot.cn/v1",
        model: str = "k2.5",
    ):
        client = OpenAI(api_key=api_key, base_url=base_url)
        super().__init__(client=client, model=model)


def multi_query_retrieve(
    backend: RetrievalBackend,
    query: str,
    enhancer: QueryEnhancer,
    top_k: int = 4,
    num_queries: int = 3,
) -> List:
    queries = enhancer.generate_multi_query(query, num_queries)

    all_docs = []
    seen_sources = set()

    for q in queries:
        docs, _ = backend.get_relevant_documents(q, top_k=top_k)
        for doc in docs:
            source = doc.metadata.get("source", "")
            if source not in seen_sources:
                seen_sources.add(source)
                all_docs.append(doc)

    return all_docs[:top_k]


def hyde_retrieve(
    backend: RetrievalBackend,
    query: str,
    enhancer: QueryEnhancer,
    top_k: int = 4,
) -> List:
    hypothetical_answer = enhancer.generate_hyde(query)

    docs, _ = backend.get_relevant_documents(hypothetical_answer, top_k=top_k)
    return docs

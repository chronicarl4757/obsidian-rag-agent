from typing import List, Optional
from openai import OpenAI


class QueryEnhancer:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.moonshot.cn/v1",
        model: str = "k2.5",
    ):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def generate_multi_query(
        self,
        original_query: str,
        num_queries: int = 3,
    ) -> List[str]:
        prompt = f"""你是一个AI助手。请生成{num_queries}个与以下查询相关的不同表述：

原始查询：{original_query}

要求：
1. 表述不同但意图相同
2. 从不同角度表达
3. 每行一个查询，不要编号

查询："""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200,
                temperature=0.3,
            )

            queries_text = response.choices[0].message.content.strip()
            generated_queries = [
                q.strip() for q in queries_text.split("\n") if q.strip()
            ]
            generated_queries = generated_queries[:num_queries]

            return [original_query] + generated_queries
        except Exception as e:
            print(f"Multi-query generation failed: {e}")
            return [original_query]

    def generate_hyde(
        self,
        query: str,
    ) -> str:
        prompt = f"""请回答以下问题（即使不确定也要给出合理、详细的答案）：

问题：{query}

答案："""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.7,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"HyDE generation failed: {e}")
            return query


def multi_query_retrieve(
    rag_engine,
    query: str,
    enhancer: QueryEnhancer,
    top_k: int = 4,
    num_queries: int = 3,
) -> List:
    queries = enhancer.generate_multi_query(query, num_queries)

    all_docs = []
    seen_sources = set()

    for q in queries:
        docs, _ = rag_engine.get_relevant_documents(q, top_k=top_k)
        for doc in docs:
            source = doc.metadata.get("source", "")
            if source not in seen_sources:
                seen_sources.add(source)
                all_docs.append(doc)

    return all_docs[:top_k]


def hyde_retrieve(
    rag_engine,
    query: str,
    enhancer: QueryEnhancer,
    top_k: int = 4,
) -> List:
    hypothetical_answer = enhancer.generate_hyde(query)

    docs, _ = rag_engine.search(hypothetical_answer, top_k=top_k)
    return docs

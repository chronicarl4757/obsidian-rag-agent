from openai import OpenAI


class QueryEnhancementService:
    def __init__(self, client, model: str = "k2.5") -> None:
        self.client = client
        self.model = model

    def generate_multi_query(
        self,
        original_query: str,
        num_queries: int = 3,
    ) -> list[str]:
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
            generated_queries = [q.strip() for q in queries_text.split("\n") if q.strip()]
            return [original_query] + generated_queries[:num_queries]
        except Exception:
            return [original_query]

    def generate_hyde(self, query: str) -> str:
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
        except Exception:
            return query


def build_query_enhancement_service(
    api_key: str,
    base_url: str,
    model: str = "k2.5",
) -> QueryEnhancementService:
    client = OpenAI(api_key=api_key, base_url=base_url)
    return QueryEnhancementService(client=client, model=model)

from typing import List, Dict, Any, Optional
import os
from pathlib import Path
from openai import OpenAI

from src.config import CHROMA_PERSIST_DIRECTORY, KIMI_API_KEY, KIMI_BASE_URL
from src.config import OBSIDIAN_VAULT_PATH
from src.rag_engine import RAGEngine
from src.retrieval import RetrievalService, SearchRequest
from src.indexing import IndexingService
from src.server import ApplicationContainer


class RAGEvaluator:
    def __init__(
        self,
        kimi_api_key: Optional[str] = None,
        kimi_base_url: Optional[str] = None,
        client=None,
        indexing_service: Optional[IndexingService] = None,
        retrieval_service: Optional[RetrievalService] = None,
    ):
        self.kimi_api_key = kimi_api_key or KIMI_API_KEY
        self.kimi_base_url = kimi_base_url or KIMI_BASE_URL
        self.client = client or OpenAI(
            api_key=self.kimi_api_key,
            base_url=self.kimi_base_url,
        )

        rag_engine = None
        if indexing_service is None or retrieval_service is None:
            rag_engine = RAGEngine()
            container = ApplicationContainer.build_default(
                rag_engine=rag_engine,
                vault_root=OBSIDIAN_VAULT_PATH,
                retriever_config=rag_engine.config,
                kimi_api_key=self.kimi_api_key,
                kimi_base_url=self.kimi_base_url,
            )
            self.indexing_service = container.get_indexing_service()
            self.retrieval_service = container.get_retrieval_service()
        else:
            self.indexing_service = indexing_service
            self.retrieval_service = retrieval_service

    def build_index(self, vault_path: Optional[str] = None):
        result = self.indexing_service.build_full_index(vault_path, use_markdown_headers=True)
        return result.get("total_chunks", 0)

    def calculate_precision_at_k(
        self, retrieved_docs: List[str], relevant_docs: List[str], k: int = 4
    ) -> float:
        retrieved_at_k = retrieved_docs[:k]
        relevant_retrieved = len(set(retrieved_at_k) & set(relevant_docs))
        return relevant_retrieved / k if k > 0 else 0.0

    def calculate_recall_at_k(
        self, retrieved_docs: List[str], relevant_docs: List[str], k: int = 4
    ) -> float:
        retrieved_at_k = retrieved_docs[:k]
        relevant_retrieved = len(set(retrieved_at_k) & set(relevant_docs))
        return (
            relevant_retrieved / len(relevant_docs) if len(relevant_docs) > 0 else 0.0
        )

    def calculate_mrr(
        self, retrieved_docs: List[str], relevant_docs: List[str]
    ) -> float:
        for i, doc in enumerate(retrieved_docs):
            if doc in relevant_docs:
                return 1.0 / (i + 1)
        return 0.0

    def calculate_answer_relevance(self, question: str, answer: str) -> float:
        prompt = f"""请评估以下问答对中答案与问题的相关程度，评分 1-5：
问题：{question}
答案：{answer}

评分标准：
1分：答案与问题完全不相关
2分：答案与问题部分相关但不准确
3分：答案与问题基本相关
4分：答案与问题高度相关
5分：答案与问题完全相关且准确

请只输出一个数字（1-5）："""

        try:
            response = self.client.chat.completions.create(
                model="k2.5",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=10,
                temperature=0,
            )
            score_text = response.choices[0].message.content.strip()
            return float(score_text)
        except Exception as e:
            print(f"Error calculating answer relevance: {e}")
            return 3.0

    def calculate_context_utilization(
        self, retrieved_docs: List[str], used_sources: List[str]
    ) -> float:
        if not retrieved_docs:
            return 0.0
        used_set = set(used_sources)
        retrieved_set = set(retrieved_docs)
        utilized = len(used_set & retrieved_set)
        return utilized / len(retrieved_docs) if retrieved_docs else 0.0

    def evaluate_single(
        self, question: str, ground_truth_docs: List[str], top_k: int = 4
    ) -> Dict[str, Any]:
        response = self.retrieval_service.search(
            SearchRequest(
                query=question,
                top_k=top_k,
            )
        )
        retrieved_docs = response.documents
        search_results = response.results

        retrieved_sources = [
            doc.metadata.get("source", "unknown") for doc in retrieved_docs
        ]

        precision = self.calculate_precision_at_k(
            retrieved_sources, ground_truth_docs, k=top_k
        )
        recall = self.calculate_recall_at_k(
            retrieved_sources, ground_truth_docs, k=top_k
        )
        mrr = self.calculate_mrr(retrieved_sources, ground_truth_docs)

        answer = self.generate_answer(question, retrieved_docs)
        answer_relevance = self.calculate_answer_relevance(question, answer)

        used_sources = self.extract_sources_from_answer(answer)
        context_util = self.calculate_context_utilization(
            retrieved_sources, used_sources
        )

        return {
            "question": question,
            "retrieved_sources": retrieved_sources,
            "ground_truth": ground_truth_docs,
            "metrics": {
                "precision_at_k": round(precision, 3),
                "recall_at_k": round(recall, 3),
                "mrr": round(mrr, 3),
                "answer_relevance": round(answer_relevance, 3),
                "context_utilization": round(context_util, 3),
            },
            "answer": answer,
            "search_results": search_results,
        }

    def generate_answer(self, question: str, retrieved_docs: List[Any]) -> str:
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])

        prompt = f"""基于以下上下文信息回答问题。如果上下文中没有相关信息，请说明无法回答。

上下文：
{context}

问题：{question}

回答："""

        try:
            response = self.client.chat.completions.create(
                model="k2.5",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.7,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error generating answer: {e}")
            return "生成答案时出错"

    def extract_sources_from_answer(self, answer: str) -> List[str]:
        import re

        pattern = r"\[([^\]]+\.md)\]|\`([^\`]+\.md)\`"
        matches = re.findall(pattern, answer)
        sources = []
        for match in matches:
            source = match[0] or match[1]
            sources.append(source)
        return sources

    def run_evaluation(self, test_cases: List[Dict[str, Any]]) -> Dict[str, Any]:
        results = []
        total_metrics = {
            "precision_at_k": 0,
            "recall_at_k": 0,
            "mrr": 0,
            "answer_relevance": 0,
            "context_utilization": 0,
        }

        for case in test_cases:
            result = self.evaluate_single(
                question=case["question"],
                ground_truth_docs=case.get("ground_truth_docs", []),
                top_k=case.get("top_k", 4),
            )
            results.append(result)

            for key in total_metrics:
                total_metrics[key] += result["metrics"][key]

        num_cases = len(test_cases)
        avg_metrics = {k: round(v / num_cases, 3) for k, v in total_metrics.items()}

        return {
            "num_cases": num_cases,
            "average_metrics": avg_metrics,
            "detailed_results": results,
        }

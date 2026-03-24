import sys
import os
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluator import RAGEvaluator


def run_evaluation():
    print("开始评估测试...")

    evaluator = RAGEvaluator()

    print("构建知识库索引...")
    doc_count = evaluator.build_index()
    print(f"索引构建完成，包含 {doc_count} 个 chunks")

    test_cases = [
        {"question": "MCP 协议是什么？", "ground_truth_docs": [], "top_k": 4},
        {"question": "RAG 如何实现？", "ground_truth_docs": [], "top_k": 4},
        {
            "question": "LangChain 的核心组件有哪些？",
            "ground_truth_docs": [],
            "top_k": 4,
        },
    ]

    print("\n运行评估...")
    results = evaluator.run_evaluation(test_cases)

    print(f"\n{'=' * 50}")
    print(f"评估完成，共 {results['num_cases']} 个测试用例")
    print("\n平均指标:")
    for metric, value in results["average_metrics"].items():
        print(f"  {metric}: {value}")

    print("\n详细结果:")
    for i, result in enumerate(results["detailed_results"]):
        print(f"\n  测试 {i + 1}: {result['question']}")
        print(f"    Precision@K: {result['metrics']['precision_at_k']}")
        print(f"    Recall@K: {result['metrics']['recall_at_k']}")
        print(f"    MRR: {result['metrics']['mrr']}")
        print(f"    答案相关性: {result['metrics']['answer_relevance']}")
        print(f"    上下文利用率: {result['metrics']['context_utilization']}")

    return results


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run_evaluation()

from mcp.server.fastmcp import FastMCP
from pathlib import Path
from typing import Optional
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_engine import RAGEngine
from src.obsidian_loader import get_note_list, load_obsidian_notes, split_documents
from src.config import KIMI_API_KEY, OBSIDIAN_VAULT_PATH, CHROMA_PERSIST_DIRECTORY

mcp = FastMCP("Obsidian-RAG-Agent")

rag_engine = RAGEngine()


def initialize_rag():
    global rag_engine
    try:
        rag_engine.load_vectorstore()
    except:
        docs = load_obsidian_notes()
        if docs:
            split_docs = split_documents(docs)
            rag_engine.create_vectorstore(split_docs)
            return len(split_docs)
    return rag_engine.get_collection_stats().get("count", 0)


@mcp.tool()
def list_notes() -> dict:
    """列出 Obsidian 笔记库中的所有笔记"""
    try:
        notes = get_note_list()
        return {
            "status": "success",
            "count": len(notes),
            "notes": notes[:20],
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def read_note(filename: str) -> dict:
    """读取指定笔记的内容"""
    try:
        vault_path = Path(OBSIDIAN_VAULT_PATH)
        note_path = vault_path / filename

        if not note_path.exists():
            for md_file in vault_path.rglob("*.md"):
                if (
                    md_file.name == filename
                    or str(md_file.relative_to(vault_path)) == filename
                ):
                    note_path = md_file
                    break

        if not note_path.exists():
            return {"status": "error", "message": f"文件不存在: {filename}"}

        with open(note_path, "r", encoding="utf-8") as f:
            content = f.read()

        return {
            "status": "success",
            "filename": note_path.name,
            "path": str(note_path.relative_to(vault_path)),
            "content": content,
            "size": len(content),
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def search_knowledge(
    query: str,
    top_k: int = 4,
    use_hybrid: bool = True,
    use_reranker: bool = False,
    use_multi_query: bool = False,
    use_hyde: bool = False,
) -> dict:
    """使用 RAG 检索知识库中的相关内容

    参数:
    - query: 查询文本
    - top_k: 返回结果数量
    - use_hybrid: 是否使用混合检索 (BM25 + Vector)
    - use_reranker: 是否使用重排序
    - use_multi_query: 是否使用多查询扩展
    - use_hyde: 是否使用假设性文档嵌入
    """
    try:
        from src.retrievers import QueryEnhancer, multi_query_retrieve, hyde_retrieve
        from src.config import KIMI_API_KEY, KIMI_BASE_URL

        stats = rag_engine.get_collection_stats()

        if stats.get("count", 0) == 0:
            initialize_rag()

        docs, results = rag_engine.get_relevant_documents(
            query,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )

        retrieval_mode = "hybrid" if use_hybrid else "vector"
        if use_multi_query:
            enhancer = QueryEnhancer(api_key=KIMI_API_KEY, base_url=KIMI_BASE_URL)
            docs = multi_query_retrieve(rag_engine, query, enhancer, top_k=top_k)
            retrieval_mode += "+multi_query"
            results = []
            for i, doc in enumerate(docs):
                results.append(
                    {
                        "rank": i + 1,
                        "score": 1.0,
                        "content": doc.page_content[:200] + "..."
                        if len(doc.page_content) > 200
                        else doc.page_content,
                        "source": doc.metadata.get("source", "unknown"),
                        "filename": doc.metadata.get("filename", "unknown"),
                    }
                )
        elif use_hyde:
            enhancer = QueryEnhancer(api_key=KIMI_API_KEY, base_url=KIMI_BASE_URL)
            docs = hyde_retrieve(rag_engine, query, enhancer, top_k=top_k)
            retrieval_mode += "+hyde"
            results = []
            for i, doc in enumerate(docs):
                results.append(
                    {
                        "rank": i + 1,
                        "score": 1.0,
                        "content": doc.page_content[:200] + "..."
                        if len(doc.page_content) > 200
                        else doc.page_content,
                        "source": doc.metadata.get("source", "unknown"),
                        "filename": doc.metadata.get("filename", "unknown"),
                    }
                )

        return {
            "status": "success",
            "query": query,
            "total_docs": rag_engine.get_collection_stats().get("count", 0),
            "results": results,
            "retrieval_mode": retrieval_mode,
            "reranked": use_reranker,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def build_index(use_markdown_headers: bool = True) -> dict:
    """重建知识库索引

    参数:
    - use_markdown_headers: 是否使用Markdown标题分块
    """
    try:
        docs = load_obsidian_notes()
        if not docs:
            return {"status": "error", "message": "未找到任何笔记文件"}

        split_docs = rag_engine.create_vectorstore(
            docs,
            use_markdown_headers=use_markdown_headers,
        )

        return {
            "status": "success",
            "message": f"索引构建完成",
            "total_documents": len(docs),
            "total_chunks": len(split_docs),
            "markdown_headers_enabled": use_markdown_headers,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def get_stats() -> dict:
    """获取知识库统计信息"""
    try:
        stats = rag_engine.get_collection_stats()
        return {
            "status": "success",
            "stats": stats,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def get_config() -> dict:
    """获取当前检索配置"""
    from src.config import RETRIEVER_CONFIG

    return {
        "status": "success",
        "config": RETRIEVER_CONFIG,
    }


@mcp.tool()
def update_config(
    hybrid_enabled: Optional[bool] = None,
    reranker_enabled: Optional[bool] = None,
    multi_query_enabled: Optional[bool] = None,
    hyde_enabled: Optional[bool] = None,
) -> dict:
    """更新检索配置（运行时不持久化）

    参数:
    - hybrid_enabled: 启用混合检索
    - reranker_enabled: 启用重排序
    - multi_query_enabled: 启用多查询扩展
    - hyde_enabled: 启用HyDE
    """
    from src.config import RETRIEVER_CONFIG

    updates = {}
    if hybrid_enabled is not None:
        RETRIEVER_CONFIG["hybrid_enabled"] = hybrid_enabled
        rag_engine.config["hybrid_enabled"] = hybrid_enabled
        updates["hybrid_enabled"] = hybrid_enabled
    if reranker_enabled is not None:
        RETRIEVER_CONFIG["reranker_enabled"] = reranker_enabled
        rag_engine.config["reranker_enabled"] = reranker_enabled
        updates["reranker_enabled"] = reranker_enabled
    if multi_query_enabled is not None:
        RETRIEVER_CONFIG["multi_query_enabled"] = multi_query_enabled
        updates["multi_query_enabled"] = multi_query_enabled
    if hyde_enabled is not None:
        RETRIEVER_CONFIG["hyde_enabled"] = hyde_enabled
        updates["hyde_enabled"] = hyde_enabled

    return {
        "status": "success",
        "message": "配置已更新（仅当前会话有效）",
        "updates": updates,
        "current_config": RETRIEVER_CONFIG,
    }


if __name__ == "__main__":
    initialize_rag()
    mcp.run(transport="stdio")

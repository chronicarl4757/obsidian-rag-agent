from mcp.server.fastmcp import FastMCP
from pathlib import Path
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
def search_knowledge(query: str, top_k: int = 4) -> dict:
    """使用 RAG 检索知识库中的相关内容"""
    try:
        stats = rag_engine.get_collection_stats()

        if stats.get("count", 0) == 0:
            initialize_rag()

        docs, results = rag_engine.get_relevant_documents(query, top_k=top_k)

        return {
            "status": "success",
            "query": query,
            "total_docs": rag_engine.get_collection_stats().get("count", 0),
            "results": results,
            "answer": None,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def build_index() -> dict:
    """重建知识库索引"""
    try:
        docs = load_obsidian_notes()
        if not docs:
            return {"status": "error", "message": "未找到任何笔记文件"}

        split_docs = split_documents(docs)
        rag_engine.create_vectorstore(split_docs)

        return {
            "status": "success",
            "message": f"索引构建完成",
            "total_documents": len(docs),
            "total_chunks": len(split_docs),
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


if __name__ == "__main__":
    initialize_rag()
    mcp.run(transport="stdio")

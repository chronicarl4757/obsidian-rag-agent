from mcp.server.fastmcp import FastMCP
from pathlib import Path
from typing import Optional, List
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_engine import RAGEngine
from src.obsidian_loader import get_note_list, load_obsidian_notes, split_documents
from src.ebook_loader import (
    load_ebook,
    load_ebooks_from_directory,
    get_ebook_list,
    compute_file_hash,
)
from src.incremental import IncrementalIndexManager, incremental_update_documents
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


index_manager = None


def get_index_manager():
    global index_manager
    if index_manager is None:
        index_manager = IncrementalIndexManager(CHROMA_PERSIST_DIRECTORY)
    return index_manager


@mcp.tool()
def scan_books_directory(directory: Optional[str] = None) -> dict:
    """扫描书籍目录，列出所有电子书文件及其状态

    参数:
    - directory: 书籍目录路径，默认为{OBSIDIAN_VAULT_PATH}/books}"""
    try:
        books_dir = directory or str(Path(OBSIDIAN_VAULT_PATH) / "books")
        if not os.path.exists(books_dir):
            return {"status": "error", "message": f"目录不存在: {books_dir}"}

        ebooks = get_ebook_list(books_dir)
        manager = get_index_manager()

        for ebook in ebooks:
            file_path = ebook["full_path"]
            needs_indexing, status = manager.file_needs_indexing(file_path)
            ebook["index_status"] = status

        return {
            "status": "success",
            "directory": books_dir,
            "total_ebooks": len(ebooks),
            "ebooks": ebooks,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def incremental_index(
    directory: Optional[str] = None, extensions: Optional[List[str]] = None
) -> dict:
    """增量索引目录中的新增/修改文件

    参数:
    - directory: 要索引的目录路径，默认为OBSIDIAN_VAULT_PATH
    - extensions: 文件扩展名列表，默认为 [".md", ".epub", ".mobi"]"""
    try:
        target_dir = directory or OBSIDIAN_VAULT_PATH
        exts = extensions or [".md", ".epub", ".mobi"]

        manager = get_index_manager()
        changes = manager.scan_directory_for_changes(target_dir, exts)

        files_to_index = changes["new"] + changes["modified"]
        if not files_to_index:
            return {
                "status": "success",
                "message": "没有需要索引的文件",
                "changes": changes,
            }

        total_chunks = 0
        indexed_files = []

        for file_path in files_to_index:
            ext = Path(file_path).suffix.lower()

            if ext == ".md":
                from src.obsidian_loader import load_obsidian_notes

                vault_root = Path(target_dir)
                relative_source = str(Path(file_path).resolve().relative_to(vault_root.resolve()))
                deleted_count = rag_engine.delete_by_source(relative_source)
                docs = [
                    d
                    for d in load_obsidian_notes(str(vault_root))
                    if d.metadata.get("source") == relative_source
                ]
            elif ext in [".epub", ".mobi"]:
                deleted_count = rag_engine.delete_by_source(file_path)
                docs = load_ebook(file_path)
            else:
                continue

            if docs:
                from src.splitters import MarkdownHeaderSplitter

                splitter = MarkdownHeaderSplitter(chunk_size=400, chunk_overlap=50)
                split_docs = splitter.split_documents(docs) if splitter else docs

                if rag_engine.vectorstore is None:
                    rag_engine.load_vectorstore()

                rag_engine.vectorstore.add_documents(split_docs)
                rag_engine.add_to_documents_cache(split_docs)
                manager.mark_file_indexed(file_path, chunk_count=len(split_docs))
                total_chunks += len(split_docs)
                indexed_files.append(file_path)

        return {
            "status": "success",
            "message": f"成功索引 {len(indexed_files)} 个文件，共 {total_chunks} 个chunks",
            "indexed_files": indexed_files,
            "chunks_added": total_chunks,
            "new_files": len(changes["new"]),
            "modified_files": len(changes["modified"]),
            "deleted_files": len(changes["deleted"]),
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def cleanup_index() -> dict:
    """清理已删除文件的向量索引"""
    try:
        manager = get_index_manager()
        indexed_files = manager.get_indexed_files()
        deleted_files = []

        for file_info in indexed_files:
            file_path = file_info.get("source", "")
            if file_path and not os.path.exists(file_path):
                deleted_files.append(file_path)
                manager.remove_file_from_index(file_path)

        return {
            "status": "success",
            "message": f"已清理 {len(deleted_files)} 个已删除文件的索引记录",
            "deleted_files": deleted_files,
            "note": "注意：向量数据库中的向量并未实际删除，如需完全清理请重建索引",
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def index_status() -> dict:
    """获取索引状态和统计信息"""
    try:
        manager = get_index_manager()
        stats = manager.get_stats()
        rag_stats = rag_engine.get_collection_stats()

        return {
            "status": "success",
            "index_state": stats,
            "vectorstore_stats": rag_stats,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def load_ebook_to_index(file_path: str, use_markdown_headers: bool = True) -> dict:
    """将指定的电子书文件加载到索引中

    参数:
    - file_path: 电子书文件路径
    - use_markdown_headers: 是否使用Markdown标题分块"""
    try:
        if not os.path.exists(file_path):
            return {"status": "error", "message": f"文件不存在: {file_path}"}

        ext = Path(file_path).suffix.lower()
        if ext not in [".epub", ".mobi"]:
            return {"status": "error", "message": f"不支持的文件格式: {ext}"}

        docs = load_ebook(file_path)
        if not docs:
            return {"status": "error", "message": "无法从文件中提取内容"}

        if use_markdown_headers:
            from src.splitters import MarkdownHeaderSplitter

            splitter = MarkdownHeaderSplitter(chunk_size=400, chunk_overlap=50)
            docs = splitter.split_documents(docs)

        if rag_engine.vectorstore is None:
            rag_engine.load_vectorstore()

        rag_engine.vectorstore.add_documents(docs)

        manager = get_index_manager()
        manager.mark_file_indexed(file_path, chunk_count=len(docs))

        return {
            "status": "success",
            "message": f"成功索引电子书",
            "file": file_path,
            "chunks_added": len(docs),
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    initialize_rag()
    mcp.run(transport="stdio")

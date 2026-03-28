from mcp.server.fastmcp import FastMCP
from typing import Optional, List
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_engine import RAGEngine
from src.config import (
    KIMI_BASE_URL,
    KIMI_API_KEY,
    OBSIDIAN_VAULT_PATH,
    RETRIEVER_CONFIG,
)
from src.server import ApplicationContainer

mcp = FastMCP("Obsidian-RAG-Agent")

rag_engine = RAGEngine()
app_container = None


def get_app():
    global app_container
    if app_container is None or app_container.rag_engine is not rag_engine:
        app_container = ApplicationContainer.build_default(
            rag_engine=rag_engine,
            vault_root=OBSIDIAN_VAULT_PATH,
            retriever_config=RETRIEVER_CONFIG,
            kimi_api_key=KIMI_API_KEY,
            kimi_base_url=KIMI_BASE_URL,
        )
    return app_container


def _call_tool(method_name: str, *args, **kwargs) -> dict:
    try:
        method = getattr(get_app().get_server_tools(), method_name)
        return method(*args, **kwargs)
    except Exception as e:
        return {"status": "error", "message": str(e)}


@mcp.tool()
def list_notes() -> dict:
    """列出 Obsidian 笔记库中的所有笔记"""
    return _call_tool("list_notes")


@mcp.tool()
def read_note(filename: str) -> dict:
    """读取指定笔记的内容"""
    return _call_tool("read_note", filename)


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
    return _call_tool(
        "search_knowledge",
        query=query,
        top_k=top_k,
        use_hybrid=use_hybrid,
        use_reranker=use_reranker,
        use_multi_query=use_multi_query,
        use_hyde=use_hyde,
    )


@mcp.tool()
def build_index(use_markdown_headers: bool = True) -> dict:
    """重建知识库索引

    参数:
    - use_markdown_headers: 是否使用Markdown标题分块
    """
    return _call_tool(
        "build_index",
        use_markdown_headers=use_markdown_headers,
    )


@mcp.tool()
def get_stats() -> dict:
    """获取知识库统计信息"""
    return _call_tool("get_stats")


@mcp.tool()
def get_config() -> dict:
    """获取当前检索配置"""
    return _call_tool("get_config")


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
    updates = {
        key: value
        for key, value in {
            "hybrid_enabled": hybrid_enabled,
            "reranker_enabled": reranker_enabled,
            "multi_query_enabled": multi_query_enabled,
            "hyde_enabled": hyde_enabled,
        }.items()
        if value is not None
    }
    return _call_tool("update_config", **updates)

@mcp.tool()
def scan_books_directory(directory: Optional[str] = None) -> dict:
    """扫描书籍目录，列出所有电子书文件及其状态

    参数:
    - directory: 书籍目录路径，默认为{OBSIDIAN_VAULT_PATH}/books}"""
    return _call_tool("scan_books_directory", directory=directory)


@mcp.tool()
def incremental_index(
    directory: Optional[str] = None, extensions: Optional[List[str]] = None
) -> dict:
    """增量索引目录中的新增/修改文件

    参数:
    - directory: 要索引的目录路径，默认为OBSIDIAN_VAULT_PATH
    - extensions: 文件扩展名列表，默认为 [".md", ".epub", ".mobi"]"""
    return _call_tool(
        "incremental_index",
        directory=directory or OBSIDIAN_VAULT_PATH,
        extensions=extensions,
    )


@mcp.tool()
def cleanup_index() -> dict:
    """清理已删除文件的向量索引"""
    return _call_tool("cleanup_index")


@mcp.tool()
def index_status() -> dict:
    """获取索引状态和统计信息"""
    return _call_tool("index_status")


@mcp.tool()
def load_ebook_to_index(file_path: str, use_markdown_headers: bool = True) -> dict:
    """将指定的电子书文件加载到索引中

    参数:
    - file_path: 电子书文件路径
    - use_markdown_headers: 是否使用Markdown标题分块"""
    return _call_tool(
        "load_ebook_to_index",
        file_path=file_path,
        use_markdown_headers=use_markdown_headers,
    )


if __name__ == "__main__":
    get_app().get_server_tools().ensure_index_ready()
    mcp.run(transport="stdio")

# Obsidian-RAG-Agent

个人知识库 RAG 系统，基于 MCP 协议，为 AI IDE 提供本地笔记检索能力。

## 快速理解

**这个项目做什么：** 将 Obsidian 笔记库转化为可检索的知识库，通过 MCP 协议暴露给 AI IDE（Windsurf/Cursor）。

**核心流程：**
```
Obsidian Vault (.md) / Books (.epub/.mobi)
    → Source Loader / Splitter
    → IndexingService
    → ChromaDocumentStore / SearchRuntime
    → RetrievalService
    → ServerTools / MCP Server
    → AI IDE
```

## 架构

```
src/
├── backends/           # ChromaDocumentStore / SearchRuntime / RAG backend adapters
├── config/             # Settings + 兼容配置导出
├── indexing/           # IndexingService
├── retrieval/          # RetrievalService + SearchRequest/SearchResponse
├── server/             # ApplicationContainer + ServerTools
├── services/           # SourceService / ConfigService / QueryEnhancementService
├── sources/            # Markdown source loader
├── ebook_loader.py     # 电子书兼容入口
├── incremental.py      # 增量索引状态管理
├── mcp_server.py       # MCP工具入口（薄适配层）
├── evaluator.py        # RAG评估指标
├── obsidian_loader.py  # Markdown 兼容入口
├── rag_engine.py       # 兼容 facade
├── retrievers/         # 遗留兼容层与底层检索实现
└── splitters/
    └── markdown_splitter.py # MarkdownHeaderSplitter
```

## 当前主路径

```text
ApplicationContainer
  -> ServerTools
  -> IndexingService / RetrievalService / SourceService / ConfigService
  -> ChromaDocumentStore / SearchRuntime / RAGSearchBackend / RAGVectorBackend
```

说明：

- `mcp_server.py` 负责 tool 暴露、容器缓存和统一错误包装。
- `rag_engine.py` 仍可直接用，但主要是 facade，底层委托给 backend/runtime。
- `retrievers/query_enhance.py` 保留兼容 API，运行时真正的 query enhancement 在 `src/services/query_enhancement.py`。

## 关键类

### RAGEngine (`src/rag_engine.py`)

```python
from src.rag_engine import RAGEngine
from src.config import RETRIEVER_CONFIG

engine = RAGEngine(config=RETRIEVER_CONFIG)

# 创建索引
engine.create_vectorstore(documents, use_markdown_headers=True)

# 检索
docs, results = engine.get_relevant_documents(
    query="查询内容",
    top_k=4,
    use_hybrid=True,      # BM25+Vector
    use_reranker=False,    # Cross-Encoder
)
```

注意：`RAGEngine` 现在更适合作为兼容入口；新的业务代码优先走 `IndexingService` / `RetrievalService`。

### RetrievalService (`src/retrieval/`)

```python
from src.retrieval import RetrievalService, SearchRequest

service = RetrievalService(rag_engine=engine)
response = service.search(
    SearchRequest(
        query="查询内容",
        top_k=4,
        use_hybrid=True,
        use_reranker=False,
        use_multi_query=False,
        use_hyde=False,
    )
)
```

### IndexingService (`src/indexing/`)

```python
from src.indexing import IndexingService

service = IndexingService(
    rag_engine=engine,
    index_manager=manager,
    note_loader=load_obsidian_notes,
    ebook_loader=load_ebook,
)

service.build_full_index()
service.update_incremental(directory="~/notes")
service.cleanup_index()
```

### MarkdownHeaderSplitter (`src/splitters/`)

```python
from src.splitters import MarkdownHeaderSplitter

splitter = MarkdownHeaderSplitter(
    headers_to_split_on=[("#", "H1"), ("##", "H2"), ("###", "H3")],
    chunk_size=500,
)
chunks = splitter.split_documents(documents)
```

### HybridRetriever (`src/retrievers/hybrid.py`)

```python
from src.retrievers import HybridRetriever

retriever = HybridRetriever(
    vectorstore=vectorstore,
    documents=documents,
    vector_weight=0.6,
    bm25_weight=0.4,
)
docs = retriever.retrieve(query, top_k=10)
```

### ReRanker (`src/retrievers/reranker.py`)

```python
from src.retrievers import ReRanker

reranker = ReRanker(model_name="BAAI/bge-reranker-base")
reranked_docs = reranker.rerank(query, documents, top_k=4)
```

### QueryEnhancer (`src/retrievers/query_enhance.py`)

```python
from src.retrievers import QueryEnhancer, multi_query_retrieve, hyde_retrieve

enhancer = QueryEnhancer(api_key=KIMI_API_KEY)

# Multi-Query
queries = enhancer.generate_multi_query("原始查询", num_queries=3)

# HyDE
hypothetical_answer = enhancer.generate_hyde("问题")

# 兼容 helper，接受任意实现了 get_relevant_documents() 的 backend
docs = multi_query_retrieve(engine, query, enhancer, top_k=4)
docs = hyde_retrieve(engine, query, enhancer, top_k=4)
```

### EbookLoader (`src/ebook_loader.py`)

```python
from src.ebook_loader import load_ebook, load_ebooks_from_directory, get_ebook_list

# 加载单本电子书
docs = load_ebook("/path/to/book.epub")

# 从目录加载所有电子书
docs = load_ebooks_from_directory("~/notes/books")

# 列出书籍目录中的电子书
ebooks = get_ebook_list("~/notes/books")
for book in ebooks:
    print(f"{book['filename']}: {book['size']} bytes")
```

### IncrementalIndexManager (`src/incremental.py`)

```python
from src.incremental import IncrementalIndexManager

manager = IncrementalIndexManager("./chroma_db")

# 扫描变更
changes = manager.scan_directory_for_changes(
    directory="~/notes",
    extensions=[".md", ".epub", ".mobi"]
)
# 返回: {"new": [...], "modified": [...], "unchanged": [...], "deleted": [...]}

# 标记文件已索引
manager.mark_file_indexed("/path/to/file.md", chunk_count=10)

# 获取统计
stats = manager.get_stats()
```

## MCP 工具

### search_knowledge

```python
search_knowledge(
    query: str,           # 必填
    top_k: int = 4,
    use_hybrid: bool = True,       # 混合检索
    use_reranker: bool = False,   # 重排序
    use_multi_query: bool = False, # 多查询
    use_hyde: bool = False,        # HyDE
)
```

### build_index

```python
build_index(use_markdown_headers: bool = True)
```

### 增量索引工具

```python
# 扫描书籍目录
scan_books_directory(directory="~/notes/books")

# 增量索引新增/修改文件
incremental_index(directory="~/notes")

# 将指定电子书加载到索引
load_ebook_to_index(file_path="/path/to/book.epub")

# 查看索引状态
index_status()

# 清理已删除文件的记录
cleanup_index()
```

### get_config / update_config

```python
# 查看配置
get_config()

# 运行时修改
update_config(
    hybrid_enabled=True,
    reranker_enabled=False,
    multi_query_enabled=False,
    hyde_enabled=False,
)
```

## 配置

```python
RETRIEVER_CONFIG = {
    "hybrid_enabled": True,           # 启用混合检索
    "hybrid_vector_weight": 0.6,      # 向量权重
    "hybrid_bm25_weight": 0.4,        # BM25权重
    "reranker_enabled": False,        # 启用重排序
    "reranker_model": "BAAI/bge-reranker-base",
    "rerank_top_k": 10,               # 重排序候选数
    "multi_query_enabled": False,     # 启用多查询
    "hyde_enabled": False,            # 启用HyDE
    "use_markdown_headers": True,     # Markdown分块
    "child_chunk_size": 400,          # 子块大小
    "parent_chunk_size": 2000,        # 父块大小
    "default_top_k": 4,
    "default_fetch_k": 20,
    "default_lambda_mult": 0.5,
}
```

## 环境变量

```bash
# 必需
KIMI_API_KEY=your-api-key

# 可选
OBSIDIAN_VAULT_PATH=/path/to/vault
HYBRID_ENABLED=true
RERANKER_ENABLED=false
USE_MARKDOWN_HEADERS=true
```

## 常用命令

```bash
# 安装依赖
uv sync

# 构建索引
uv run python -c "from src.evaluator import RAGEvaluator; e = RAGEvaluator(); e.build_index()"

# 运行MCP Server
uv run python src/mcp_server.py

# 测试导入
uv run python -c "from src.rag_engine import RAGEngine; from src.retrievers import HybridRetriever, ReRanker, QueryEnhancer; print('OK')"
```

## 检索策略选择

| 场景 | 推荐配置 |
|------|----------|
| 通用检索 | `use_hybrid=True` |
| 精确匹配（文件名/专有名词） | `use_hybrid=True, vector_weight=0.4, bm25_weight=0.6` |
| 高精度检索 | `use_hybrid=True, use_reranker=True` |
| 探索性查询 | `use_multi_query=True` |
| 复杂问题 | `use_hyde=True` |

## 注意事项

1. **ReRanker 懒加载**：CrossEncoder 模型仅在首次使用时加载（约1GB）
2. **文档缓存**：BM25 需要 `_documents_cache`，首次索引后保留在内存
3. **QueryEnhancer 需要 API Key**：Multi-Query 和 HyDE 需要 `KIMI_API_KEY`
4. **Markdown 分块**：`use_markdown_headers=True`时按标题切分，保留元数据

## 扩展

### 添加新检索策略

1. 在 `src/retrievers/` 创建新模块
2. 在 `__init__.py` 导出
3. 在 `RAGEngine.get_relevant_documents()` 添加参数
4. 在 `mcp_server.py` 暴露参数

### 添加新分块策略

1. 在 `src/splitters/` 创建新模块
2. 在 `RAGEngine.create_vectorstore()` 添加选择逻辑

## 依赖

```toml
dependencies = [
    "chromadb>=1.5.5",
    "langchain>=1.2.13",
    "langchain-chroma>=1.1.0",
    "langchain-community>=0.4.1",
    "langchain-huggingface>=1.2.1",
    "langchain-text-splitters>=1.1.1",
    "rank-bm25>=0.2.2",        # Hybrid Search
    "sentence-transformers>=5.3.0",  # ReRanker
    "mcp>=1.26.0",
    "openai>=2.29.0",
]
```

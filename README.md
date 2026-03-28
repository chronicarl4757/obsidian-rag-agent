# Obsidian-RAG-Agent

基于 MCP 协议的个人知识库 Agent，利用本地 Obsidian 笔记作为外部存储，构建具备长效记忆的 AI 助手。

## ✨ 功能特性

### 核心功能
- 📚 **笔记加载**: 自动加载 Obsidian 笔记库中的 Markdown 文件
- 📖 **电子书支持**: 支持 EPUB/MOBI 格式电子书加载与索引
- 🔄 **增量索引**: 基于文件哈希的智能增量更新
- 🔍 **RAG 检索**: 基于向量相似度的语义检索
- 🔧 **MCP 协议**: 标准的 MCP Server，支持 Windsurf/Cursor 等 AI IDE
- 📊 **评估指标**: 内置检索准确率、召回率、MRR 等评估功能

### 高级检索功能

| 功能 | 说明 | 预期收益 |
|------|------|----------|
| **Hybrid Search** | BM25 + Vector 混合检索 | 召回+20% |
| **Markdown Chunking** | 按标题层级语义分块 | 精度+10% |
| **Re-ranking** | Cross-Encoder 重排序 | 精度+15% |
| **Multi-Query** | 多查询扩展 | 召回+25% |
| **HyDE** | 假设性文档嵌入 | 召回+18% |

## 🏗️ 技术栈

| 组件 | 技术 |
|------|------|
| LLM | Kimi K2.5 (OpenAI 兼容) |
| Embedding | BAAI/bge-large-zh-v1.5 |
| Re-ranker | BAAI/bge-reranker-base |
| RAG | LangChain + ChromaDB |
| BM25 | rank-bm25 |
| 电子书 | ebooklib + mobi |
| MCP | FastMCP (Python SDK) |
| IDE | Windsurf / Cursor |

## 📁 项目结构

```
obsidian-rag-agent/
├── src/
│   ├── backends/               # 向量库 / 检索 runtime / 兼容 backend
│   ├── config/                 # 配置解析与兼容导出
│   ├── indexing/               # 全量索引 / 增量索引 / 清理 / 电子书导入
│   ├── retrieval/              # SearchRequest / SearchResponse / RetrievalService
│   ├── server/                 # ApplicationContainer / ServerTools
│   ├── services/               # SourceService / ConfigService / QueryEnhancement
│   ├── sources/                # Markdown / 电子书 source loader
│   ├── splitters/              # Markdown Header Chunking
│   ├── ebook_loader.py         # 电子书兼容入口
│   ├── evaluator.py            # 评估模块
│   ├── incremental.py          # 增量索引状态管理
│   ├── mcp_server.py           # MCP Server 入口（薄适配层）
│   ├── obsidian_loader.py      # Markdown 加载兼容入口
│   └── rag_engine.py           # 兼容 facade，底层委托给 backend/runtime
├── tests/
│   ├── unit/                   # service / backend / container 单测
│   ├── integration/            # source / loader 集成测试
│   ├── test_rag.py             # 兼容入口测试
│   ├── test_ebook_loader.py    # 电子书兼容入口测试
│   ├── test_incremental.py     # 增量索引状态测试
│   └── test_books_integration.py
├── docker/
└── .env
```

## 🧭 当前架构

当前主路径已经不是旧的 `mcp_server -> rag_engine -> helper` 单体结构，而是：

```text
MCP Server
  -> ApplicationContainer
  -> ServerTools
  -> IndexingService / RetrievalService / SourceService / ConfigService
  -> Backends (ChromaDocumentStore / SearchRuntime / RAGSearchBackend / RAGVectorBackend)
```

说明：

- `mcp_server.py` 现在主要负责 MCP tool 暴露和错误映射。
- `ApplicationContainer` 负责默认运行时装配。
- `IndexingService` 统一处理全量索引、增量索引、cleanup、电子书导入。
- `RetrievalService` 统一处理 rewrite、retrieve、rerank 和结果格式。
- `rag_engine.py` 仍保留，但更多是兼容 facade，不再是主业务层。

## 🚀 快速开始

### 1. 安装依赖

```bash
cd obsidian-rag-agent
uv sync
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 填入你的 Kimi API Key
```

环境变量说明：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `KIMI_API_KEY` | Kimi API 密钥 | (必填) |
| `OBSIDIAN_VAULT_PATH` | Obsidian 笔记库路径 | `~/notes/OpencodeMemory` |
| `HYBRID_ENABLED` | 启用混合检索 | `true` |
| `RERANKER_ENABLED` | 启用重排序 | `false` |
| `RERANKER_MODEL` | 重排序模型 | `BAAI/bge-reranker-base` |
| `USE_MARKDOWN_HEADERS` | 使用 Markdown 分块 | `true` |

### 3. 构建知识库索引

```bash
# 全量构建索引
uv run python -c "from src.mcp_server import build_index; print(build_index())"

# 增量索引
uv run python -c "from src.mcp_server import incremental_index; print(incremental_index())"
```

### 4. 索引电子书 (可选)

将电子书放入 `~/notes/books/` 目录，然后：

```bash
uv run python -c "
from src.mcp_server import *
# 扫描书籍目录
result = scan_books_directory()
print(result)
# 增量索引
result = incremental_index()
print(result)
"
```

### 4. 运行 MCP Server

```bash
uv run python src/mcp_server.py
```

## 🔧 Windsurf 集成

### 配置 MCP Server

在 `~/.codeium/windsurf/mcp_config.json` 中添加:

```json
{
  "mcpServers": {
    "obsidian-rag": {
      "command": "uv",
      "args": [
        "run",
        "--directory",
        "/path/to/obsidian-rag-agent",
        "python",
        "src/mcp_server.py"
      ],
      "env": {
        "KIMI_API_KEY": "your-api-key"
      }
    }
  }
}
```

## 🛠️ 可用工具

### 核心工具

| 工具 | 说明 |
|------|------|
| `list_notes` | 列出笔记库中的所有笔记 |
| `read_note` | 读取指定笔记的内容 |
| `get_stats` | 获取知识库统计信息 |
| `get_config` | 获取当前检索配置 |

### 电子书工具

| 工具 | 说明 |
|------|------|
| `scan_books_directory` | 扫描书籍目录，列出所有电子书及其索引状态 |
| `load_ebook_to_index` | 将指定电子书文件加载到索引中 |
| `index_status` | 获取索引状态和统计信息 |

### 增量索引工具

| 工具 | 说明 |
|------|------|
| `incremental_index` | 增量索引目录中的新增/修改文件 |
| `cleanup_index` | 清理已删除文件的索引记录 |

### 检索工具

#### `search_knowledge`

高级 RAG 检索，支持多种检索策略组合：

```python
search_knowledge(
    query: str,           # 查询文本
    top_k: int = 4,       # 返回结果数量
    use_hybrid: bool = True,      # 混合检索 (BM25+Vector)
    use_reranker: bool = False,   # Cross-Encoder 重排序
    use_multi_query: bool = False, # 多查询扩展
    use_hyde: bool = False,        # 假设性文档嵌入
)
```

**示例返回：**
```json
{
  "status": "success",
  "query": "如何优化 RAG 性能?",
  "total_docs": 1234,
  "results": [
    {
      "rank": 1,
      "score": 0.92,
      "content": "...",
      "source": "RAG-ADVANCED.md",
      "filename": "RAG-ADVANCED.md"
    }
  ],
  "retrieval_mode": "hybrid",
  "rewrite_mode": "multi_query",
  "reranked": true
}
```

## ✅ 测试

推荐先跑当前聚焦回归：

```bash
timeout 90s uv run pytest -q \
  tests/unit \
  tests/integration \
  tests/test_incremental.py \
  tests/test_rag.py \
  tests/test_books_integration.py \
  tests/test_ebook_loader.py
```

说明：

- 这些测试已经改成基于 `tmp_path` 和临时 EPUB fixture，不依赖你本机 `~/notes`。
- 当前聚焦回归覆盖了 container、server tools、indexing、retrieval、backend、compat facade。

#### `build_index`

重建知识库索引：

```python
build_index(
    use_markdown_headers: bool = True,  # 使用 Markdown标题分块
)
```

#### `update_config`

运行时更新检索配置：

```python
update_config(
    hybrid_enabled: bool = None,      # 启用/禁用混合检索
    reranker_enabled: bool = None,    # 启用/禁用重排序
    multi_query_enabled: bool = None, # 启用/禁用多查询
    hyde_enabled: bool = None,        # 启用/禁用 HyDE
)
```

## 📊 检索策略详解

### Hybrid Search (混合检索)

结合 BM25 关键词检索和向量语义检索：

```
最终得分 = 0.6 × VectorScore + 0.4 × BM25Score
```

**适用场景：**
- 用户查询包含文件名、专有名词 → BM25 权重提高
- 用户查询是自然语言描述 → 向量权重提高
- 混合场景 → 默认 Hybrid

### Markdown Header Chunking

按 Markdown 标题层级分块，保留语义完整性：

```
# 标题1## 标题2
### 标题3
内容...
```

**优势：**
- ✅ 保留语义完整性
- ✅ 元数据包含标题路径
- ✅ 更好的上下文理解

### Re-ranking (重排序)

使用 Cross-Encoder 对检索结果重新打分：

```
第一阶段：向量检索（快，召回率高）
    ↓
第二阶段：Cross-Encoder 重排序（慢，精度高）
```

**推荐模型：**
| 模型 | 语言 | 速度 | 精度 |
|------|------|------|------|
| `BAAI/bge-reranker-base` | 中文 | 中 | ⭐⭐⭐⭐⭐ |

### Multi-Query (多查询扩展)

LLM 生成多个相关查询，提高召回率：

```
原始查询: "如何优化 RAG 性能?"
    ↓
生成查询:
- "RAG 性能提升方法"
- "RAG 速度优化技巧"
- "检索增强生成优化"
```

### HyDE (假设性文档嵌入)

LLM 生成假设性答案，用答案的 embedding 检索：

```
Query → LLM → Hypothetical Answer → Embedding → Vector Search
```

## ⚙️ 配置参数

### 环境变量

```bash
# 基础配置
OBSIDIAN_VAULT_PATH=/path/to/vault
KIMI_API_KEY=your-api-key
KIMI_BASE_URL=https://api.moonshot.cn/v1

# 检索配置
HYBRID_ENABLED=true
HYBRID_VECTOR_WEIGHT=0.6
HYBRID_BM25_WEIGHT=0.4

# 重排序配置
RERANKER_ENABLED=false
RERANKER_MODEL=BAAI/bge-reranker-base
RERANK_TOP_K=10

# 查询增强配置
MULTI_QUERY_ENABLED=false
HYDE_ENABLED=false

# 分块配置
USE_MARKDOWN_HEADERS=true
CHILD_CHUNK_SIZE=400
PARENT_CHUNK_SIZE=2000
```

### RETRIEVER_CONFIG

运行时可访问的配置字典：

```python
from src.config import RETRIEVER_CONFIG

print(RETRIEVER_CONFIG)
# {
#     'hybrid_enabled': True,
#     'reranker_enabled': False,
#     'multi_query_enabled': False,
#     'hyde_enabled': False,
#     'use_markdown_headers': True,
#     ...
# }
```

## 📖 电子书支持

### 支持格式

| 格式 | 扩展名 | 说明 |
|------|--------|------|
| EPUB | `.epub` | 提取章节文本和元数据 |
| MOBI | `.mobi` | 提取文本内容 |

### 使用方法

```python
from src.ebook_loader import load_ebook, get_ebook_list

# 列出书籍目录中的所有电子书
ebooks = get_ebook_list("~/notes/books")
for book in ebooks:
    print(f"{book['filename']}: {book['size']} bytes")

# 加载单本电子书
docs = load_ebook("/path/to/book.epub")
print(f"提取了 {len(docs)} 个文档片段")

# 从目录加载所有电子书
from src.ebook_loader import load_ebooks_from_directory
all_docs = load_ebooks_from_directory("~/notes/books")
```

### MCP 工具调用

```python
# 扫描书籍目录
scan_books_directory(directory="~/notes/books")

# 索引单本电子书
load_ebook_to_index(file_path="/path/to/book.epub")
```

## 🔄 增量索引

### 工作原理

增量索引通过文件哈希(SHA256)检测文件变化：

```
1. 扫描目录 → 计算每个文件的哈希值
2. 对比 index_state.json 中的已索引文件
3. 新增/修改的文件 → 添加到向量数据库
4. 更新 index_state.json
```

### 状态文件

索引状态保存在 `chroma_db/index_state.json`:

```json
{
  "files": {
    "/path/to/file.md": {
      "hash": "sha256...",
      "indexed_at": "2026-03-27T...",
      "chunk_count": 5
    }
  },
  "last_updated": "2026-03-27T..."
}
```

### 使用方法

```python
from src.incremental import IncrementalIndexManager

# 初始化
manager = IncrementalIndexManager("./chroma_db")

# 扫描变更
changes = manager.scan_directory_for_changes(
    directory="~/notes",
    extensions=[".md", ".epub", ".mobi"]
)
# 返回: {"new": [...], "modified": [...], "unchanged": [...], "deleted": [...]}

# 标记文件已索引
manager.mark_file_indexed("/path/to/file.md", chunk_count=10)

# 获取统计信息
stats = manager.get_stats()
# 返回: {"total_files": 100, "total_chunks": 500, ...}
```

### MCP 工具调用

```python
# 增量索引
incremental_index(directory="~/notes")

# 查看索引状态
index_status()

# 清理已删除文件的记录
cleanup_index()
```

| 指标 | 说明 | 目标值 |
|------|------|--------|
| Precision@K | Top-K 检索准确率 | > 80% |
| Recall@K | Top-K 召回率 | > 70% |
| MRR | 首个相关结果排名 | > 0.6 |
| Answer Relevance | 答案相关性 | > 3.5/5 |
| Context Utilization | 上下文利用率 | > 60% |

## 🐳 Docker 部署

```bash
docker-compose up -d
```

## 📚 相关文档

- [高级 RAG 技术](./docs/RAG-ADVANCED.md) - Hybrid Search、Re-ranking、Multi-Query 等
- [架构设计](./docs/ARCHITECTURE.md) - 系统架构和模块设计
- [索引管理](./docs/INDEX-MANAGEMENT.md) - 增量更新、版本控制

## 🔗 参考资源

- [LangChain Documentation](https://python.langchain.com/docs/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [MCP Protocol Specification](https://modelcontextprotocol.io/)
- [BGE Embedding Models](https://huggingface.co/BAAI/bge-large-zh-v1.5)

## 📝 License

MIT

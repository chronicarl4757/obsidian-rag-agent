# 电子书索引记录

## 2026-03-27 索引记录

### 实现功能

1. **电子书支持** (`src/ebook_loader.py`)
   - EPUB格式：提取章节文本和元数据
   - MOBI格式：提取文本内容（效果有限）

2. **增量索引** (`src/incremental.py`)
   - 基于 SHA256 文件哈希检测变更
   - 状态文件：`chroma_db/index_state.json`

3. **MCP工具扩展**
   - `scan_books_directory`: 扫描书籍目录
   - `incremental_index`: 增量索引
   - `index_status`: 查看索引状态
   - `cleanup_index`: 清理已删除文件记录
   - `load_ebook_to_index`: 加载指定电子书

### 索引统计

```
总向量数: 802
├── 电子书: 755 chunks
│   ├── 21世纪资本论 ([法]托马斯·皮凯蒂).epub: 430 chunks
│   └── The Dark Enlightenment (Nick Land).epub: 325 chunks
└── Obsidian 笔记: 47 chunks
```

### 已索引文件

| 文件名 | 格式 | Chunks | 状态 |
|--------|------|--------|------|
| 21世纪资本论 | epub | 430 | ✅ |
| The Dark Enlightenment | epub | 325 | ✅ |
| 百年孤独 | mobi | 1 | ⚠️ 提取效果差 |

### 已知问题

1. **MOBI格式提取效果差**
   - `mobi` 库仅能提取部分HTML内容
   - 建议：使用Calibre转换为EPUB后再索引

2. **索引速度慢**
   - CPU嵌入模型（无CUDA）较慢
   - 建议：批次索引，每批5-10个chunks

3. **Hybrid检索需要缓存文档**
   - 使用BM25需要 `_documents_cache`
   - 首次索引后保留在内存

### 使用命令

```bash
# 启动MCP Server
uv run python src/mcp_server.py

# 扫描书籍目录
uv run python -c "from src.mcp_server import *; print(scan_books_directory())"

# 增量索引
uv run python -c "from src.mcp_server import *; print(incremental_index())"

# 查看索引状态
uv run python -c "from src.mcp_server import *; print(index_status())"

# 搜索测试
uv run python -c "
from src.rag_engine import RAGEngine
engine = RAGEngine()
engine.load_vectorstore()
docs, _ = engine.get_relevant_documents('资本论', top_k=3, use_hybrid=False)
for d in docs:
    print(d.metadata['filename'])
"
```

### Git提交记录

```
a807bd7 docs: 更新README，添加电子书支持和增量索引文档
de921d1 feat: 添加电子书增量索引支持
```

### 依赖

```toml
ebooklib = ">=0.20"  # EPUB支持
mobi = ">=0.4.1"     # MOBI支持
```
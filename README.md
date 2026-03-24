# Obsidian-RAG-Agent

基于 MCP 协议的个人知识库 Agent，利用本地 Obsidian 笔记作为外部存储，构建具备长效记忆的 AI 助手。

## 功能特性

- 📚 **笔记加载**: 自动加载 Obsidian 笔记库中的 Markdown 文件
- 🔍 **RAG 检索**: 基于向量相似度的语义检索
- 🔧 **MCP 协议**: 标准的 MCP Server，支持 Windsurf/Cursor 等 AI IDE
- 📊 **评估指标**: 内置检索准确率、召回率、MRR 等评估功能

## 技术栈

| 组件 | 技术 |
|------|------|
| LLM | Kimi K2.5 (OpenAI 兼容) |
| Embedding | BAAI/bge-large-zh-v1.5 |
| RAG | LangChain + ChromaDB |
| MCP | FastMCP (Python SDK) |
| IDE | Windsurf / Cursor |

## 项目结构

```
obsidian-rag-agent/
├── src/
│   ├── config.py          # 配置管理
│   ├── embeddings.py     # 嵌入模型
│   ├── obsidian_loader.py # 笔记加载
│   ├── rag_engine.py     # RAG 引擎
│   ├── mcp_server.py     # MCP Server
│   └── evaluator.py      # 评估模块
├── tests/
│   ├── test_rag.py       # RAG 测试
│   └── test_evaluation.py # 评估测试
├── docker/               # Docker 配置
└── .env                  # 环境变量
```

## 快速开始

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

### 3. 构建知识库索引

```bash
uv run python -c "from src.evaluator import RAGEvaluator; e = RAGEvaluator(); print(f'索引完成: {e.build_index()} chunks')"
```

### 4. 运行 MCP Server

```bash
uv run python src/mcp_server.py
```

## Windsurf 集成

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
        "/home/chronicarl/obsidian-rag-agent",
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

### 可用工具

| 工具 | 说明 |
|------|------|
| `list_notes` | 列出笔记库中的所有笔记 |
| `read_note` | 读取指定笔记的内容 |
| `search_knowledge` | RAG 语义检索 |
| `build_index` | 重建知识库索引 |
| `get_stats` | 获取统计信息 |

## 评估指标

| 指标 | 说明 | 目标值 |
|------|------|--------|
| Precision@K | Top-K 检索准确率 | > 80% |
| Recall@K | Top-K 召回率 | > 70% |
| MRR | 首个相关结果排名 | > 0.6 |
| Answer Relevance | 答案相关性 | > 3.5/5 |
| Context Utilization | 上下文利用率 | > 60% |

## Docker 部署

```bash
docker-compose up -d
```

## License

MIT

import os
from dotenv import load_dotenv

load_dotenv()

OBSIDIAN_VAULT_PATH = os.getenv(
    "OBSIDIAN_VAULT_PATH", "/home/chronicarl/notes/OpencodeMemory"
)
KIMI_API_KEY = os.getenv("KIMI_API_KEY", "")
KIMI_BASE_URL = os.getenv("KIMI_BASE_URL", "https://api.moonshot.cn/v1")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")

RETRIEVER_CONFIG = {
    "hybrid_enabled": os.getenv("HYBRID_ENABLED", "true").lower() == "true",
    "hybrid_vector_weight": float(os.getenv("HYBRID_VECTOR_WEIGHT", "0.6")),
    "hybrid_bm25_weight": float(os.getenv("HYBRID_BM25_WEIGHT", "0.4")),
    "reranker_enabled": os.getenv("RERANKER_ENABLED", "false").lower() == "true",
    "reranker_model": os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base"),
    "rerank_top_k": int(os.getenv("RERANK_TOP_K", "10")),
    "multi_query_enabled": os.getenv("MULTI_QUERY_ENABLED", "false").lower() == "true",
    "hyde_enabled": os.getenv("HYDE_ENABLED", "false").lower() == "true",
    "use_markdown_headers": os.getenv("USE_MARKDOWN_HEADERS", "true").lower() == "true",
    "parent_chunk_size": int(os.getenv("PARENT_CHUNK_SIZE", "2000")),
    "child_chunk_size": int(os.getenv("CHILD_CHUNK_SIZE", "400")),
    "default_top_k": int(os.getenv("DEFAULT_TOP_K", "4")),
    "default_fetch_k": int(os.getenv("DEFAULT_FETCH_K", "20")),
    "default_lambda_mult": float(os.getenv("DEFAULT_LAMBDA_MULT", "0.5")),
}

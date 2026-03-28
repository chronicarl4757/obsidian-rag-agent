import os

from dotenv import load_dotenv

from .settings import Settings


load_dotenv()

_settings = Settings.from_env(os.environ)

OBSIDIAN_VAULT_PATH = str(_settings.obsidian_vault_root)
KIMI_API_KEY = _settings.kimi_api_key
KIMI_BASE_URL = _settings.kimi_base_url

EMBEDDING_MODEL = _settings.embedding_model
EMBEDDING_DEVICE = _settings.embedding_device

CHROMA_PERSIST_DIRECTORY = str(_settings.chroma_persist_directory)

RETRIEVER_CONFIG = {
    "hybrid_enabled": _settings.hybrid_enabled,
    "hybrid_vector_weight": _settings.hybrid_vector_weight,
    "hybrid_bm25_weight": _settings.hybrid_bm25_weight,
    "reranker_enabled": _settings.reranker_enabled,
    "reranker_model": _settings.reranker_model,
    "rerank_top_k": _settings.rerank_top_k,
    "multi_query_enabled": _settings.multi_query_enabled,
    "hyde_enabled": _settings.hyde_enabled,
    "use_markdown_headers": _settings.use_markdown_headers,
    "child_chunk_size": _settings.child_chunk_size,
    "default_top_k": _settings.default_top_k,
    "default_fetch_k": _settings.default_fetch_k,
    "default_lambda_mult": _settings.default_lambda_mult,
}

__all__ = [
    "Settings",
    "OBSIDIAN_VAULT_PATH",
    "KIMI_API_KEY",
    "KIMI_BASE_URL",
    "EMBEDDING_MODEL",
    "EMBEDDING_DEVICE",
    "CHROMA_PERSIST_DIRECTORY",
    "RETRIEVER_CONFIG",
]

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


def _parse_bool(value: str, default: bool) -> bool:
    if value == "":
        return default
    return value.lower() == "true"


@dataclass(slots=True)
class Settings:
    obsidian_vault_root: Path
    chroma_persist_directory: Path
    kimi_api_key: str
    kimi_base_url: str
    embedding_model: str
    embedding_device: str
    hybrid_enabled: bool
    hybrid_vector_weight: float
    hybrid_bm25_weight: float
    reranker_enabled: bool
    reranker_model: str
    rerank_top_k: int
    multi_query_enabled: bool
    hyde_enabled: bool
    use_markdown_headers: bool
    child_chunk_size: int
    default_top_k: int
    default_fetch_k: int
    default_lambda_mult: float

    @classmethod
    def from_env(cls, env: Mapping[str, str] | os._Environ[str]) -> "Settings":
        return cls(
            obsidian_vault_root=Path(
                env.get("OBSIDIAN_VAULT_PATH", "/home/chronicarl/notes/OpencodeMemory")
            ),
            chroma_persist_directory=Path(
                env.get("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
            ),
            kimi_api_key=env.get("KIMI_API_KEY", ""),
            kimi_base_url=env.get("KIMI_BASE_URL", "https://api.moonshot.cn/v1"),
            embedding_model=env.get("EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5"),
            embedding_device=env.get("EMBEDDING_DEVICE", "cpu"),
            hybrid_enabled=_parse_bool(env.get("HYBRID_ENABLED", "true"), True),
            hybrid_vector_weight=float(env.get("HYBRID_VECTOR_WEIGHT", "0.6")),
            hybrid_bm25_weight=float(env.get("HYBRID_BM25_WEIGHT", "0.4")),
            reranker_enabled=_parse_bool(env.get("RERANKER_ENABLED", "false"), False),
            reranker_model=env.get("RERANKER_MODEL", "BAAI/bge-reranker-base"),
            rerank_top_k=int(env.get("RERANK_TOP_K", "10")),
            multi_query_enabled=_parse_bool(
                env.get("MULTI_QUERY_ENABLED", "false"), False
            ),
            hyde_enabled=_parse_bool(env.get("HYDE_ENABLED", "false"), False),
            use_markdown_headers=_parse_bool(
                env.get("USE_MARKDOWN_HEADERS", "true"), True
            ),
            child_chunk_size=int(env.get("CHILD_CHUNK_SIZE", "400")),
            default_top_k=int(env.get("DEFAULT_TOP_K", "4")),
            default_fetch_k=int(env.get("DEFAULT_FETCH_K", "20")),
            default_lambda_mult=float(env.get("DEFAULT_LAMBDA_MULT", "0.5")),
        )

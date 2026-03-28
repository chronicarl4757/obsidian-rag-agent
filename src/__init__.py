from importlib import import_module
from typing import Any


__all__ = [
    "get_embedding_function",
    "load_obsidian_notes",
    "split_documents",
    "get_note_list",
    "ebook_loader",
    "evaluator",
    "RAGEngine",
    "RAGEvaluator",
]


def __getattr__(name: str) -> Any:
    if name == "get_embedding_function":
        return import_module("src.embeddings").get_embedding_function
    if name in {"load_obsidian_notes", "split_documents", "get_note_list"}:
        module = import_module("src.obsidian_loader")
        return getattr(module, name)
    if name == "ebook_loader":
        return import_module("src.ebook_loader")
    if name == "evaluator":
        return import_module("src.evaluator")
    if name == "RAGEngine":
        return import_module("src.rag_engine").RAGEngine
    if name == "RAGEvaluator":
        return import_module("src.evaluator").RAGEvaluator
    raise AttributeError(f"module 'src' has no attribute {name!r}")

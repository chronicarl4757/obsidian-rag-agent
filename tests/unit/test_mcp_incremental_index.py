from pathlib import Path
import importlib

from langchain_core.documents import Document

from src import mcp_server


class FakeManager:
    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        self.marked = []

    def scan_directory_for_changes(self, directory: str, extensions: list[str]):
        return {
            "new": [self.file_path],
            "modified": [],
            "deleted": [],
            "unchanged": [],
        }

    def mark_file_indexed(self, file_path: str, chunk_count: int = 0) -> None:
        self.marked.append((file_path, chunk_count))


class FakeVectorStore:
    def __init__(self) -> None:
        self.added_documents = []

    def add_documents(self, docs):
        self.added_documents.extend(docs)


class FakeRAGEngine:
    def __init__(self) -> None:
        self.vectorstore = FakeVectorStore()
        self.deleted_sources = []
        self.cached_batches = []

    def delete_by_source(self, source: str) -> int:
        self.deleted_sources.append(source)
        return 1

    def add_to_documents_cache(self, documents):
        self.cached_batches.append(list(documents))


class IdentitySplitter:
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_documents(self, documents):
        return documents


def test_incremental_index_deletes_and_readds_markdown_by_relative_source(
    tmp_path: Path,
    monkeypatch,
) -> None:
    vault = tmp_path / "vault"
    note_dir = vault / "projects"
    note_dir.mkdir(parents=True)
    note_path = note_dir / "note.md"
    note_path.write_text("# Title\nBody", encoding="utf-8")

    relative_source = "projects/note.md"
    markdown_doc = Document(
        page_content="# Title\nBody",
        metadata={
            "source": relative_source,
            "filename": "note.md",
            "path": str(note_path.resolve()),
        },
    )

    fake_manager = FakeManager(str(note_path.resolve()))
    fake_engine = FakeRAGEngine()

    monkeypatch.setattr(mcp_server, "get_index_manager", lambda: fake_manager)
    monkeypatch.setattr(mcp_server, "rag_engine", fake_engine)

    obsidian_loader = importlib.import_module("src.obsidian_loader")
    splitters = importlib.import_module("src.splitters")

    monkeypatch.setattr(
        obsidian_loader,
        "load_obsidian_notes",
        lambda vault_path=None: [markdown_doc],
    )
    monkeypatch.setattr(splitters, "MarkdownHeaderSplitter", IdentitySplitter)

    result = mcp_server.incremental_index(directory=str(vault), extensions=[".md"])

    assert result["status"] == "success"
    assert fake_engine.deleted_sources == [relative_source]
    assert fake_engine.vectorstore.added_documents == [markdown_doc]
    assert fake_engine.cached_batches == [[markdown_doc]]
    assert fake_manager.marked == [(str(note_path.resolve()), 1)]

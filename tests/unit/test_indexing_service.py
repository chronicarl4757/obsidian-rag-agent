from pathlib import Path

from langchain_core.documents import Document

from src.indexing.service import IndexingService


class FakeManager:
    def __init__(self, changes=None) -> None:
        self.changes = changes or {
            "new": [],
            "modified": [],
            "deleted": [],
            "unchanged": [],
        }
        self.marked = []
        self.removed = []

    def scan_directory_for_changes(self, directory: str, extensions: list[str]):
        return self.changes

    def mark_file_indexed(self, file_path: str, chunk_count: int = 0) -> None:
        self.marked.append((file_path, chunk_count))

    def remove_file_from_index(self, file_path: str) -> None:
        self.removed.append(file_path)

    def get_stats(self):
        return {"total_files": len(self.marked), "total_chunks": sum(c for _, c in self.marked)}


class FakeVectorStore:
    def __init__(self) -> None:
        self.added = []

    def add_documents(self, docs):
        self.added.extend(docs)


class FakeRAGEngine:
    def __init__(self) -> None:
        self.created = []
        self.deleted = []
        self.cached = []
        self.vectorstore = FakeVectorStore()

    def create_vectorstore(self, docs, use_markdown_headers=True):
        self.created.append((list(docs), use_markdown_headers))
        return docs

    def delete_by_source(self, source: str) -> int:
        self.deleted.append(source)
        return 1

    def add_to_documents_cache(self, documents) -> None:
        self.cached.append(list(documents))

    def get_collection_stats(self):
        return {"count": 2, "cached_documents": sum(len(batch) for batch in self.cached)}


class FakeVectorBackend:
    def __init__(self) -> None:
        self.created = []
        self.deleted = []
        self.added = []
        self.cached = []

    def create_vectorstore(self, docs, use_markdown_headers=True):
        self.created.append((list(docs), use_markdown_headers))
        return docs

    def delete_by_source(self, source: str) -> int:
        self.deleted.append(source)
        return 1

    def add_documents(self, documents) -> None:
        self.added.extend(documents)

    def add_to_documents_cache(self, documents) -> None:
        self.cached.append(list(documents))

    def ensure_loaded(self) -> None:
        return None

    def get_collection_stats(self):
        return {"count": len(self.added)}


def test_build_full_index_creates_vectorstore_from_loaded_documents(tmp_path: Path) -> None:
    source_doc = Document(page_content="body", metadata={"source": "note.md"})
    engine = FakeRAGEngine()
    service = IndexingService(
        rag_engine=engine,
        index_manager=FakeManager(),
        note_loader=lambda directory=None: [source_doc],
        ebook_loader=lambda file_path: [],
    )

    result = service.build_full_index(str(tmp_path), use_markdown_headers=False)

    assert result["status"] == "success"
    assert result["total_documents"] == 1
    assert result["total_chunks"] == 1
    assert engine.created == [([source_doc], False)]


def test_update_incremental_replaces_and_readds_markdown_documents(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    note = vault / "note.md"
    vault.mkdir()
    note.write_text("body", encoding="utf-8")

    markdown_doc = Document(
        page_content="body",
        metadata={"source": "note.md", "path": str(note.resolve())},
    )
    manager = FakeManager(
        changes={
            "new": [str(note.resolve())],
            "modified": [],
            "deleted": [],
            "unchanged": [],
        }
    )
    engine = FakeRAGEngine()
    service = IndexingService(
        rag_engine=engine,
        index_manager=manager,
        note_loader=lambda directory=None: [markdown_doc],
        ebook_loader=lambda file_path: [],
        splitter_factory=lambda **kwargs: type(
            "IdentitySplitter", (), {"split_documents": lambda self, docs: docs}
        )(),
    )

    result = service.update_incremental(str(vault), extensions=[".md"])

    assert result["status"] == "success"
    assert engine.deleted == ["note.md"]
    assert engine.vectorstore.added == [markdown_doc]
    assert engine.cached == [[markdown_doc]]
    assert manager.marked == [(str(note.resolve()), 1)]


def test_indexing_service_can_use_injected_vector_backend(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    note = vault / "note.md"
    vault.mkdir()
    note.write_text("body", encoding="utf-8")

    markdown_doc = Document(
        page_content="body",
        metadata={"source": "note.md", "path": str(note.resolve())},
    )
    backend = FakeVectorBackend()
    manager = FakeManager(
        changes={
            "new": [str(note.resolve())],
            "modified": [],
            "deleted": [],
            "unchanged": [],
        }
    )
    service = IndexingService(
        rag_engine=FakeRAGEngine(),
        vector_backend=backend,
        index_manager=manager,
        note_loader=lambda directory=None: [markdown_doc],
        ebook_loader=lambda file_path: [],
        splitter_factory=lambda **kwargs: type(
            "IdentitySplitter", (), {"split_documents": lambda self, docs: docs}
        )(),
    )

    result = service.update_incremental(str(vault), extensions=[".md"])

    assert result["status"] == "success"
    assert backend.deleted == ["note.md"]
    assert backend.added == [markdown_doc]
    assert backend.cached == [[markdown_doc]]


def test_ensure_index_ready_builds_index_when_vectorstore_is_empty(tmp_path: Path) -> None:
    docs = [Document(page_content="# Title\nBody", metadata={"source": "note.md"})]
    backend = FakeVectorBackend()
    service = IndexingService(
        index_manager=FakeManager(),
        note_loader=lambda directory=None: docs,
        ebook_loader=lambda _file_path: [],
        vector_backend=backend,
        vault_root=str(tmp_path),
    )

    result = service.ensure_index_ready(use_markdown_headers=False)

    assert result == {"status": "success", "count": 1, "initialized": True}
    assert backend.created == [([docs[0]], False)]


def test_ensure_index_ready_skips_rebuild_when_vectors_exist(tmp_path: Path) -> None:
    backend = FakeVectorBackend()
    backend.added = [Document(page_content="cached", metadata={"source": "cached.md"})]
    service = IndexingService(
        index_manager=FakeManager(),
        note_loader=lambda directory=None: [],
        ebook_loader=lambda _file_path: [],
        vector_backend=backend,
        vault_root=str(tmp_path),
    )

    result = service.ensure_index_ready()

    assert result == {"status": "success", "count": 1, "initialized": False}
    assert backend.created == []

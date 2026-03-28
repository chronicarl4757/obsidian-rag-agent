from pathlib import Path

from src.obsidian_loader import get_note_list, load_obsidian_notes, split_documents
from src.rag_engine import RAGEngine


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        length = float(len(text))
        checksum = float(sum(ord(char) for char in text) % 1000)
        return [length, checksum, 1.0]


def _write_note(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_loader_reads_documents_from_explicit_vault(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "daily" / "note.md", "# Note\nProject knowledge lives here.")

    docs = load_obsidian_notes(str(vault))

    assert len(docs) == 1
    assert docs[0].metadata["source"] == "daily/note.md"
    assert docs[0].metadata["filename"] == "note.md"


def test_get_note_list_returns_relative_paths(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "z-last.md", "Later")
    first_note = vault / "a-first.md"
    _write_note(first_note, "First")

    notes = get_note_list(str(vault))

    assert {note["path"] for note in notes} == {"a-first.md", "z-last.md"}
    assert all(note["filename"].endswith(".md") for note in notes)


def test_splitter_splits_loaded_documents(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "note.md", " ".join(["chunk"] * 300))
    docs = load_obsidian_notes(str(vault))

    split_docs = split_documents(docs, chunk_size=80, chunk_overlap=10)

    assert len(split_docs) > 1
    assert all(doc.metadata["source"] == "note.md" for doc in split_docs)


def test_vectorstore_can_index_documents_from_temp_vault(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "note.md", "# Topic\nRAG systems retrieve relevant chunks for a query.")
    docs = split_documents(load_obsidian_notes(str(vault)))
    engine = RAGEngine(
        persist_directory=str(tmp_path / "chroma"),
        embedding_factory=FakeEmbeddings,
    )

    engine.create_vectorstore(docs)
    stats = engine.get_collection_stats()

    assert stats["status"] == "ok"
    assert stats["count"] == len(docs)


def test_retriever_returns_documents_from_indexed_temp_vault(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    _write_note(vault / "rag.md", "# RAG\nRAG 系统通过检索把上下文提供给模型。")
    docs = split_documents(load_obsidian_notes(str(vault)))
    engine = RAGEngine(
        persist_directory=str(tmp_path / "chroma"),
        embedding_factory=FakeEmbeddings,
    )
    engine.create_vectorstore(docs)

    retriever = engine.get_retriever(top_k=3, use_hybrid=False)
    results = retriever.invoke("RAG 系统")

    assert len(results) > 0
    assert all(doc.metadata["source"] == "rag.md" for doc in results)

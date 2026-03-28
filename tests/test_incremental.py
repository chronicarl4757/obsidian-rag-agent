from pathlib import Path

from langchain_core.documents import Document

from src.incremental import IncrementalIndexManager, incremental_update_documents


def test_incremental_index_manager_init(tmp_path: Path) -> None:
    manager = IncrementalIndexManager(str(tmp_path))

    assert manager.state == {"files": {}, "last_updated": None}


def test_file_needs_indexing(tmp_path: Path) -> None:
    manager = IncrementalIndexManager(str(tmp_path))
    test_file = tmp_path / "test.txt"
    test_file.write_text("test content", encoding="utf-8")

    needs_indexing, status = manager.file_needs_indexing(str(test_file))
    assert needs_indexing is True
    assert status == "new"

    manager.mark_file_indexed(str(test_file), chunk_count=10)

    needs_indexing, status = manager.file_needs_indexing(str(test_file))
    assert needs_indexing is False
    assert status == "unchanged"

    test_file.write_text("test content\nmodified content", encoding="utf-8")

    needs_indexing, status = manager.file_needs_indexing(str(test_file))
    assert needs_indexing is True
    assert status == "modified"


def test_mark_file_indexed_persists_state(tmp_path: Path) -> None:
    manager = IncrementalIndexManager(str(tmp_path))
    test_file = tmp_path / "test.md"
    test_file.write_text("# Test\nContent", encoding="utf-8")

    manager.mark_file_indexed(str(test_file), chunk_count=5)

    assert manager.state_file_path.exists()
    persisted = IncrementalIndexManager(str(tmp_path))

    assert str(test_file) in persisted.state["files"]
    assert persisted.state["files"][str(test_file)]["chunk_count"] == 5


def test_get_deleted_files_returns_missing_paths(tmp_path: Path) -> None:
    manager = IncrementalIndexManager(str(tmp_path))
    deleted_file = tmp_path / "deleted.md"
    deleted_file.write_text("fake content", encoding="utf-8")
    manager.mark_file_indexed(str(deleted_file), chunk_count=3)

    existing_file = tmp_path / "existing.txt"
    existing_file.write_text("content", encoding="utf-8")
    manager.mark_file_indexed(str(existing_file), chunk_count=2)

    deleted_file.unlink()

    deleted = manager.get_deleted_files([str(existing_file)])

    assert str(deleted_file) in deleted
    assert str(existing_file) not in deleted


def test_scan_directory_for_changes_groups_new_modified_and_unchanged(tmp_path: Path) -> None:
    manager = IncrementalIndexManager(str(tmp_path))

    new_file = tmp_path / "new.md"
    new_file.write_text("new content", encoding="utf-8")

    existing_file = tmp_path / "existing.md"
    existing_file.write_text("existing content", encoding="utf-8")
    manager.mark_file_indexed(str(existing_file), chunk_count=1)

    modified_file = tmp_path / "modified.md"
    modified_file.write_text("old content", encoding="utf-8")
    manager.mark_file_indexed(str(modified_file), chunk_count=1)
    modified_file.write_text("old content\nnew line", encoding="utf-8")

    changes = manager.scan_directory_for_changes(str(tmp_path), extensions=[".md"])

    assert str(new_file) in changes["new"]
    assert str(existing_file) in changes["unchanged"]
    assert str(modified_file) in changes["modified"]
    assert changes["deleted"] == []


def test_get_stats_returns_file_and_chunk_counts(tmp_path: Path) -> None:
    manager = IncrementalIndexManager(str(tmp_path))

    for index in range(3):
        test_file = tmp_path / f"test{index}.md"
        test_file.write_text(f"content {index}", encoding="utf-8")
        manager.mark_file_indexed(str(test_file), chunk_count=index + 1)

    stats = manager.get_stats()

    assert stats["total_files"] == 3
    assert stats["total_chunks"] == 6
    assert stats["last_updated"] is not None
    assert stats["state_file"] == str(tmp_path / "index_state.json")


def test_reset_clears_index_state(tmp_path: Path) -> None:
    manager = IncrementalIndexManager(str(tmp_path))
    test_file = tmp_path / "test.md"
    test_file.write_text("content", encoding="utf-8")
    manager.mark_file_indexed(str(test_file), chunk_count=1)

    manager.reset()

    stats = manager.get_stats()
    assert stats["total_files"] == 0
    assert stats["total_chunks"] == 0


def test_incremental_update_documents_indexes_new_and_modified_files(tmp_path: Path) -> None:
    manager = IncrementalIndexManager(str(tmp_path / "state"))
    notes_dir = tmp_path / "notes"
    notes_dir.mkdir()

    new_file = notes_dir / "new.md"
    new_file.write_text("new", encoding="utf-8")
    modified_file = notes_dir / "modified.md"
    modified_file.write_text("old", encoding="utf-8")
    manager.mark_file_indexed(str(modified_file), chunk_count=1)
    modified_file.write_text("old updated", encoding="utf-8")

    class FakeVectorStore:
        def __init__(self) -> None:
            self.documents = []

        def add_documents(self, documents) -> None:
            self.documents.extend(documents)

    def load_fn(file_path: str) -> list[Document]:
        path = Path(file_path)
        return [
            Document(
                page_content=path.read_text(encoding="utf-8"),
                metadata={"source": path.name},
            )
        ]

    vectorstore = FakeVectorStore()
    result = incremental_update_documents(
        index_manager=manager,
        directory=str(notes_dir),
        load_fn=load_fn,
        vectorstore=vectorstore,
        extensions=[".md"],
    )

    assert set(result["files_processed"]) == {str(new_file), str(modified_file)}
    assert result["new_files"] == 1
    assert result["modified_files"] == 1
    assert result["deleted_files"] == 0
    assert result["chunks_added"] == 2
    assert [doc.metadata["source"] for doc in vectorstore.documents] == ["new.md", "modified.md"]

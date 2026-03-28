from pathlib import Path

from src.domain.documents import SourceDocument, build_relative_source_id


def test_build_relative_source_id_normalizes_paths_with_shared_root() -> None:
    root = Path("/vault")
    file_path = Path("/vault/projects/note.md")

    assert build_relative_source_id(root, file_path) == "projects/note.md"


def test_source_document_uses_stable_source_id_for_markdown_files() -> None:
    root = Path("/vault")
    file_path = Path("/vault/projects/note.md")

    document = SourceDocument.from_markdown_file(
        root=root,
        file_path=file_path,
        content="# Title\nBody",
    )

    assert document.source_id == "projects/note.md"
    assert document.metadata["filename"] == "note.md"
    assert document.metadata["path"] == str(file_path)

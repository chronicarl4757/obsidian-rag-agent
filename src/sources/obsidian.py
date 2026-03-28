from pathlib import Path

from src.domain.documents import SourceDocument


def load_markdown_source(vault_root: Path, file_path: Path) -> SourceDocument:
    resolved_file = file_path.resolve()
    return SourceDocument.from_markdown_file(
        root=vault_root,
        file_path=resolved_file,
        content=resolved_file.read_text(encoding="utf-8"),
    )


def load_markdown_sources(vault_root: Path) -> list[SourceDocument]:
    documents: list[SourceDocument] = []

    for file_path in sorted(vault_root.rglob("*.md")):
        if file_path.name.startswith("_"):
            continue

        documents.append(load_markdown_source(vault_root=vault_root, file_path=file_path))

    return documents

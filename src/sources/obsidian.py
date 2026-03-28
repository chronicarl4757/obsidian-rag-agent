from pathlib import Path

from src.domain.documents import SourceDocument


def load_markdown_sources(vault_root: Path) -> list[SourceDocument]:
    documents: list[SourceDocument] = []

    for file_path in sorted(vault_root.rglob("*.md")):
        if file_path.name.startswith("_"):
            continue

        content = file_path.read_text(encoding="utf-8")
        documents.append(
            SourceDocument.from_markdown_file(
                root=vault_root,
                file_path=file_path,
                content=content,
            )
        )

    return documents

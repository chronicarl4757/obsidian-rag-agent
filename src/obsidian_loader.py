import os
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import OBSIDIAN_VAULT_PATH


def load_obsidian_notes(vault_path: Optional[str] = None) -> List[Document]:
    vault_path = vault_path or OBSIDIAN_VAULT_PATH
    vault = Path(vault_path)

    markdown_files = list(vault.rglob("*.md"))
    documents = []

    for md_file in markdown_files:
        if md_file.name.startswith("_"):
            continue

        try:
            with open(md_file, "r", encoding="utf-8") as f:
                content = f.read()

            metadata = {
                "source": str(md_file.relative_to(vault)),
                "filename": md_file.name,
                "path": str(md_file),
            }

            documents.append(Document(page_content=content, metadata=metadata))
        except Exception as e:
            print(f"Error loading {md_file}: {e}")

    return documents


def split_documents(
    documents: List[Document], chunk_size: int = 500, chunk_overlap: int = 50
) -> List[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    split_docs = []
    for doc in documents:
        chunks = text_splitter.split_text(doc.page_content)
        for chunk in chunks:
            if chunk.strip():
                split_docs.append(Document(page_content=chunk, metadata=doc.metadata))

    return split_docs


def get_note_list(vault_path: Optional[str] = None) -> List[dict]:
    vault_path = vault_path or OBSIDIAN_VAULT_PATH
    vault = Path(vault_path)

    notes = []
    for md_file in vault.rglob("*.md"):
        if md_file.name.startswith("_"):
            continue
        notes.append(
            {
                "filename": md_file.name,
                "path": str(md_file.relative_to(vault)),
                "size": md_file.stat().st_size,
                "modified": md_file.stat().st_mtime,
            }
        )

    return sorted(notes, key=lambda x: x["modified"], reverse=True)

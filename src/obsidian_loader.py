import os
from pathlib import Path
from typing import List, Optional
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import OBSIDIAN_VAULT_PATH
from src.sources.obsidian import load_markdown_sources


def load_obsidian_notes(vault_path: Optional[str] = None) -> List[Document]:
    vault_path = vault_path or OBSIDIAN_VAULT_PATH
    vault = Path(vault_path)
    documents = []

    try:
        for source_document in load_markdown_sources(vault):
            metadata = dict(source_document.metadata)
            metadata["source"] = source_document.source_id
            documents.append(
                Document(page_content=source_document.content, metadata=metadata)
            )
    except Exception as e:
        print(f"Error loading notes from {vault}: {e}")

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

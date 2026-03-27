import os
import hashlib
from pathlib import Path
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document

from ebooklib import epub
import mobi


def compute_file_hash(file_path: str) -> str:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_epub(file_path: str) -> List[Document]:
    documents = []
    try:
        book = epub.read_epub(file_path)
        metadata = {"source": file_path, "filename": os.path.basename(file_path)}

        if book.title:
            metadata["title"] = book.title
        if book.language:
            metadata["language"] = (
                book.language[0] if isinstance(book.language, list) else book.language
            )

        import re

        for item in book.get_items():
            if type(item).__name__ == "EpubHtml":
                content = item.get_content().decode("utf-8", errors="ignore")
                chapter_title = item.file_name or ""

                text_content = re.sub(r"<[^>]+>", "", content)
                text_content = re.sub(r"\s+", " ", text_content).strip()

                if len(text_content) > 100:
                    chapter_metadata = metadata.copy()
                    chapter_metadata["chapter"] = chapter_title
                    documents.append(
                        Document(page_content=text_content, metadata=chapter_metadata)
                    )

    except Exception as e:
        print(f"Error loading epub {file_path}: {e}")

    return documents


def load_mobi(file_path: str) -> List[Document]:
    documents = []
    try:
        result = mobi.extract(file_path)
        if result:
            tempdir = result[0] if isinstance(result, tuple) else result

            import glob

            html_files = (
                glob.glob(f"{tempdir}/**/*.html", recursive=True) if tempdir else []
            )
            html_files.extend(
                glob.glob(f"{tempdir}/**/*.htm", recursive=True) if tempdir else []
            )

            import re
            import shutil

            for html_file in html_files[:10]:
                try:
                    with open(html_file, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()

                    text_content = re.sub(r"<[^>]+>", "", content)
                    text_content = re.sub(r"\s+", " ", text_content).strip()

                    if len(text_content) > 100:
                        metadata = {
                            "source": file_path,
                            "filename": os.path.basename(file_path),
                        }
                        documents.append(
                            Document(page_content=text_content, metadata=metadata)
                        )
                except Exception as e:
                    print(f"Error reading {html_file}: {e}")

            if tempdir and os.path.exists(tempdir):
                try:
                    shutil.rmtree(tempdir)
                except:
                    pass
    except Exception as e:
        print(f"Error loading mobi {file_path}: {e}")

    return documents


def load_ebook(file_path: str) -> List[Document]:
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".epub":
        return load_epub(file_path)
    elif ext == ".mobi":
        return load_mobi(file_path)
    else:
        print(f"Unsupported ebook format: {ext}")
        return []


def load_ebooks_from_directory(
    directory: str, extensions: Optional[List[str]] = None
) -> List[Document]:
    if extensions is None:
        extensions = [".epub", ".mobi"]

    dir_path = Path(directory)
    documents = []

    for ext in extensions:
        for file_path in dir_path.rglob(f"*{ext}"):
            docs = load_ebook(str(file_path))
            documents.extend(docs)
            print(f"Loaded {len(docs)} sections from {file_path.name}")

    return documents


def get_ebook_list(directory: str) -> List[Dict[str, Any]]:
    dir_path = Path(directory)
    ebooks = []
    extensions = [".epub", ".mobi"]

    for ext in extensions:
        for file_path in dir_path.rglob(f"*{ext}"):
            stat = file_path.stat()
            ebooks.append(
                {
                    "filename": file_path.name,
                    "path": str(file_path.relative_to(dir_path)),
                    "full_path": str(file_path),
                    "size": stat.st_size,
                    "modified": stat.st_mtime,
                    "hash": compute_file_hash(str(file_path)),
                    "extension": ext,
                }
            )

    return sorted(ebooks, key=lambda x: x["modified"], reverse=True)

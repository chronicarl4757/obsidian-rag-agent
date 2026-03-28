from pathlib import Path

from ebooklib import epub

from src import ebook_loader as ebook_loader_module
from src.ebook_loader import (
    compute_file_hash,
    get_ebook_list,
    load_ebook,
    load_ebooks_from_directory,
    load_epub,
    load_mobi,
)


def _create_epub(path: Path, title: str = "Sample") -> Path:
    book = epub.EpubBook()
    book.set_identifier(f"id-{title}")
    book.set_title(title)
    book.set_language("zh")

    body = "测试内容 " * 120
    chapter = epub.EpubHtml(title="Chapter 1", file_name="chapter_1.xhtml", lang="zh")
    chapter.content = f"<h1>{title}</h1><p>{body}</p>"
    book.add_item(chapter)
    book.toc = (chapter,)
    book.spine = ["nav", chapter]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(path), book)
    return path


def test_compute_file_hash(tmp_path: Path) -> None:
    test_file = tmp_path / "sample.bin"
    test_file.write_bytes(b"test content for hash")

    hash_result = compute_file_hash(str(test_file))

    assert len(hash_result) == 64
    assert isinstance(hash_result, str)


def test_load_epub(tmp_path: Path) -> None:
    epub_path = _create_epub(tmp_path / "sample.epub")

    docs = load_epub(str(epub_path))

    assert len(docs) > 0
    assert docs[0].metadata["filename"] == "sample.epub"
    assert docs[0].metadata["source"] == str(epub_path)
    assert "测试内容" in docs[0].page_content


def test_load_mobi(monkeypatch, tmp_path: Path) -> None:
    mobi_path = tmp_path / "sample.mobi"
    mobi_path.write_bytes(b"fake mobi")
    extracted_dir = tmp_path / "extracted"
    extracted_dir.mkdir()
    html_path = extracted_dir / "chapter.html"
    html_path.write_text("<html><body>" + ("MOBI 内容 " * 120) + "</body></html>", encoding="utf-8")

    monkeypatch.setattr(ebook_loader_module.mobi, "extract", lambda _: (str(extracted_dir), None))

    docs = load_mobi(str(mobi_path))

    assert len(docs) == 1
    assert docs[0].metadata["filename"] == "sample.mobi"
    assert docs[0].metadata["source"] == str(mobi_path)
    assert "MOBI 内容" in docs[0].page_content


def test_load_ebook_dispatches_by_extension(tmp_path: Path) -> None:
    epub_path = _create_epub(tmp_path / "sample.epub")

    docs = load_ebook(str(epub_path))

    assert len(docs) > 0
    assert all(doc.metadata["filename"] == "sample.epub" for doc in docs)


def test_get_ebook_list(tmp_path: Path) -> None:
    _create_epub(tmp_path / "sample.epub")

    ebooks = get_ebook_list(str(tmp_path))

    assert len(ebooks) == 1
    assert ebooks[0]["filename"] == "sample.epub"
    assert ebooks[0]["path"] == "sample.epub"
    assert ebooks[0]["extension"] == ".epub"
    assert len(ebooks[0]["hash"]) == 64


def test_load_ebooks_from_directory(tmp_path: Path) -> None:
    _create_epub(tmp_path / "first.epub", title="First")
    _create_epub(tmp_path / "second.epub", title="Second")

    docs = load_ebooks_from_directory(str(tmp_path))

    assert len(docs) >= 2
    assert {doc.metadata["filename"] for doc in docs} == {"first.epub", "second.epub"}

from pathlib import Path

from ebooklib import epub

from src.ebook_loader import get_ebook_list, load_ebook, load_ebooks_from_directory
from src.incremental import IncrementalIndexManager
from src.rag_engine import RAGEngine
from src.splitters import MarkdownHeaderSplitter


class FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        length = float(len(text))
        checksum = float(sum(ord(char) for char in text) % 1000)
        return [length, checksum, 1.0]


def _create_epub(path: Path, title: str, body: str) -> Path:
    book = epub.EpubBook()
    book.set_identifier(f"id-{title}")
    book.set_title(title)
    book.set_language("zh")

    chapter = epub.EpubHtml(title="Chapter 1", file_name="chapter_1.xhtml", lang="zh")
    chapter.content = f"<h1>{title}</h1><p>{body}</p>"
    book.add_item(chapter)
    book.toc = (chapter,)
    book.spine = ["nav", chapter]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(path), book)
    return path


def test_books_directory_scan_returns_temp_epub_metadata(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    epub_path = _create_epub(
        books_dir / "sample.epub",
        title="Sample",
        body="内容 " * 120,
    )

    ebooks = get_ebook_list(str(books_dir))

    assert len(ebooks) == 1
    assert ebooks[0]["filename"] == "sample.epub"
    assert ebooks[0]["path"] == "sample.epub"
    assert ebooks[0]["full_path"] == str(epub_path)
    assert ebooks[0]["extension"] == ".epub"
    assert len(ebooks[0]["hash"]) == 64


def test_books_incremental_index_detects_temp_epub_changes(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    epub_path = _create_epub(
        books_dir / "sample.epub",
        title="Sample",
        body="内容 " * 120,
    )
    manager = IncrementalIndexManager(str(tmp_path / "state"))

    first_scan = manager.scan_directory_for_changes(str(books_dir), extensions=[".epub", ".mobi"])
    manager.mark_file_indexed(str(epub_path), chunk_count=2)
    second_scan = manager.scan_directory_for_changes(str(books_dir), extensions=[".epub", ".mobi"])

    assert first_scan["new"] == [str(epub_path)]
    assert second_scan["unchanged"] == [str(epub_path)]


def test_books_load_and_index_builds_vectorstore_from_temp_epub(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    epub_path = _create_epub(
        books_dir / "sample.epub",
        title="系统设计",
        body="RAG 系统 通过 检索 增强 生成。 " * 120,
    )

    docs = load_ebook(str(epub_path))
    splitter = MarkdownHeaderSplitter(chunk_size=400, chunk_overlap=50)
    split_docs = splitter.split_documents(docs)
    engine = RAGEngine(
        persist_directory=str(tmp_path / "chroma"),
        embedding_factory=FakeEmbeddings,
    )

    engine.create_vectorstore(split_docs)
    stats = engine.get_collection_stats()

    assert len(docs) > 0
    assert len(split_docs) > 0
    assert stats["count"] == len(split_docs)


def test_books_search_returns_documents_from_temp_epub(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    epub_path = _create_epub(
        books_dir / "sample.epub",
        title="检索增强",
        body="检索增强生成 会 结合 外部 文档 和 模型 推理。 " * 120,
    )

    docs = load_ebook(str(epub_path))
    split_docs = MarkdownHeaderSplitter(chunk_size=400, chunk_overlap=50).split_documents(docs)
    engine = RAGEngine(
        persist_directory=str(tmp_path / "chroma"),
        embedding_factory=FakeEmbeddings,
    )
    engine.create_vectorstore(split_docs)

    results, summaries = engine.get_relevant_documents("检索增强", top_k=3, use_hybrid=False)

    assert len(results) > 0
    assert len(summaries) > 0
    assert all(doc.metadata["filename"] == "sample.epub" for doc in results)


def test_full_books_integration_indexes_temp_epubs_end_to_end(tmp_path: Path) -> None:
    books_dir = tmp_path / "books"
    books_dir.mkdir()
    _create_epub(books_dir / "first.epub", title="First", body="第一本 电子书 内容。 " * 120)
    _create_epub(books_dir / "second.epub", title="Second", body="第二本 电子书 内容。 " * 120)

    ebooks = get_ebook_list(str(books_dir))
    docs = load_ebooks_from_directory(str(books_dir))
    manager = IncrementalIndexManager(str(tmp_path / "state"))
    for ebook in ebooks:
        ebook_docs = load_ebook(ebook["full_path"])
        manager.mark_file_indexed(ebook["full_path"], chunk_count=len(ebook_docs))

    split_docs = MarkdownHeaderSplitter(chunk_size=400, chunk_overlap=50).split_documents(docs)
    engine = RAGEngine(
        persist_directory=str(tmp_path / "chroma"),
        embedding_factory=FakeEmbeddings,
    )
    engine.create_vectorstore(split_docs)

    idx_stats = manager.get_stats()
    collection_stats = engine.get_collection_stats()

    assert idx_stats["total_files"] == 2
    assert idx_stats["total_chunks"] >= 2
    assert collection_stats["count"] == len(split_docs)

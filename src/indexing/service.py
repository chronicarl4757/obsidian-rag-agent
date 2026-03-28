import os
from pathlib import Path
from typing import Callable

from src.backends import RAGVectorBackend


class IndexingService:
    def __init__(
        self,
        index_manager,
        note_loader: Callable[..., list],
        ebook_loader: Callable[[str], list],
        rag_engine=None,
        vector_backend=None,
        ebook_list_loader: Callable[[str], list[dict]] | None = None,
        splitter_factory: Callable[..., object] | None = None,
        vault_root: str | None = None,
        books_root: str | None = None,
    ) -> None:
        self.rag_engine = rag_engine
        self.vector_backend = vector_backend or RAGVectorBackend(rag_engine)
        self.index_manager = index_manager
        self.note_loader = note_loader
        self.ebook_loader = ebook_loader
        self.ebook_list_loader = ebook_list_loader
        self.splitter_factory = splitter_factory
        self.vault_root = Path(vault_root).resolve() if vault_root else None
        self.books_root = books_root

    def ensure_index_ready(self, use_markdown_headers: bool = True) -> dict:
        stats = self.vector_backend.get_collection_stats()
        if stats.get("count", 0) > 0:
            return {
                "status": "success",
                "count": stats.get("count", 0),
                "initialized": False,
            }

        docs = self.note_loader(str(self.vault_root) if self.vault_root else None)
        if not docs:
            return {"status": "error", "message": "未找到任何笔记文件"}

        split_docs = self.vector_backend.create_vectorstore(
            docs,
            use_markdown_headers=use_markdown_headers,
        )
        return {
            "status": "success",
            "count": len(split_docs),
            "initialized": True,
        }

    def build_full_index(
        self,
        directory: str | None = None,
        use_markdown_headers: bool = True,
    ) -> dict:
        docs = self.note_loader(directory)
        if not docs:
            return {"status": "error", "message": "未找到任何笔记文件"}

        split_docs = self.vector_backend.create_vectorstore(
            docs,
            use_markdown_headers=use_markdown_headers,
        )
        return {
            "status": "success",
            "message": "索引构建完成",
            "total_documents": len(docs),
            "total_chunks": len(split_docs),
            "markdown_headers_enabled": use_markdown_headers,
        }

    def _build_splitter(self):
        if self.splitter_factory is None:
            from src.splitters import MarkdownHeaderSplitter

            return MarkdownHeaderSplitter(chunk_size=400, chunk_overlap=50)
        return self.splitter_factory(chunk_size=400, chunk_overlap=50)

    def _split_documents(self, docs: list, use_markdown_headers: bool) -> list:
        if not use_markdown_headers:
            return docs
        splitter = self._build_splitter()
        return splitter.split_documents(docs) if splitter else docs

    def update_incremental(
        self,
        directory: str | None = None,
        extensions: list[str] | None = None,
    ) -> dict:
        target_dir = directory
        exts = extensions or [".md", ".epub", ".mobi"]
        changes = self.index_manager.scan_directory_for_changes(target_dir, exts)

        files_to_index = changes["new"] + changes["modified"]
        if not files_to_index:
            return {
                "status": "success",
                "message": "没有需要索引的文件",
                "changes": changes,
            }

        total_chunks = 0
        indexed_files = []
        vault_root = Path(target_dir).resolve() if target_dir else None

        for file_path in files_to_index:
            ext = Path(file_path).suffix.lower()
            if ext == ".md":
                relative_source = str(Path(file_path).resolve().relative_to(vault_root))
                self.vector_backend.delete_by_source(relative_source)
                docs = [
                    doc
                    for doc in self.note_loader(str(vault_root))
                    if doc.metadata.get("source") == relative_source
                ]
            elif ext in [".epub", ".mobi"]:
                self.vector_backend.delete_by_source(file_path)
                docs = self.ebook_loader(file_path)
            else:
                continue

            if not docs:
                continue

            split_docs = self._split_documents(docs, use_markdown_headers=True)
            self.vector_backend.add_documents(split_docs)
            self.vector_backend.add_to_documents_cache(split_docs)
            self.index_manager.mark_file_indexed(file_path, chunk_count=len(split_docs))
            total_chunks += len(split_docs)
            indexed_files.append(file_path)

        return {
            "status": "success",
            "message": f"成功索引 {len(indexed_files)} 个文件，共 {total_chunks} 个chunks",
            "indexed_files": indexed_files,
            "chunks_added": total_chunks,
            "new_files": len(changes["new"]),
            "modified_files": len(changes["modified"]),
            "deleted_files": len(changes["deleted"]),
        }

    def get_index_status(self) -> dict:
        return {
            "status": "success",
            "index_state": self.index_manager.get_stats(),
            "vectorstore_stats": self.vector_backend.get_collection_stats(),
        }

    def get_stats(self) -> dict:
        return {
            "status": "success",
            "stats": self.vector_backend.get_collection_stats(),
        }

    def scan_books_directory(self, directory: str | None = None) -> dict:
        books_dir = directory or self.books_root
        if not books_dir:
            return {"status": "error", "message": "未配置书籍目录"}
        if not os.path.exists(books_dir):
            return {"status": "error", "message": f"目录不存在: {books_dir}"}

        if self.ebook_list_loader is None:
            return {"status": "error", "message": "未配置电子书列表加载器"}

        ebooks = self.ebook_list_loader(books_dir)
        enriched = []
        for ebook in ebooks:
            item = dict(ebook)
            _, status = self.index_manager.file_needs_indexing(item["full_path"])
            item["index_status"] = status
            enriched.append(item)

        return {
            "status": "success",
            "directory": books_dir,
            "total_ebooks": len(enriched),
            "ebooks": enriched,
        }

    def cleanup_index(self) -> dict:
        indexed_files = self.index_manager.get_indexed_files()
        deleted_files = []

        for file_info in indexed_files:
            file_path = file_info.get("source", "")
            if not file_path or os.path.exists(file_path):
                continue

            source_to_delete = file_path
            if Path(file_path).suffix.lower() == ".md" and self.vault_root is not None:
                try:
                    source_to_delete = str(
                        Path(file_path).resolve().relative_to(self.vault_root)
                    )
                except ValueError:
                    source_to_delete = file_path

            self.vector_backend.delete_by_source(source_to_delete)
            self.index_manager.remove_file_from_index(file_path)
            deleted_files.append(file_path)

        return {
            "status": "success",
            "message": f"已清理 {len(deleted_files)} 个已删除文件的索引记录",
            "deleted_files": deleted_files,
        }

    def load_ebook_to_index(
        self,
        file_path: str,
        use_markdown_headers: bool = True,
    ) -> dict:
        if not os.path.exists(file_path):
            return {"status": "error", "message": f"文件不存在: {file_path}"}

        ext = Path(file_path).suffix.lower()
        if ext not in [".epub", ".mobi"]:
            return {"status": "error", "message": f"不支持的文件格式: {ext}"}

        docs = self.ebook_loader(file_path)
        if not docs:
            return {"status": "error", "message": "无法从文件中提取内容"}

        split_docs = self._split_documents(docs, use_markdown_headers)
        self.vector_backend.delete_by_source(file_path)
        self.vector_backend.add_documents(split_docs)
        self.vector_backend.add_to_documents_cache(split_docs)
        self.index_manager.mark_file_indexed(file_path, chunk_count=len(split_docs))

        return {
            "status": "success",
            "message": "成功索引电子书",
            "file": file_path,
            "chunks_added": len(split_docs),
        }

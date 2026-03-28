from pathlib import Path
from typing import Callable


class IndexingService:
    def __init__(
        self,
        rag_engine,
        index_manager,
        note_loader: Callable[..., list],
        ebook_loader: Callable[[str], list],
        splitter_factory: Callable[..., object] | None = None,
    ) -> None:
        self.rag_engine = rag_engine
        self.index_manager = index_manager
        self.note_loader = note_loader
        self.ebook_loader = ebook_loader
        self.splitter_factory = splitter_factory

    def build_full_index(
        self,
        directory: str | None = None,
        use_markdown_headers: bool = True,
    ) -> dict:
        docs = self.note_loader(directory)
        if not docs:
            return {"status": "error", "message": "未找到任何笔记文件"}

        split_docs = self.rag_engine.create_vectorstore(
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
        splitter = self._build_splitter()
        vault_root = Path(target_dir).resolve() if target_dir else None

        for file_path in files_to_index:
            ext = Path(file_path).suffix.lower()
            if ext == ".md":
                relative_source = str(Path(file_path).resolve().relative_to(vault_root))
                self.rag_engine.delete_by_source(relative_source)
                docs = [
                    doc
                    for doc in self.note_loader(str(vault_root))
                    if doc.metadata.get("source") == relative_source
                ]
            elif ext in [".epub", ".mobi"]:
                self.rag_engine.delete_by_source(file_path)
                docs = self.ebook_loader(file_path)
            else:
                continue

            if not docs:
                continue

            split_docs = splitter.split_documents(docs) if splitter else docs
            if self.rag_engine.vectorstore is None:
                self.rag_engine.load_vectorstore()
            self.rag_engine.vectorstore.add_documents(split_docs)
            self.rag_engine.add_to_documents_cache(split_docs)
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
            "vectorstore_stats": self.rag_engine.get_collection_stats(),
        }

    def get_stats(self) -> dict:
        return {
            "status": "success",
            "stats": self.rag_engine.get_collection_stats(),
        }

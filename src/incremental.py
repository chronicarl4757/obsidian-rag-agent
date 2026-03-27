import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from langchain_core.documents import Document


class IncrementalIndexManager:
    def __init__(self, persist_directory: str, state_file: str = "index_state.json"):
        self.persist_directory = Path(persist_directory)
        self.state_file_path = self.persist_directory / state_file
        self.state: Dict[str, Any] = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        if self.state_file_path.exists():
            try:
                with open(self.state_file_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading state: {e}")
        return {"files": {}, "last_updated": None}

    def _save_state(self) -> None:
        self.state["last_updated"] = datetime.now().isoformat()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        with open(self.state_file_path, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)

    def compute_file_hash(self, file_path: str) -> str:
        import hashlib

        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def file_needs_indexing(self, file_path: str) -> Tuple[bool, str]:
        file_hash = self.compute_file_hash(file_path)
        file_key = str(file_path)

        if file_key not in self.state["files"]:
            return True, "new"

        stored_hash = self.state["files"][file_key].get("hash", "")
        if stored_hash != file_hash:
            return True, "modified"

        return False, "unchanged"

    def mark_file_indexed(self, file_path: str, chunk_count: int = 0) -> None:
        file_hash = self.compute_file_hash(file_path)
        file_key = str(file_path)

        self.state["files"][file_key] = {
            "hash": file_hash,
            "indexed_at": datetime.now().isoformat(),
            "chunk_count": chunk_count,
            "source": file_path,
        }
        self._save_state()

    def remove_file_from_index(self, file_path: str) -> None:
        file_key = str(file_path)
        if file_key in self.state["files"]:
            del self.state["files"][file_key]
            self._save_state()

    def get_indexed_files(self) -> List[Dict[str, Any]]:
        return list(self.state["files"].values())

    def get_deleted_files(self, current_files: List[str]) -> List[str]:
        indexed_paths = set(self.state["files"].keys())
        current_paths = set(str(f) for f in current_files)
        deleted = indexed_paths - current_paths
        return list(deleted)

    def scan_directory_for_changes(
        self, directory: str, extensions: List[str] = [".md", ".epub", ".mobi"]
    ) -> Dict[str, List[str]]:
        dir_path = Path(directory)
        new_files = []
        modified_files = []
        unchanged_files = []

        for ext in extensions:
            for file_path in dir_path.rglob(f"*{ext}"):
                if file_path.name.startswith("_"):
                    continue

                needs_indexing, status = self.file_needs_indexing(str(file_path))
                if status == "new":
                    new_files.append(str(file_path))
                elif status == "modified":
                    modified_files.append(str(file_path))
                else:
                    unchanged_files.append(str(file_path))

        deleted_files = self.get_deleted_files(
            new_files + modified_files + unchanged_files
        )

        return {
            "new": new_files,
            "modified": modified_files,
            "unchanged": unchanged_files,
            "deleted": deleted_files,
        }

    def get_stats(self) -> Dict[str, Any]:
        files = self.state.get("files", {})
        total_chunks = sum(f.get("chunk_count", 0) for f in files.values())
        return {
            "total_files": len(files),
            "total_chunks": total_chunks,
            "last_updated": self.state.get("last_updated"),
            "state_file": str(self.state_file_path),
        }

    def reset(self) -> None:
        self.state = {"files": {}, "last_updated": None}
        self._save_state()


def incremental_update_documents(
    index_manager: IncrementalIndexManager,
    directory: str,
    load_fn,
    vectorstore,
    extensions: List[str] = [".md", ".epub", ".mobi"],
    split_fn=None,
) -> Dict[str, Any]:
    changes = index_manager.scan_directory_for_changes(directory, extensions)

    new_docs: List[Document] = []
    files_processed = []

    for file_path in changes["new"] + changes["modified"]:
        try:
            docs = load_fn(file_path)
            if split_fn and docs:
                docs = split_fn(docs)
            new_docs.extend(docs)
            index_manager.mark_file_indexed(file_path, chunk_count=len(docs))
            files_processed.append(file_path)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    if new_docs:
        vectorstore.add_documents(new_docs)

    return {
        "files_processed": files_processed,
        "new_files": len(changes["new"]),
        "modified_files": len(changes["modified"]),
        "deleted_files": len(changes["deleted"]),
        "chunks_added": len(new_docs),
    }

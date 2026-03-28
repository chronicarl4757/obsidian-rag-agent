from pathlib import Path
from typing import Callable


class SourceService:
    def __init__(
        self,
        vault_root: str | Path,
        note_list_loader: Callable[..., list[dict]],
    ) -> None:
        self.vault_root = Path(vault_root)
        self.note_list_loader = note_list_loader

    def list_notes(self) -> dict:
        notes = self.note_list_loader(str(self.vault_root))
        return {
            "status": "success",
            "count": len(notes),
            "notes": notes[:20],
        }

    def read_note(self, filename: str) -> dict:
        note_path = self.vault_root / filename

        if not note_path.exists():
            for md_file in self.vault_root.rglob("*.md"):
                relative_path = str(md_file.relative_to(self.vault_root))
                if md_file.name == filename or relative_path == filename:
                    note_path = md_file
                    break

        if not note_path.exists():
            return {"status": "error", "message": f"文件不存在: {filename}"}

        content = note_path.read_text(encoding="utf-8")
        return {
            "status": "success",
            "filename": note_path.name,
            "path": str(note_path.relative_to(self.vault_root)),
            "content": content,
            "size": len(content),
        }

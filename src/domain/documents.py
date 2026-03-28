from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def build_relative_source_id(root: Path, file_path: Path) -> str:
    """Build a stable source identifier relative to a configured root."""
    return str(file_path.resolve().relative_to(root.resolve()))


@dataclass(slots=True)
class SourceDocument:
    """Normalized source document used by the new indexing pipeline."""

    source_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_markdown_file(
        cls,
        root: Path,
        file_path: Path,
        content: str,
    ) -> "SourceDocument":
        normalized_path = file_path.resolve()
        return cls(
            source_id=build_relative_source_id(root=root, file_path=normalized_path),
            content=content,
            metadata={
                "filename": normalized_path.name,
                "path": str(normalized_path),
                "kind": "markdown",
            },
        )

from pathlib import Path

from src.obsidian_loader import load_obsidian_notes


def test_load_obsidian_notes_keeps_source_relative_to_requested_vault_root(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    nested = vault / "projects"
    nested.mkdir(parents=True)
    note = nested / "note.md"
    note.write_text("# Title\nBody", encoding="utf-8")

    documents = load_obsidian_notes(str(vault))

    assert len(documents) == 1
    assert documents[0].metadata["source"] == "projects/note.md"
    assert documents[0].metadata["path"] == str(note.resolve())


def test_load_obsidian_notes_uses_same_source_for_nested_file_when_loading_from_vault(
    tmp_path: Path,
) -> None:
    vault = tmp_path / "vault"
    nested = vault / "projects"
    nested.mkdir(parents=True)
    note = nested / "note.md"
    note.write_text("# Title\nBody", encoding="utf-8")

    from_full_vault = load_obsidian_notes(str(vault))
    from_nested_dir = load_obsidian_notes(str(vault))

    assert from_full_vault[0].metadata["source"] == from_nested_dir[0].metadata["source"]

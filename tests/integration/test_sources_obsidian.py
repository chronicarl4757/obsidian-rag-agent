from pathlib import Path

from src.sources.obsidian import load_markdown_sources


def test_load_markdown_sources_returns_stable_relative_source_ids(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    nested = vault / "projects"
    nested.mkdir(parents=True)

    note = nested / "note.md"
    note.write_text("# Title\nBody", encoding="utf-8")

    documents = load_markdown_sources(vault)

    assert [document.source_id for document in documents] == ["projects/note.md"]
    assert documents[0].metadata["path"] == str(note.resolve())


def test_load_markdown_sources_skips_underscore_prefixed_files(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "_private.md").write_text("skip me", encoding="utf-8")
    (vault / "public.md").write_text("keep me", encoding="utf-8")

    documents = load_markdown_sources(vault)

    assert [document.source_id for document in documents] == ["public.md"]

from pathlib import Path

from src.config.settings import Settings


def test_settings_use_explicit_roots_from_environment() -> None:
    settings = Settings.from_env(
        {
            "OBSIDIAN_VAULT_PATH": "/tmp/vault",
            "CHROMA_PERSIST_DIRECTORY": "/tmp/chroma",
            "EMBEDDING_MODEL": "test-model",
        }
    )

    assert settings.obsidian_vault_root == Path("/tmp/vault")
    assert settings.chroma_persist_directory == Path("/tmp/chroma")
    assert settings.embedding_model == "test-model"


def test_settings_apply_project_defaults_when_env_is_missing() -> None:
    settings = Settings.from_env({})

    assert settings.obsidian_vault_root == Path("/home/chronicarl/notes/OpencodeMemory")
    assert settings.chroma_persist_directory == Path("./chroma_db")
    assert settings.embedding_model == "BAAI/bge-large-zh-v1.5"

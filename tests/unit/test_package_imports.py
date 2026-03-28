import importlib
import sys


def test_importing_src_package_does_not_eagerly_import_embedding_module() -> None:
    sys.modules.pop("src", None)
    sys.modules.pop("src.embeddings", None)

    importlib.import_module("src")

    assert "src.embeddings" not in sys.modules

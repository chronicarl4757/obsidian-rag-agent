import importlib
import sys


def test_importing_src_package_does_not_eagerly_import_embedding_module() -> None:
    sys.modules.pop("src", None)
    sys.modules.pop("src.embeddings", None)

    importlib.import_module("src")

    assert "src.embeddings" not in sys.modules


def test_src_package_exposes_lazy_module_exports_without_loading_embeddings() -> None:
    sys.modules.pop("src", None)
    sys.modules.pop("src.embeddings", None)

    src_module = importlib.import_module("src")

    assert src_module.evaluator.__name__ == "src.evaluator"
    assert src_module.ebook_loader.__name__ == "src.ebook_loader"
    assert "src.embeddings" not in sys.modules

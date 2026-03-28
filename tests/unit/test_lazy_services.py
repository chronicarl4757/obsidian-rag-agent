from src.services.embeddings import LazyEmbeddingService


def test_lazy_embedding_service_defers_factory_until_first_access() -> None:
    calls = 0

    def factory() -> str:
        nonlocal calls
        calls += 1
        return "embedding-backend"

    service = LazyEmbeddingService(factory)

    assert calls == 0
    assert service.is_loaded is False

    backend = service.get()

    assert backend == "embedding-backend"
    assert calls == 1
    assert service.is_loaded is True


def test_lazy_embedding_service_reuses_loaded_backend() -> None:
    calls = 0

    def factory() -> str:
        nonlocal calls
        calls += 1
        return "embedding-backend"

    service = LazyEmbeddingService(factory)

    assert service.get() == "embedding-backend"
    assert service.get() == "embedding-backend"
    assert calls == 1

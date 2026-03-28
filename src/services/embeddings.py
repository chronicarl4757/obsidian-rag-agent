from collections.abc import Callable
from typing import Generic, TypeVar


T = TypeVar("T")


class LazyEmbeddingService(Generic[T]):
    """Lazily initialize an embedding backend on first use."""

    def __init__(self, factory: Callable[[], T]):
        self._factory = factory
        self._backend: T | None = None

    @property
    def is_loaded(self) -> bool:
        return self._backend is not None

    def get(self) -> T:
        if self._backend is None:
            self._backend = self._factory()
        return self._backend

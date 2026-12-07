import hashlib
import json
from threading import Lock
from typing import Any

from ai_engineer_project.ai.providers.base import LLMResponse


class ExactMatchCache:
    """Thread-safe in-memory exact-match cache for deterministic tests and evaluations."""

    def __init__(self) -> None:
        self._store: dict[str, LLMResponse] = {}
        self._lock = Lock()

    @staticmethod
    def build_key(
        *,
        provider: str,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int | None = None,
        response_schema_name: str | None = None,
    ) -> str:
        """Build a deterministic SHA-256 cache key from request parameters."""
        payload = {
            "provider": provider,
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_schema": response_schema_name,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str) -> LLMResponse | None:
        """Return a copy of the cached LLMResponse if present, else None."""
        with self._lock:
            cached = self._store.get(key)
            return cached.model_copy(deep=True) if cached is not None else None

    def set(self, key: str, response: LLMResponse) -> None:
        """Store a copy of an LLMResponse under the given key."""
        with self._lock:
            self._store[key] = response.model_copy(deep=True)

    def clear(self) -> None:
        """Remove all cached entries."""
        with self._lock:
            self._store.clear()

    @property
    def size(self) -> int:
        """Return the number of cached entries."""
        with self._lock:
            return len(self._store)

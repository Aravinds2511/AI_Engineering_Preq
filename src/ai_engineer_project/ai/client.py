from collections.abc import Iterator

from pydantic import BaseModel

from ai_engineer_project.ai.config import LLMConfig
from ai_engineer_project.ai.providers import (
    BaseLLMProvider,
    LLMAuthenticationError,
    LLMClientError,
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    MockProvider,
    OllamaProvider,
    OpenAIProvider,
)

__all__ = [
    "LLMAuthenticationError",
    "LLMClient",
    "LLMClientError",
    "LLMConnectionError",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMResponse",
    "LLMTimeoutError",
]

_PROVIDERS: dict[str, type[BaseLLMProvider]] = {
    "ollama": OllamaProvider,
    "openai": OpenAIProvider,
    "mock": MockProvider,
}


class LLMClient:
    """Provider-agnostic LLM client with primary and optional fallback adapters."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_env()
        self._provider = self._build_provider(self.config.provider)
        self._fallback_provider = (
            self._build_provider(self.config.fallback_provider)
            if self.config.fallback_provider
            else None
        )

    def _build_provider(self, provider_name: str) -> BaseLLMProvider:
        normalized = provider_name.strip().lower()
        provider_cls = _PROVIDERS.get(normalized)
        if provider_cls is None:
            supported = ", ".join(sorted(_PROVIDERS))
            raise ValueError(
                f"Unsupported LLM provider '{provider_name}'. Supported: {supported}"
            )
        return provider_cls(self.config)

    @staticmethod
    def _should_fallback(exc: LLMProviderError) -> bool:
        """Trigger fallback on temporary failures, never on invalid API keys."""
        return not isinstance(exc, LLMAuthenticationError)

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Send a prompt to the primary provider, falling back on temporary failures."""
        try:
            return self._provider.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
            )
        except LLMProviderError as exc:
            if self._fallback_provider is None or not self._should_fallback(exc):
                raise
            return self._fallback_provider.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
            )

    def generate_structured[T: BaseModel](
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
    ) -> T:
        """Send a prompt for structured output, falling back on temporary failures."""
        try:
            return self._provider.generate_structured(
                prompt=prompt,
                response_schema=response_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
            )
        except LLMProviderError as exc:
            if self._fallback_provider is None or not self._should_fallback(exc):
                raise
            return self._fallback_provider.generate_structured(
                prompt=prompt,
                response_schema=response_schema,
                system_prompt=system_prompt,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
            )

    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
    ) -> Iterator[str]:
        """Stream response chunks, falling back on temporary failures."""
        try:
            yield from self._provider.stream(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
            )
        except LLMProviderError as exc:
            if self._fallback_provider is None or not self._should_fallback(exc):
                raise
            yield from self._fallback_provider.stream(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
            )

    # Backward-compatible aliases
    def send_message(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Alias for generate()."""
        return self.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
        )

    def stream_message(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
    ) -> Iterator[str]:
        """Alias for stream()."""
        return self.stream(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
        )

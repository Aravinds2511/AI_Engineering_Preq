import time
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel

from ai_engineer_project.ai.config import LLMConfig
from ai_engineer_project.ai.pricing import estimate_cost_usd
from ai_engineer_project.ai.providers import (
    BaseLLMProvider,
    LLMAuthenticationError,
    LLMClientError,
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRequestMetrics,
    LLMResponse,
    LLMTimeoutError,
    MockProvider,
    OllamaProvider,
    OpenAIProvider,
    ToolCall,
)

__all__ = [
    "LLMAuthenticationError",
    "LLMClient",
    "LLMClientError",
    "LLMConnectionError",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMRequestMetrics",
    "LLMResponse",
    "LLMTimeoutError",
    "ToolCall",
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
        self.last_metrics: LLMRequestMetrics | None = None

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

    def _record_metrics(
        self,
        *,
        provider: str,
        model: str,
        started_at: float,
        success: bool,
        estimated_cost_usd: float | None = None,
    ) -> LLMRequestMetrics:
        completed_at = time.perf_counter()
        duration_ms = round((completed_at - started_at) * 1000, 3)
        metrics = LLMRequestMetrics(
            provider=provider,
            model=model,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=duration_ms,
            estimated_cost_usd=estimated_cost_usd,
            success=success,
        )
        self.last_metrics = metrics
        return metrics

    def _provider_name(self, is_fallback: bool) -> str:
        if is_fallback and self.config.fallback_provider:
            return self.config.fallback_provider.strip().lower()
        return self.config.provider.strip().lower()

    def _model_name(self, is_fallback: bool) -> str:
        if is_fallback and isinstance(self._fallback_provider, MockProvider):
            return "mock"
        if not is_fallback and isinstance(self._provider, MockProvider):
            return "mock"
        return self.config.model

    def _finalize_response(
        self,
        response: LLMResponse,
        started_at: float,
    ) -> LLMResponse:
        estimated_cost_usd = estimate_cost_usd(
            model=response.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            pricing_table=self.config.model_pricing,
        )
        metrics = self._record_metrics(
            provider=response.provider,
            model=response.model,
            started_at=started_at,
            success=True,
            estimated_cost_usd=estimated_cost_usd,
        )
        return response.model_copy(
            update={
                "started_at": metrics.started_at,
                "completed_at": metrics.completed_at,
                "duration_ms": metrics.duration_ms,
                "estimated_cost_usd": estimated_cost_usd,
            }
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Send a prompt to the primary provider, falling back on temporary failures."""
        started_at = time.perf_counter()
        used_fallback = False
        try:
            try:
                response = self._provider.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                )
            except LLMProviderError as exc:
                if self._fallback_provider is None or not self._should_fallback(exc):
                    raise
                used_fallback = True
                response = self._fallback_provider.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                )
        except Exception:
            self._record_metrics(
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback),
                started_at=started_at,
                success=False,
            )
            raise

        return self._finalize_response(response, started_at)

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Send a multi-turn conversation with tool definitions, with fallback."""
        started_at = time.perf_counter()
        used_fallback = False
        try:
            try:
                response = self._provider.chat_with_tools(
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                )
            except LLMProviderError as exc:
                if self._fallback_provider is None or not self._should_fallback(exc):
                    raise
                used_fallback = True
                response = self._fallback_provider.chat_with_tools(
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                )
        except Exception:
            self._record_metrics(
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback),
                started_at=started_at,
                success=False,
            )
            raise

        return self._finalize_response(response, started_at)

    def generate_structured[T: BaseModel](
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
    ) -> T:
        """Send a prompt for structured output, falling back on temporary failures."""
        started_at = time.perf_counter()
        used_fallback = False
        try:
            try:
                result = self._provider.generate_structured(
                    prompt=prompt,
                    response_schema=response_schema,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                )
            except LLMProviderError as exc:
                if self._fallback_provider is None or not self._should_fallback(exc):
                    raise
                used_fallback = True
                result = self._fallback_provider.generate_structured(
                    prompt=prompt,
                    response_schema=response_schema,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                )
        except Exception:
            self._record_metrics(
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback),
                started_at=started_at,
                success=False,
            )
            raise

        self._record_metrics(
            provider=self._provider_name(used_fallback),
            model=self._model_name(used_fallback),
            started_at=started_at,
            success=True,
        )
        return result

    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
    ) -> Iterator[str]:
        """Stream response chunks, falling back on temporary failures."""
        started_at = time.perf_counter()
        used_fallback = False
        succeeded = False
        try:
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
                used_fallback = True
                yield from self._fallback_provider.stream(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                )
            succeeded = True
        finally:
            self._record_metrics(
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback),
                started_at=started_at,
                success=succeeded,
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

import logging
import random
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any

from pydantic import BaseModel

from ai_engineer_project.ai.cache import ExactMatchCache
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
from ai_engineer_project.ai.reporting import CostReport
from ai_engineer_project.ai.schemas import (
    ClassificationResult,
    LLMRequest,
    SummaryResult,
)

logger = logging.getLogger("ai_engineer_project.ai")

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
    """Provider-agnostic LLM client with retries, fallback, routing, cache, and metrics."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        cache: ExactMatchCache | None = None,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        self._provider = self._build_provider(self.config.provider)
        self._fallback_provider = (
            self._build_provider(self.config.fallback_provider)
            if self.config.fallback_provider
            else None
        )
        self._cache: ExactMatchCache | None = (
            cache
            if cache is not None
            else (ExactMatchCache() if self.config.cache_enabled else None)
        )
        self.last_metrics: LLMRequestMetrics | None = None
        self.metrics_history: list[LLMRequestMetrics] = []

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
    def _is_retryable(exc: LLMProviderError) -> bool:
        """Return True for transient failures (never auth errors)."""
        return not isinstance(exc, LLMAuthenticationError)

    @staticmethod
    def _should_fallback(exc: LLMProviderError) -> bool:
        """Trigger fallback on temporary failures, never on invalid API keys."""
        return not isinstance(exc, LLMAuthenticationError)

    def _resolve_model(
        self,
        model: str | None = None,
        task: str | None = None,
    ) -> str | None:
        """Resolve explicit model override, then task-based routing, else provider default."""
        if model is not None:
            return model
        if task is not None:
            routed = self.config.task_models.get(task)
            if routed:
                return routed
        return None

    def _compute_retry_delay(self, attempt: int) -> float:
        """Calculate exponential backoff with jitter: [0.5, 1.0] * min(max, base * 2^attempt)."""
        base = self.config.retry_base_delay_seconds
        cap = self.config.retry_max_delay_seconds
        if base <= 0 or cap <= 0:
            return 0.0
        exp_delay = min(cap, base * (2**attempt))
        return exp_delay * random.uniform(0.5, 1.0)

    def _execute_with_retry[R](self, fn: Callable[[], R]) -> R:
        """Run a provider call with exponential backoff, jitter, and a hard attempt cap."""
        max_attempts = 1 + self.config.max_retries
        for attempt in range(max_attempts):
            try:
                return fn()
            except LLMProviderError as exc:
                is_last_attempt = attempt >= max_attempts - 1
                if not self._is_retryable(exc) or is_last_attempt:
                    raise
                delay = self._compute_retry_delay(attempt)
                if delay > 0:
                    time.sleep(delay)
        raise RuntimeError("Unreachable retry loop exit.")

    def _run_with_retry_and_fallback[R](
        self,
        primary_fn: Callable[[], R],
        fallback_fn: Callable[[], R] | None,
    ) -> tuple[R, bool]:
        """Execute primary with retries, falling back on transient failures."""
        try:
            return self._execute_with_retry(primary_fn), False
        except LLMProviderError as exc:
            if fallback_fn is None or not self._should_fallback(exc):
                raise
            return self._execute_with_retry(fallback_fn), True

    def _record_metrics(
        self,
        *,
        request_id: str,
        provider: str,
        model: str,
        started_at: float,
        success: bool,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
        estimated_cost_usd: float | None = None,
        cache_hit: bool = False,
        prompt_name: str | None = None,
        prompt_version: str | None = None,
    ) -> LLMRequestMetrics:
        completed_at = time.perf_counter()
        duration_ms = round((completed_at - started_at) * 1000, 3)
        metrics = LLMRequestMetrics(
            request_id=request_id,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
            provider=provider,
            model=model,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=duration_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost_usd,
            cache_hit=cache_hit,
            success=success,
        )
        self.last_metrics = metrics
        self.metrics_history.append(metrics)
        logger.info(
            "llm_request request_id=%s provider=%s model=%s success=%s "
            "cache_hit=%s prompt_name=%s prompt_version=%s duration_ms=%.3f "
            "input_tokens=%s output_tokens=%s estimated_cost_usd=%s",
            request_id,
            provider,
            model,
            success,
            cache_hit,
            prompt_name,
            prompt_version,
            duration_ms,
            input_tokens,
            output_tokens,
            estimated_cost_usd,
            extra={
                "request_id": request_id,
                "prompt_name": prompt_name,
                "prompt_version": prompt_version,
                "provider": provider,
                "model": model,
                "success": success,
                "cache_hit": cache_hit,
                "duration_ms": duration_ms,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "estimated_cost_usd": estimated_cost_usd,
            },
        )
        return metrics

    def _provider_name(self, is_fallback: bool) -> str:
        if is_fallback and self.config.fallback_provider:
            return self.config.fallback_provider.strip().lower()
        return self.config.provider.strip().lower()

    def _model_name(self, is_fallback: bool, resolved_model: str | None = None) -> str:
        if is_fallback and isinstance(self._fallback_provider, MockProvider):
            return "mock"
        if not is_fallback and isinstance(self._provider, MockProvider):
            return "mock"
        return resolved_model or self.config.model

    def _finalize_response(
        self,
        response: LLMResponse,
        started_at: float,
        request_id: str,
        *,
        cache_hit: bool = False,
        prompt_name: str | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        estimated_cost_usd = (
            0.0
            if cache_hit
            else estimate_cost_usd(
                model=response.model,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                pricing_table=self.config.model_pricing,
            )
        )
        metrics = self._record_metrics(
            request_id=request_id,
            provider=response.provider,
            model=response.model,
            started_at=started_at,
            success=True,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            total_tokens=response.total_tokens,
            estimated_cost_usd=estimated_cost_usd,
            cache_hit=cache_hit,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
        )
        return response.model_copy(
            update={
                "request_id": request_id,
                "prompt_name": prompt_name,
                "prompt_version": prompt_version,
                "started_at": metrics.started_at,
                "completed_at": metrics.completed_at,
                "duration_ms": metrics.duration_ms,
                "estimated_cost_usd": estimated_cost_usd,
                "cache_hit": cache_hit,
            }
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
        prompt_name: str | None = None,
        prompt_version: str | None = None,
    ) -> LLMResponse:
        """Send a prompt to the primary provider with retries, fallback, and optional cache."""
        request_id = uuid.uuid4().hex
        started_at = time.perf_counter()
        resolved_model = self._resolve_model(model=model, task=task)
        effective_model_for_key = resolved_model or self.config.model

        cache_key: str | None = None
        if self._cache is not None:
            messages_for_key = BaseLLMProvider._build_messages(
                prompt=prompt, system_prompt=system_prompt
            )
            cache_key = ExactMatchCache.build_key(
                provider=self._provider_name(False),
                model=effective_model_for_key,
                messages=messages_for_key,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                return self._finalize_response(
                    cached,
                    started_at,
                    request_id,
                    cache_hit=True,
                    prompt_name=prompt_name,
                    prompt_version=prompt_version,
                )

        used_fallback = False
        try:
            fallback_fn = (
                (
                    lambda: self._fallback_provider.generate(  # type: ignore[union-attr]
                        prompt=prompt,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        timeout_seconds=timeout_seconds,
                        model=resolved_model,
                        max_tokens=max_tokens,
                    )
                )
                if self._fallback_provider is not None
                else None
            )
            response, used_fallback = self._run_with_retry_and_fallback(
                lambda: self._provider.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                    model=resolved_model,
                    max_tokens=max_tokens,
                ),
                fallback_fn,
            )
        except Exception:
            self._record_metrics(
                request_id=request_id,
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback, resolved_model),
                started_at=started_at,
                success=False,
                prompt_name=prompt_name,
                prompt_version=prompt_version,
            )
            raise

        finalized = self._finalize_response(
            response,
            started_at,
            request_id,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
        )
        if self._cache is not None and cache_key is not None and not used_fallback:
            self._cache.set(cache_key, finalized)
        return finalized

    def complete(self, request: LLMRequest) -> LLMResponse:
        """Execute a canonical LLMRequest with messages, model, and limits."""
        request_id = uuid.uuid4().hex
        started_at = time.perf_counter()
        resolved_model = self._resolve_model(model=request.model, task=request.task)
        effective_model_for_key = resolved_model or self.config.model
        messages = [m.model_dump() for m in request.messages]

        cache_key: str | None = None
        if self._cache is not None:
            cache_key = ExactMatchCache.build_key(
                provider=self._provider_name(False),
                model=effective_model_for_key,
                messages=messages,
                temperature=request.limits.temperature,
                max_tokens=request.limits.max_tokens,
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                return self._finalize_response(
                    cached,
                    started_at,
                    request_id,
                    cache_hit=True,
                    prompt_name=request.prompt_name,
                    prompt_version=request.prompt_version,
                )

        used_fallback = False
        try:
            fallback_fn = (
                (
                    lambda: self._fallback_provider.generate_messages(  # type: ignore[union-attr]
                        messages=messages,
                        temperature=request.limits.temperature,
                        timeout_seconds=request.limits.timeout_seconds,
                        model=resolved_model,
                        max_tokens=request.limits.max_tokens,
                    )
                )
                if self._fallback_provider is not None
                else None
            )
            response, used_fallback = self._run_with_retry_and_fallback(
                lambda: self._provider.generate_messages(
                    messages=messages,
                    temperature=request.limits.temperature,
                    timeout_seconds=request.limits.timeout_seconds,
                    model=resolved_model,
                    max_tokens=request.limits.max_tokens,
                ),
                fallback_fn,
            )
        except Exception:
            self._record_metrics(
                request_id=request_id,
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback, resolved_model),
                started_at=started_at,
                success=False,
                prompt_name=request.prompt_name,
                prompt_version=request.prompt_version,
            )
            raise

        finalized = self._finalize_response(
            response,
            started_at,
            request_id,
            prompt_name=request.prompt_name,
            prompt_version=request.prompt_version,
        )
        if self._cache is not None and cache_key is not None and not used_fallback:
            self._cache.set(cache_key, finalized)
        return finalized

    def complete_template(
        self,
        template: Any,
        *,
        variables: dict[str, object] | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
    ) -> LLMResponse:
        """Render a PromptTemplate and execute it while logging template provenance."""
        rendered = template.render(**(variables or {}))
        return self.generate(
            prompt=rendered.prompt,
            system_prompt=rendered.system_prompt,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            model=model,
            max_tokens=max_tokens,
            task=task,
            prompt_name=rendered.prompt_name,
            prompt_version=rendered.prompt_version,
        )

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Send a multi-turn conversation with tool definitions, with retries and fallback."""
        request_id = uuid.uuid4().hex
        started_at = time.perf_counter()
        used_fallback = False
        try:
            fallback_fn = (
                (
                    lambda: self._fallback_provider.chat_with_tools(  # type: ignore[union-attr]
                        messages=messages,
                        tools=tools,
                        temperature=temperature,
                        timeout_seconds=timeout_seconds,
                    )
                )
                if self._fallback_provider is not None
                else None
            )
            response, used_fallback = self._run_with_retry_and_fallback(
                lambda: self._provider.chat_with_tools(
                    messages=messages,
                    tools=tools,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                ),
                fallback_fn,
            )
        except Exception:
            self._record_metrics(
                request_id=request_id,
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback),
                started_at=started_at,
                success=False,
            )
            raise

        return self._finalize_response(response, started_at, request_id)

    def generate_structured[T: BaseModel](
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
        prompt_name: str | None = None,
        prompt_version: str | None = None,
    ) -> T:
        """Send a prompt for structured output, with retries and fallback on transient errors."""
        request_id = uuid.uuid4().hex
        started_at = time.perf_counter()
        resolved_model = self._resolve_model(model=model, task=task)
        used_fallback = False
        try:
            fallback_fn = (
                (
                    lambda: self._fallback_provider.generate_structured(  # type: ignore[union-attr]
                        prompt=prompt,
                        response_schema=response_schema,
                        system_prompt=system_prompt,
                        temperature=temperature,
                        timeout_seconds=timeout_seconds,
                        model=resolved_model,
                        max_tokens=max_tokens,
                    )
                )
                if self._fallback_provider is not None
                else None
            )
            result, used_fallback = self._run_with_retry_and_fallback(
                lambda: self._provider.generate_structured(
                    prompt=prompt,
                    response_schema=response_schema,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                    model=resolved_model,
                    max_tokens=max_tokens,
                ),
                fallback_fn,
            )
        except Exception:
            self._record_metrics(
                request_id=request_id,
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback, resolved_model),
                started_at=started_at,
                success=False,
                prompt_name=prompt_name,
                prompt_version=prompt_version,
            )
            raise

        self._record_metrics(
            request_id=request_id,
            provider=self._provider_name(used_fallback),
            model=self._model_name(used_fallback, resolved_model),
            started_at=started_at,
            success=True,
            prompt_name=prompt_name,
            prompt_version=prompt_version,
        )
        return result

    def classify(
        self,
        text: str,
        labels: Sequence[str],
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
        model: str | None = None,
    ) -> ClassificationResult:
        """Classify text into one of the provided labels with a typed ClassificationResult."""
        if not text.strip():
            raise ValueError("text must not be empty.")
        cleaned_labels = [label.strip() for label in labels if label.strip()]
        if not cleaned_labels:
            raise ValueError("labels must contain at least one non-empty label.")

        labels_list = ", ".join(cleaned_labels)
        base_instruction = (
            f"Classify the text into exactly one of these labels: [{labels_list}]. "
            "Set `label` to one of those exact strings."
        )
        combined_system = (
            f"{system_prompt}\n\n{base_instruction}" if system_prompt else base_instruction
        )
        result = self.generate_structured(
            prompt=text,
            response_schema=ClassificationResult,
            system_prompt=combined_system,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            model=model,
            task="classify",
            prompt_name="classify",
            prompt_version="1.0",
        )
        if result.label not in cleaned_labels:
            raise LLMClientError(
                f"Classification returned invalid label '{result.label}'. "
                f"Expected one of: {labels_list}"
            )
        return result

    def summarize(
        self,
        text: str,
        *,
        max_bullets: int = 5,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
        model: str | None = None,
    ) -> SummaryResult:
        """Summarize text into a typed SummaryResult with a concise summary and key points."""
        if not text.strip():
            raise ValueError("text must not be empty.")
        if max_bullets <= 0:
            raise ValueError("max_bullets must be greater than 0.")

        base_instruction = (
            f"Summarize the text concisely and provide up to {max_bullets} key points."
        )
        combined_system = (
            f"{system_prompt}\n\n{base_instruction}" if system_prompt else base_instruction
        )
        return self.generate_structured(
            prompt=text,
            response_schema=SummaryResult,
            system_prompt=combined_system,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            model=model,
            task="summarize",
            prompt_name="summarize",
            prompt_version="1.0",
        )

    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
    ) -> Iterator[str]:
        """Stream response chunks, falling back on temporary failures."""
        request_id = uuid.uuid4().hex
        started_at = time.perf_counter()
        resolved_model = self._resolve_model(model=model, task=task)
        used_fallback = False
        succeeded = False
        try:
            try:
                yield from self._provider.stream(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                    model=resolved_model,
                    max_tokens=max_tokens,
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
                    model=resolved_model,
                    max_tokens=max_tokens,
                )
            succeeded = True
        finally:
            self._record_metrics(
                request_id=request_id,
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback, resolved_model),
                started_at=started_at,
                success=succeeded,
            )

    async def astream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        task: str | None = None,
    ) -> AsyncIterator[str]:
        """Asynchronously stream response chunks, falling back on temporary failures."""
        request_id = uuid.uuid4().hex
        started_at = time.perf_counter()
        resolved_model = self._resolve_model(model=model, task=task)
        used_fallback = False
        succeeded = False
        try:
            try:
                async for chunk in self._provider.astream(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                    model=resolved_model,
                    max_tokens=max_tokens,
                ):
                    yield chunk
            except LLMProviderError as exc:
                if self._fallback_provider is None or not self._should_fallback(exc):
                    raise
                used_fallback = True
                async for chunk in self._fallback_provider.astream(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    timeout_seconds=timeout_seconds,
                    model=resolved_model,
                    max_tokens=max_tokens,
                ):
                    yield chunk
            succeeded = True
        finally:
            self._record_metrics(
                request_id=request_id,
                provider=self._provider_name(used_fallback),
                model=self._model_name(used_fallback, resolved_model),
                started_at=started_at,
                success=succeeded,
            )

    def get_cost_report(self) -> CostReport:
        """Return an aggregated CostReport across all requests recorded by this client."""
        return CostReport.from_metrics(self.metrics_history)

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

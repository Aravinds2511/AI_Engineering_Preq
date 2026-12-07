import json
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from ai_engineer_project.ai.config import LLMConfig


class LLMClientError(Exception):
    """Provider-agnostic exception raised when an LLM call fails."""


class LLMProviderError(LLMClientError):
    """Raised when the LLM provider fails to complete a request."""


class LLMTimeoutError(LLMProviderError):
    """Raised when an LLM provider request exceeds the configured timeout."""


class LLMRateLimitError(LLMProviderError):
    """Raised when the LLM provider rate limit is reached (HTTP 429)."""


class LLMAuthenticationError(LLMProviderError):
    """Raised when LLM provider authentication fails (HTTP 401)."""


class LLMConnectionError(LLMProviderError):
    """Raised when a network failure prevents reaching the LLM provider."""


class ToolCall(BaseModel):
    """Normalized tool invocation requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] | str


class LLMResponse(BaseModel):
    """Normalized response returned by LLM providers and LLMClient."""

    content: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    started_at: float | None = None
    completed_at: float | None = None
    duration_ms: float | None = None
    estimated_cost_usd: float | None = Field(
        default=None,
        description="Estimated request cost in USD; actual provider billing may differ.",
    )
    request_id: str | None = None
    prompt_name: str | None = None
    prompt_version: str | None = None
    cache_hit: bool = False
    tool_calls: list[ToolCall] = Field(default_factory=list)


class LLMRequestMetrics(BaseModel):
    """Latency, usage estimate, and provider metadata captured for an LLM request."""

    request_id: str | None = None
    prompt_name: str | None = None
    prompt_version: str | None = None
    provider: str
    model: str
    started_at: float
    completed_at: float
    duration_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = Field(
        default=None,
        description="Estimated request cost in USD; actual provider billing may differ.",
    )
    cache_hit: bool = False
    success: bool = True


class BaseLLMProvider(ABC):
    """Abstract base class for all LLM provider adapters."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def _resolve_timeout(self, timeout_seconds: float | None) -> float:
        """Return a validated timeout in seconds, falling back to config default."""
        if timeout_seconds is None:
            return self.config.timeout_seconds
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than 0.")
        return timeout_seconds

    @staticmethod
    def _compute_total_tokens(
        input_tokens: int | None,
        output_tokens: int | None,
        total_tokens: int | None = None,
    ) -> int | None:
        """Return provider total_tokens or compute it when both counts are available."""
        if total_tokens is not None:
            return total_tokens
        if input_tokens is not None and output_tokens is not None:
            return input_tokens + output_tokens
        return None

    @staticmethod
    def _build_messages(
        prompt: str,
        system_prompt: str | None = None,
    ) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return messages

    @staticmethod
    def _build_schema_system_prompt[T: BaseModel](
        response_schema: type[T],
        system_prompt: str | None = None,
    ) -> str:
        schema_json = json.dumps(response_schema.model_json_schema())
        schema_instruction = (
            "Respond only with a valid JSON object matching this JSON schema:\n"
            f"{schema_json}"
        )
        if system_prompt:
            return f"{system_prompt}\n\n{schema_instruction}"
        return schema_instruction

    @staticmethod
    def _build_repair_messages(
        messages: list[dict[str, str]],
        invalid_content: str,
        error: LLMClientError,
    ) -> list[dict[str, str]]:
        return [
            *messages,
            {"role": "assistant", "content": invalid_content},
            {
                "role": "user",
                "content": (
                    "Your previous response was invalid and failed validation:\n"
                    f"{error}\n\n"
                    "Please return ONLY a corrected, valid JSON object matching the schema."
                ),
            },
        ]

    @staticmethod
    def _parse_and_validate[T: BaseModel](
        content: str,
        response_schema: type[T],
    ) -> T:
        """Parse JSON text and validate it against a Pydantic schema."""
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise LLMClientError(f"LLM returned invalid JSON: {exc}") from exc

        try:
            return response_schema.model_validate(parsed)
        except ValidationError as exc:
            raise LLMClientError(
                f"LLM response failed {response_schema.__name__} validation: {exc}"
            ) from exc

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a prompt and return a normalized LLMResponse."""

    @abstractmethod
    def generate_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Send a list of role/content messages and return a normalized LLMResponse."""

    @abstractmethod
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
    ) -> T:
        """Send a prompt and return a validated Pydantic model instance."""

    @abstractmethod
    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Stream response text chunks as they arrive."""

    @abstractmethod
    def astream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Asynchronously stream response text chunks as they arrive."""

    @abstractmethod
    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Send a multi-turn conversation with tool definitions to the provider."""

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator

from pydantic import BaseModel, ValidationError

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


class LLMResponse(BaseModel):
    """Normalized response returned by LLM providers and LLMClient."""

    content: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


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
    ) -> LLMResponse:
        """Send a prompt and return a normalized LLMResponse."""

    @abstractmethod
    def generate_structured[T: BaseModel](
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
    ) -> T:
        """Send a prompt and return a validated Pydantic model instance."""

    @abstractmethod
    def stream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
    ) -> Iterator[str]:
        """Stream response text chunks as they arrive."""

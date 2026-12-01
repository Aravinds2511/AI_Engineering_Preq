from openai import OpenAI, OpenAIError
from pydantic import BaseModel

from ai_engineer_project.ai.config import LLMConfig


class LLMClientError(Exception):
    """Provider-agnostic exception raised when an LLM call fails."""


class LLMResponse(BaseModel):
    """Normalized response returned by LLMClient."""

    content: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class LLMClient:
    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_env()
        self._client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout_seconds,
        )

    def send_message(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """Send a prompt to the configured LLM and return a normalized response."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = self._client.chat.completions.create(
                model=self.config.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
            )
        except OpenAIError as exc:
            raise LLMClientError(f"LLM request failed: {exc}") from exc

        if not response.choices:
            raise LLMClientError("LLM returned no choices.")

        content = response.choices[0].message.content
        if content is None:
            raise LLMClientError("LLM returned empty message content.")

        return LLMResponse(
            content=content,
            model=response.model,
            prompt_tokens=response.usage.prompt_tokens if response.usage else None,
            completion_tokens=response.usage.completion_tokens if response.usage else None,
        )
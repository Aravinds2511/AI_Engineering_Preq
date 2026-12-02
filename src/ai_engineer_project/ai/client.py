import json

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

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

    def _create_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        response_format: dict[str, str] | None = None,
    ) -> tuple[str, str, int | None, int | None]:
        """Execute a provider chat completion and extract normalized fields."""
        kwargs: dict[str, object] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        try:
            response = self._client.chat.completions.create(**kwargs)  # type: ignore[call-overload]
        except OpenAIError as exc:
            raise LLMClientError(f"LLM request failed: {exc}") from exc

        if not response.choices:
            raise LLMClientError("LLM returned no choices.")

        content = response.choices[0].message.content
        if content is None:
            raise LLMClientError("LLM returned empty message content.")

        prompt_tokens = response.usage.prompt_tokens if response.usage else None
        completion_tokens = response.usage.completion_tokens if response.usage else None
        return content, response.model, prompt_tokens, completion_tokens

    def send_message(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """Send a prompt to the configured LLM and return a normalized response."""
        messages = self._build_messages(prompt=prompt, system_prompt=system_prompt)
        content, model, prompt_tokens, completion_tokens = self._create_completion(
            messages=messages,
            temperature=temperature,
        )
        return LLMResponse(
            content=content,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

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

    def generate_structured[T: BaseModel](
        self,
        prompt: str,
        response_schema: type[T],
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> T:
        """Send a prompt, request JSON output, and validate with one repair retry."""
        schema_json = json.dumps(response_schema.model_json_schema())
        schema_instruction = (
            "Respond only with a valid JSON object matching this JSON schema:\n"
            f"{schema_json}"
        )
        combined_system = (
            f"{system_prompt}\n\n{schema_instruction}"
            if system_prompt
            else schema_instruction
        )

        messages = self._build_messages(prompt=prompt, system_prompt=combined_system)
        content, _, _, _ = self._create_completion(
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
        )

        try:
            return self._parse_and_validate(content, response_schema)
        except LLMClientError as first_error:
            repair_messages = [
                *messages,
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": (
                        "Your previous response was invalid and failed validation:\n"
                        f"{first_error}\n\n"
                        "Please return ONLY a corrected, valid JSON object matching the schema."
                    ),
                },
            ]
            retry_content, _, _, _ = self._create_completion(
                messages=repair_messages,
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            try:
                return self._parse_and_validate(retry_content, response_schema)
            except LLMClientError as retry_error:
                raise LLMClientError(
                    f"LLM structured output failed after 1 repair retry: {retry_error}"
                ) from retry_error
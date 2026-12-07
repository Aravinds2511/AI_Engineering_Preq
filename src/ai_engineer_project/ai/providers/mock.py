from collections.abc import AsyncIterator, Iterator
from typing import Any

from pydantic import BaseModel

from ai_engineer_project.ai.providers.base import BaseLLMProvider, LLMResponse


class MockProvider(BaseLLMProvider):
    """Deterministic offline provider used as a safe fallback or for local testing."""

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
        self._resolve_timeout(timeout_seconds)
        return LLMResponse(
            content=f"[mock] {prompt}",
            provider="mock",
            model=model or "mock",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
        )

    def generate_messages(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self._resolve_timeout(timeout_seconds)
        last_content = messages[-1]["content"] if messages else ""
        return LLMResponse(
            content=f"[mock] {last_content}",
            provider="mock",
            model=model or "mock",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
        )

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
        self._resolve_timeout(timeout_seconds)
        schema = response_schema.model_json_schema()
        properties: dict[str, dict[str, Any]] = schema.get("properties", {})
        sample: dict[str, Any] = {}
        for field_name, field_info in properties.items():
            field_type = field_info.get("type")
            if field_name == "currency":
                sample[field_name] = "USD"
            elif field_type == "string":
                min_len = int(field_info.get("minLength", 1))
                sample[field_name] = "mock".ljust(min_len, "x")
            elif field_type in {"number", "integer"}:
                sample[field_name] = 0
            elif field_type == "boolean":
                sample[field_name] = False
            elif field_type == "array":
                sample[field_name] = []
            elif field_type == "object":
                sample[field_name] = {}
            else:
                sample[field_name] = "mock"
        return response_schema.model_validate(sample)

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
        self._resolve_timeout(timeout_seconds)
        yield from ("[mock] ", "fallback ", "response.")

    async def astream(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        timeout_seconds: float | None = None,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        self._resolve_timeout(timeout_seconds)
        for chunk in ("[mock] ", "fallback ", "response."):
            yield chunk

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        self._resolve_timeout(timeout_seconds)
        last_msg = messages[-1] if messages else {}
        if last_msg.get("role") == "tool":
            content = f"[mock] Result: {last_msg.get('content', '')}"
        else:
            content = "[mock] No tool call."
        return LLMResponse(
            content=content,
            provider="mock",
            model="mock",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
        )

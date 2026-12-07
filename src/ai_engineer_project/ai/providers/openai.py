import json
from collections.abc import AsyncIterator, Iterator
from typing import Any, cast

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    InternalServerError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from ai_engineer_project.ai.config import LLMConfig
from ai_engineer_project.ai.providers.base import (
    BaseLLMProvider,
    LLMAuthenticationError,
    LLMClientError,
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
    ToolCall,
)


class OpenAIProvider(BaseLLMProvider):
    """Provider adapter for OpenAI and OpenAI-compatible APIs."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self._client = OpenAI(
            api_key=self.config.api_key,
            base_url=self.config.base_url,
            timeout=self.config.timeout_seconds,
        )
        self._async_client: AsyncOpenAI | None = None

    def _get_async_client(self) -> AsyncOpenAI:
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout_seconds,
            )
        return self._async_client

    @staticmethod
    def _map_error(
        exc: Exception,
        timeout_seconds: float,
        *,
        streaming: bool = False,
    ) -> LLMProviderError:
        """Map raw OpenAI SDK errors into controlled, user-safe exceptions."""
        action = "streaming request" if streaming else "request"
        if isinstance(exc, (APITimeoutError, TimeoutError)):
            return LLMTimeoutError(
                f"LLM {action} timed out after {timeout_seconds} seconds."
            )
        if isinstance(exc, RateLimitError) or (
            isinstance(exc, APIStatusError) and exc.status_code == 429
        ):
            return LLMRateLimitError(
                "LLM provider rate limit reached. Please try again later."
            )
        if isinstance(exc, AuthenticationError) or (
            isinstance(exc, APIStatusError) and exc.status_code == 401
        ):
            return LLMAuthenticationError(
                "LLM provider authentication failed. Check your API key configuration."
            )
        if isinstance(exc, InternalServerError) or (
            isinstance(exc, APIStatusError) and exc.status_code >= 500
        ):
            return LLMProviderError(
                "LLM provider encountered a server error. Please try again later."
            )
        if isinstance(exc, APIConnectionError):
            return LLMConnectionError(
                "Failed to connect to the LLM provider due to a network error."
            )
        return LLMProviderError(f"LLM {action} failed due to a provider error.")

    def _create_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        response_format: dict[str, str] | None = None,
        timeout_seconds: float | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, str, int | None, int | None, int | None]:
        """Execute an OpenAI chat completion and extract normalized fields."""
        effective_timeout = self._resolve_timeout(timeout_seconds)
        effective_model = model or self.config.model
        kwargs: dict[str, object] = {
            "model": effective_model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if timeout_seconds is not None:
            kwargs["timeout"] = effective_timeout

        try:
            response = self._client.chat.completions.create(**kwargs)  # type: ignore[call-overload]
        except (OpenAIError, TimeoutError) as exc:
            raise self._map_error(exc, effective_timeout) from exc

        if not response.choices:
            raise LLMClientError("LLM returned no choices.")

        content = response.choices[0].message.content
        if content is None:
            raise LLMClientError("LLM returned empty message content.")

        input_tokens = response.usage.prompt_tokens if response.usage else None
        output_tokens = response.usage.completion_tokens if response.usage else None
        raw_total = getattr(response.usage, "total_tokens", None) if response.usage else None
        total_tokens = self._compute_total_tokens(input_tokens, output_tokens, raw_total)
        return content, response.model, input_tokens, output_tokens, total_tokens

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
        """Send a prompt to OpenAI and return a normalized LLMResponse."""
        messages = self._build_messages(prompt=prompt, system_prompt=system_prompt)
        return self.generate_messages(
            messages=messages,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            model=model,
            max_tokens=max_tokens,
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
        """Send a list of messages to OpenAI and return a normalized LLMResponse."""
        content, resolved_model, input_tokens, output_tokens, total_tokens = (
            self._create_completion(
                messages=messages,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                model=model,
                max_tokens=max_tokens,
            )
        )
        return LLMResponse(
            content=content,
            provider="openai",
            model=resolved_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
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
        """Send a prompt, request JSON output, and validate with one repair retry."""
        combined_system = self._build_schema_system_prompt(
            response_schema=response_schema,
            system_prompt=system_prompt,
        )
        messages = self._build_messages(prompt=prompt, system_prompt=combined_system)
        content, _, _, _, _ = self._create_completion(
            messages=messages,
            temperature=temperature,
            response_format={"type": "json_object"},
            timeout_seconds=timeout_seconds,
            model=model,
            max_tokens=max_tokens,
        )

        try:
            return self._parse_and_validate(content, response_schema)
        except LLMClientError as first_error:
            repair_messages = self._build_repair_messages(
                messages=messages,
                invalid_content=content,
                error=first_error,
            )
            retry_content, _, _, _, _ = self._create_completion(
                messages=repair_messages,
                temperature=temperature,
                response_format={"type": "json_object"},
                timeout_seconds=timeout_seconds,
                model=model,
                max_tokens=max_tokens,
            )
            try:
                return self._parse_and_validate(retry_content, response_schema)
            except LLMClientError as retry_error:
                raise LLMClientError(
                    f"LLM structured output failed after 1 repair retry: {retry_error}"
                ) from retry_error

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
        """Stream response text chunks from OpenAI as they arrive."""
        effective_timeout = self._resolve_timeout(timeout_seconds)
        effective_model = model or self.config.model
        messages = self._build_messages(prompt=prompt, system_prompt=system_prompt)
        kwargs: dict[str, object] = {
            "model": effective_model,
            "messages": cast(list[ChatCompletionMessageParam], messages),
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if timeout_seconds is not None:
            kwargs["timeout"] = effective_timeout
        try:
            stream = self._client.chat.completions.create(**kwargs)  # type: ignore[call-overload]
            for chunk in stream:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except (OpenAIError, TimeoutError) as exc:
            raise self._map_error(exc, effective_timeout, streaming=True) from exc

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
        """Asynchronously stream response text chunks from OpenAI as they arrive."""
        effective_timeout = self._resolve_timeout(timeout_seconds)
        effective_model = model or self.config.model
        messages = self._build_messages(prompt=prompt, system_prompt=system_prompt)
        kwargs: dict[str, object] = {
            "model": effective_model,
            "messages": cast(list[ChatCompletionMessageParam], messages),
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if timeout_seconds is not None:
            kwargs["timeout"] = effective_timeout
        try:
            client = self._get_async_client()
            stream = await client.chat.completions.create(**kwargs)  # type: ignore[call-overload]
            async for chunk in stream:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content
                if content:
                    yield content
        except (OpenAIError, TimeoutError) as exc:
            raise self._map_error(exc, effective_timeout, streaming=True) from exc

    @staticmethod
    def _normalize_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ensure assistant tool_call arguments are JSON strings for OpenAI."""
        normalized: list[dict[str, Any]] = []
        for msg in messages:
            tool_calls = msg.get("tool_calls")
            if msg.get("role") == "assistant" and tool_calls:
                fixed_calls = []
                for tc in tool_calls:
                    fn = dict(tc.get("function") or {})
                    args = fn.get("arguments")
                    if isinstance(args, dict):
                        fn["arguments"] = json.dumps(args)
                    fixed_calls.append({**tc, "function": fn})
                normalized.append({**msg, "tool_calls": fixed_calls})
            else:
                normalized.append(msg)
        return normalized

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.0,
        timeout_seconds: float | None = None,
    ) -> LLMResponse:
        """Send a multi-turn conversation with tool definitions to OpenAI."""
        effective_timeout = self._resolve_timeout(timeout_seconds)
        kwargs: dict[str, object] = {
            "model": self.config.model,
            "messages": self._normalize_tool_messages(messages),
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
        if timeout_seconds is not None:
            kwargs["timeout"] = effective_timeout

        try:
            response = self._client.chat.completions.create(**kwargs)  # type: ignore[call-overload]
        except (OpenAIError, TimeoutError) as exc:
            raise self._map_error(exc, effective_timeout) from exc

        if not response.choices:
            raise LLMClientError("LLM returned no choices.")

        message = response.choices[0].message
        raw_tool_calls = getattr(message, "tool_calls", None) or []
        tool_calls = [
            ToolCall(
                id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments,
            )
            for tc in raw_tool_calls
        ]
        content = message.content or ""
        input_tokens = response.usage.prompt_tokens if response.usage else None
        output_tokens = response.usage.completion_tokens if response.usage else None
        raw_total = getattr(response.usage, "total_tokens", None) if response.usage else None
        total_tokens = self._compute_total_tokens(input_tokens, output_tokens, raw_total)
        return LLMResponse(
            content=content,
            provider="openai",
            model=response.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            tool_calls=tool_calls,
        )

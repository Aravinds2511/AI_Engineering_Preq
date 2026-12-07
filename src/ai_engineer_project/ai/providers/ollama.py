import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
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

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


class OllamaProvider(BaseLLMProvider):
    """Provider adapter for Ollama's native /api/chat REST API."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        raw_base = (self.config.base_url or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
        # Normalize if user configured an OpenAI-style /v1 suffix in .env
        self._base_url = raw_base.removesuffix("/v1")

    @staticmethod
    def _map_error(
        exc: Exception,
        timeout_seconds: float,
        *,
        streaming: bool = False,
    ) -> LLMProviderError:
        """Map raw httpx/network errors into controlled, user-safe exceptions."""
        action = "streaming request" if streaming else "request"
        if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
            return LLMTimeoutError(
                f"LLM {action} timed out after {timeout_seconds} seconds."
            )
        if isinstance(exc, httpx.HTTPStatusError):
            status_code = exc.response.status_code
            if status_code == 429:
                return LLMRateLimitError(
                    "LLM provider rate limit reached. Please try again later."
                )
            if status_code == 401:
                return LLMAuthenticationError(
                    "LLM provider authentication failed. Check your API key configuration."
                )
            if status_code >= 500:
                return LLMProviderError(
                    "LLM provider encountered a server error. Please try again later."
                )
            return LLMProviderError(f"LLM {action} failed due to a provider error.")
        if isinstance(exc, httpx.TransportError):
            return LLMConnectionError(
                "Failed to connect to the LLM provider due to a network error."
            )
        return LLMProviderError(f"LLM {action} failed due to a provider error.")

    def _headers(self) -> dict[str, str]:
        if self.config.api_key and self.config.api_key != "ollama":
            return {"Authorization": f"Bearer {self.config.api_key}"}
        return {}

    def _chat_request(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        response_format: dict[str, object] | None = None,
        timeout_seconds: float | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, str, int | None, int | None, int | None]:
        """Execute a non-streaming /api/chat request against Ollama."""
        effective_timeout = self._resolve_timeout(timeout_seconds)
        effective_model = model or self.config.model
        options: dict[str, object] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        payload: dict[str, object] = {
            "model": effective_model,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if response_format is not None:
            payload["format"] = response_format

        try:
            with httpx.Client(timeout=effective_timeout) as client:
                response = client.post(
                    f"{self._base_url}/api/chat",
                    json=payload,
                    headers=self._headers(),
                )
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, TimeoutError) as exc:
            raise self._map_error(exc, effective_timeout) from exc
        except ValueError as exc:
            raise LLMProviderError("LLM provider returned invalid JSON payload.") from exc

        message = data.get("message") or {}
        content = message.get("content")
        if content is None:
            raise LLMClientError("LLM returned empty message content.")

        model_name = str(data.get("model") or self.config.model)
        input_tokens = data.get("prompt_eval_count")
        output_tokens = data.get("eval_count")
        total_tokens = self._compute_total_tokens(input_tokens, output_tokens)
        return content, model_name, input_tokens, output_tokens, total_tokens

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
        """Send a prompt to Ollama and return a normalized LLMResponse."""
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
        """Send a list of messages to Ollama and return a normalized LLMResponse."""
        content, resolved_model, input_tokens, output_tokens, total_tokens = (
            self._chat_request(
                messages=messages,
                temperature=temperature,
                timeout_seconds=timeout_seconds,
                model=model,
                max_tokens=max_tokens,
            )
        )
        return LLMResponse(
            content=content,
            provider="ollama",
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
        """Send a prompt to Ollama with JSON schema format and validate with 1 repair retry."""
        combined_system = self._build_schema_system_prompt(
            response_schema=response_schema,
            system_prompt=system_prompt,
        )
        schema_dict = response_schema.model_json_schema()
        messages = self._build_messages(prompt=prompt, system_prompt=combined_system)
        content, _, _, _, _ = self._chat_request(
            messages=messages,
            temperature=temperature,
            response_format=schema_dict,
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
            retry_content, _, _, _, _ = self._chat_request(
                messages=repair_messages,
                temperature=temperature,
                response_format=schema_dict,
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
        """Stream response text chunks from Ollama's /api/chat endpoint."""
        effective_timeout = self._resolve_timeout(timeout_seconds)
        effective_model = model or self.config.model
        messages = self._build_messages(prompt=prompt, system_prompt=system_prompt)
        options: dict[str, object] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        payload: dict[str, object] = {
            "model": effective_model,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        try:
            with (
                httpx.Client(timeout=effective_timeout) as client,
                client.stream(
                    "POST",
                    f"{self._base_url}/api/chat",
                    json=payload,
                    headers=self._headers(),
                ) as response,
            ):
                response.raise_for_status()
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    content = (data.get("message") or {}).get("content")
                    if content:
                        yield content
                    if data.get("done") is True:
                        break
        except (httpx.HTTPError, TimeoutError) as exc:
            raise self._map_error(exc, effective_timeout, streaming=True) from exc
        except ValueError as exc:
            raise LLMProviderError(
                "LLM streaming response contained invalid JSON."
            ) from exc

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
        """Asynchronously stream response text chunks from Ollama's /api/chat endpoint."""
        effective_timeout = self._resolve_timeout(timeout_seconds)
        effective_model = model or self.config.model
        messages = self._build_messages(prompt=prompt, system_prompt=system_prompt)
        options: dict[str, object] = {"temperature": temperature}
        if max_tokens is not None:
            options["num_predict"] = max_tokens
        payload: dict[str, object] = {
            "model": effective_model,
            "messages": messages,
            "stream": True,
            "options": options,
        }
        try:
            async with (
                httpx.AsyncClient(timeout=effective_timeout) as client,
                client.stream(
                    "POST",
                    f"{self._base_url}/api/chat",
                    json=payload,
                    headers=self._headers(),
                ) as response,
            ):
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    content = (data.get("message") or {}).get("content")
                    if content:
                        yield content
                    if data.get("done") is True:
                        break
        except (httpx.HTTPError, TimeoutError) as exc:
            raise self._map_error(exc, effective_timeout, streaming=True) from exc
        except ValueError as exc:
            raise LLMProviderError(
                "LLM streaming response contained invalid JSON."
            ) from exc

    @staticmethod
    def _normalize_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ensure assistant tool_call arguments are dicts for Ollama's /api/chat."""
        normalized: list[dict[str, Any]] = []
        for msg in messages:
            tool_calls = msg.get("tool_calls")
            if msg.get("role") == "assistant" and tool_calls:
                fixed_calls = []
                for tc in tool_calls:
                    fn = dict(tc.get("function") or {})
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            fn["arguments"] = json.loads(args)
                        except json.JSONDecodeError:
                            fn["arguments"] = {}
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
        """Send a multi-turn conversation with tool definitions to Ollama."""
        effective_timeout = self._resolve_timeout(timeout_seconds)
        payload: dict[str, object] = {
            "model": self.config.model,
            "messages": self._normalize_tool_messages(messages),
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = tools

        try:
            with httpx.Client(timeout=effective_timeout) as client:
                response = client.post(
                    f"{self._base_url}/api/chat",
                    json=payload,
                    headers=self._headers(),
                )
                response.raise_for_status()
                data = response.json()
        except (httpx.HTTPError, TimeoutError) as exc:
            raise self._map_error(exc, effective_timeout) from exc
        except ValueError as exc:
            raise LLMProviderError("LLM provider returned invalid JSON payload.") from exc

        message = data.get("message") or {}
        raw_tool_calls = message.get("tool_calls") or []
        tool_calls = [
            ToolCall(
                id=str(tc.get("id") or f"ollama_call_{idx}"),
                name=tc["function"]["name"],
                arguments=tc["function"]["arguments"],
            )
            for idx, tc in enumerate(raw_tool_calls)
        ]
        content = message.get("content") or ""
        model_name = str(data.get("model") or self.config.model)
        input_tokens = data.get("prompt_eval_count")
        output_tokens = data.get("eval_count")
        total_tokens = self._compute_total_tokens(input_tokens, output_tokens)
        return LLMResponse(
            content=content,
            provider="ollama",
            model=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            tool_calls=tool_calls,
        )

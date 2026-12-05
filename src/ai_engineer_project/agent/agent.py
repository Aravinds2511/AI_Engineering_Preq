import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any

from ai_engineer_project.agent.tools import (
    BaseTool,
    CalculatorTool,
    LookupTool,
    ToolExecutionError,
    ToolValidationError,
)
from ai_engineer_project.ai import LLMClient

DEFAULT_MAX_TOOL_CALLS = 5
DEFAULT_TOOL_TIMEOUT_SECONDS = 10.0


class Agent:
    """Connects an LLMClient gateway with typed, application-executed tools."""

    def __init__(
        self,
        tools: Sequence[BaseTool[Any]] | None = None,
        llm_client: LLMClient | None = None,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        tool_timeout_seconds: float = DEFAULT_TOOL_TIMEOUT_SECONDS,
    ) -> None:
        if max_tool_calls <= 0:
            raise ValueError("max_tool_calls must be greater than 0.")
        if tool_timeout_seconds <= 0:
            raise ValueError("tool_timeout_seconds must be greater than 0.")

        registered: list[BaseTool[Any]] = (
            list(tools) if tools is not None else [CalculatorTool(), LookupTool()]
        )
        self._tools: dict[str, BaseTool[Any]] = {tool.name: tool for tool in registered}
        self._llm_client = llm_client
        self.max_tool_calls = max_tool_calls
        self.tool_timeout_seconds = tool_timeout_seconds
        self.last_tool_calls: list[dict[str, Any]] = []

    @property
    def tools(self) -> dict[str, BaseTool[Any]]:
        """Return registered tools keyed by tool name."""
        return dict(self._tools)

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return tool schemas formatted for LLM tool-calling APIs."""
        return [tool.to_tool_definition() for tool in self._tools.values()]

    def execute_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | str,
        timeout_seconds: float | None = None,
    ) -> Any:
        """Validate arguments and execute a registered tool with a timeout."""
        tool = self._tools.get(tool_name)
        if tool is None:
            raise ToolExecutionError(f"Unknown tool '{tool_name}'.")

        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self.tool_timeout_seconds
        )
        if effective_timeout <= 0:
            raise ValueError("timeout_seconds must be greater than 0.")

        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(tool.execute, arguments)
        try:
            return future.result(timeout=effective_timeout)
        except FuturesTimeoutError as exc:
            future.cancel()
            raise ToolExecutionError(
                f"Tool '{tool_name}' timed out after {effective_timeout} seconds."
            ) from exc
        except (ToolValidationError, ToolExecutionError):
            raise
        except Exception as exc:
            raise ToolExecutionError(f"Tool '{tool_name}' failed: {exc}") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def run(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
        tool_timeout_seconds: float | None = None,
    ) -> str:
        """Run the tool-calling loop with call limits, timeouts, and safe error handling."""
        effective_max_calls = (
            max_tool_calls if max_tool_calls is not None else self.max_tool_calls
        )
        if effective_max_calls <= 0:
            raise ValueError("max_tool_calls must be greater than 0.")

        effective_max_iterations = (
            max_iterations if max_iterations is not None else effective_max_calls + 1
        )
        if effective_max_iterations <= 0:
            raise ValueError("max_iterations must be greater than 0.")

        effective_timeout = (
            tool_timeout_seconds
            if tool_timeout_seconds is not None
            else self.tool_timeout_seconds
        )
        if effective_timeout <= 0:
            raise ValueError("tool_timeout_seconds must be greater than 0.")

        llm_client = self._llm_client or LLMClient()
        self._llm_client = llm_client
        self.last_tool_calls = []

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        tool_definitions = self.get_tool_definitions()
        tool_calls_executed = 0

        for _ in range(effective_max_iterations):
            response = llm_client.chat_with_tools(
                messages=messages,
                tools=tool_definitions,
            )
            if not response.tool_calls:
                return response.content

            messages.append(
                {
                    "role": "assistant",
                    "content": response.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": (
                                    tc.arguments
                                    if isinstance(tc.arguments, str)
                                    else json.dumps(tc.arguments)
                                ),
                            },
                        }
                        for tc in response.tool_calls
                    ],
                }
            )

            for tc in response.tool_calls:
                if tool_calls_executed >= effective_max_calls:
                    raise ToolExecutionError(
                        f"Agent reached maximum tool call limit ({effective_max_calls})."
                    )

                tool_calls_executed += 1
                try:
                    result: Any = self.execute_tool(
                        tc.name,
                        tc.arguments,
                        timeout_seconds=effective_timeout,
                    )
                except (ToolValidationError, ToolExecutionError) as exc:
                    result = {"error": str(exc)}

                self.last_tool_calls.append(
                    {"name": tc.name, "arguments": tc.arguments, "result": result}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(result),
                    }
                )

        raise ToolExecutionError("Agent exceeded maximum tool-calling iterations.")

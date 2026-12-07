import json
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Any, Literal

from pydantic import BaseModel, Field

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


class AgentObservation(BaseModel):
    """Single inspectable tool execution observation recorded during an agent run."""

    iteration: int
    tool_name: str
    arguments: dict[str, Any] | str
    output: Any = None
    error: str | None = None
    duration_ms: float


class AgentState(BaseModel):
    """Inspectable execution state for an Agent run."""

    goal: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    observations: list[AgentObservation] = Field(default_factory=list)
    iterations: int = 0
    tool_calls_made: int = 0
    stop_reason: Literal[
        "running",
        "completed",
        "max_iterations",
        "max_tool_calls",
    ] = "running"
    final_answer: str | None = None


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
        self.last_state: AgentState | None = None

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
        state = self.run_with_state(
            prompt=prompt,
            system_prompt=system_prompt,
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
            tool_timeout_seconds=tool_timeout_seconds,
        )
        return state.final_answer or ""

    def run_with_state(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
        tool_timeout_seconds: float | None = None,
    ) -> AgentState:
        """Run the tool-calling loop and return the inspectable AgentState."""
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

        initial_messages: list[dict[str, Any]] = []
        if system_prompt:
            initial_messages.append({"role": "system", "content": system_prompt})
        initial_messages.append({"role": "user", "content": prompt})

        state = AgentState(goal=prompt, messages=initial_messages)
        messages = state.messages
        self.last_state = state

        tool_definitions = self.get_tool_definitions()

        for iteration in range(1, effective_max_iterations + 1):
            state.iterations = iteration
            response = llm_client.chat_with_tools(
                messages=messages,
                tools=tool_definitions,
            )
            if not response.tool_calls:
                messages.append({"role": "assistant", "content": response.content})
                state.stop_reason = "completed"
                state.final_answer = response.content
                return state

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
                if state.tool_calls_made >= effective_max_calls:
                    state.stop_reason = "max_tool_calls"
                    raise ToolExecutionError(
                        f"Agent reached maximum tool call limit ({effective_max_calls})."
                    )

                state.tool_calls_made += 1
                tool_started = time.perf_counter()
                error_msg: str | None = None
                try:
                    result: Any = self.execute_tool(
                        tc.name,
                        tc.arguments,
                        timeout_seconds=effective_timeout,
                    )
                except (ToolValidationError, ToolExecutionError) as exc:
                    error_msg = str(exc)
                    result = {"error": error_msg}

                duration_ms = round((time.perf_counter() - tool_started) * 1000, 3)
                state.observations.append(
                    AgentObservation(
                        iteration=iteration,
                        tool_name=tc.name,
                        arguments=tc.arguments,
                        output=None if error_msg else result,
                        error=error_msg,
                        duration_ms=duration_ms,
                    )
                )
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

        state.stop_reason = "max_iterations"
        raise ToolExecutionError("Agent exceeded maximum tool-calling iterations.")

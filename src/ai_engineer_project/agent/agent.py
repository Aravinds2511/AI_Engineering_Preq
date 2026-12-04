import json
from collections.abc import Sequence
from typing import Any

from ai_engineer_project.agent.tools import (
    BaseTool,
    CalculatorTool,
    ToolExecutionError,
    ToolValidationError,
)
from ai_engineer_project.ai import LLMClient


class Agent:
    """Connects an LLMClient gateway with typed, application-executed tools."""

    def __init__(
        self,
        tools: Sequence[BaseTool[Any]] | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        registered = list(tools) if tools is not None else [CalculatorTool()]
        self._tools: dict[str, BaseTool[Any]] = {tool.name: tool for tool in registered}
        self._llm_client = llm_client
        self.last_tool_calls: list[dict[str, Any]] = []

    @property
    def tools(self) -> dict[str, BaseTool[Any]]:
        """Return registered tools keyed by tool name."""
        return dict(self._tools)

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return tool schemas formatted for LLM tool-calling APIs."""
        return [tool.to_tool_definition() for tool in self._tools.values()]

    def execute_tool(self, tool_name: str, arguments: dict[str, Any] | str) -> Any:
        """Validate arguments and execute a registered tool by name."""
        tool = self._tools.get(tool_name)
        if tool is None:
            raise ToolExecutionError(f"Unknown tool '{tool_name}'.")
        return tool.execute(arguments)

    def run(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_iterations: int = 5,
    ) -> str:
        """Run the tool-calling loop: LLM requests tool -> app executes -> LLM answers."""
        if max_iterations <= 0:
            raise ValueError("max_iterations must be greater than 0.")

        llm_client = self._llm_client or LLMClient()
        self._llm_client = llm_client
        self.last_tool_calls = []

        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        tool_definitions = self.get_tool_definitions()

        for _ in range(max_iterations):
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
                try:
                    result: Any = self.execute_tool(tc.name, tc.arguments)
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

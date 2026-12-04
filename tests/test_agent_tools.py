import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from ai_engineer_project.agent import (
    Agent,
    BaseTool,
    CalculatorArgs,
    CalculatorTool,
    ToolExecutionError,
    ToolValidationError,
)
from ai_engineer_project.ai import LLMClient, LLMConfig


def test_calculator_tool_schema_and_openai_definition() -> None:
    """Verify CalculatorTool exposes name, description, JSON schema parameters, and definition."""
    tool = CalculatorTool()
    assert isinstance(tool, BaseTool)
    assert tool.name == "calculator"
    assert "arithmetic" in tool.description.lower()

    schema = tool.parameters
    assert schema["type"] == "object"
    assert set(schema["required"]) == {"operation", "a", "b"}
    assert set(schema["properties"]["operation"]["enum"]) == {
        "add",
        "subtract",
        "multiply",
        "divide",
    }

    definition = tool.to_tool_definition()
    assert definition == {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": tool.description,
            "parameters": schema,
        },
    }


@pytest.mark.parametrize(
    ("raw_args", "expected"),
    [
        ({"operation": "add", "a": 10, "b": 5}, 15.0),
        ({"operation": "subtract", "a": 10, "b": 5}, 5.0),
        ({"operation": "multiply", "a": 10, "b": 5}, 50.0),
        ({"operation": "divide", "a": 10, "b": 5}, 2.0),
        ('{"operation": "add", "a": 2.5, "b": 3.5}', 6.0),
        (CalculatorArgs(operation="multiply", a=3, b=4), 12.0),
    ],
)
def test_calculator_tool_execute_valid_inputs(raw_args, expected: float) -> None:
    """Verify CalculatorTool validates dict, JSON string, and model inputs and executes."""
    tool = CalculatorTool()
    assert tool.execute(raw_args) == {"result": expected}


@pytest.mark.parametrize(
    "bad_args",
    [
        {"operation": "power", "a": 2, "b": 3},
        {"operation": "add", "a": 2},
        {"operation": "add", "a": "not-a-number", "b": 3},
        {"operation": "divide", "a": 10, "b": 0},
        "{not valid json",
    ],
)
def test_calculator_tool_rejects_invalid_arguments(bad_args) -> None:
    """Verify Pydantic validation and JSON parsing raise ToolValidationError."""
    tool = CalculatorTool()
    with pytest.raises(ToolValidationError):
        tool.execute(bad_args)


def test_agent_registers_tools_and_executes_by_name() -> None:
    """Verify Agent builds LLM tool definitions and dispatches validated tool calls."""
    agent = Agent()
    definitions = agent.get_tool_definitions()
    assert len(definitions) == 1
    assert definitions[0]["function"]["name"] == "calculator"

    result = agent.execute_tool("calculator", '{"operation": "divide", "a": 9, "b": 3}')
    assert result == {"result": 3.0}

    with pytest.raises(ToolExecutionError, match="Unknown tool"):
        agent.execute_tool("nonexistent", {})


def test_agent_run_executes_calculator_and_returns_final_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full flow: user question -> LLM tool call -> app executes -> LLM final answer."""
    first_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_1",
                            function=SimpleNamespace(
                                name="calculator",
                                arguments='{"operation": "multiply", "a": 25, "b": 4}',
                            ),
                        )
                    ],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30),
    )
    second_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="25 × 4 = 100",
                    tool_calls=None,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=40, completion_tokens=8, total_tokens=48),
    )
    mock_create = MagicMock(side_effect=[first_completion, second_completion])
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    client = LLMClient(
        config=LLMConfig(
            _env_file=None,  # type: ignore[call-arg]
            provider="openai",
            fallback_provider=None,
            api_key="test-key",
            model="gpt-4o-mini",
        )
    )
    agent = Agent(llm_client=client)

    answer = agent.run("What is 25 × 4?")
    assert answer == "25 × 4 = 100"
    assert len(agent.last_tool_calls) == 1
    assert agent.last_tool_calls[0]["name"] == "calculator"
    assert agent.last_tool_calls[0]["result"] == {"result": 100.0}

    assert mock_create.call_count == 2
    second_call_messages = mock_create.call_args_list[1].kwargs["messages"]
    tool_msg = second_call_messages[-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_1"
    assert json.loads(tool_msg["content"]) == {"result": 100.0}


def test_agent_run_with_ollama_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Agent works with Ollama's /api/chat tool_calls response format."""
    responses = iter(
        [
            {
                "model": "llama3.2:3b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "calculator",
                                "arguments": {"operation": "multiply", "a": 25, "b": 4},
                            }
                        }
                    ],
                },
                "prompt_eval_count": 15,
                "eval_count": 8,
            },
            {
                "model": "llama3.2:3b",
                "message": {"role": "assistant", "content": "25 × 4 = 100"},
                "prompt_eval_count": 30,
                "eval_count": 6,
            },
        ]
    )

    captured_payloads: list[dict] = []

    def fake_post(self, url: str, json: dict, headers: dict):
        captured_payloads.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url), json=next(responses))

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    client = LLMClient(
        config=LLMConfig(
            _env_file=None,  # type: ignore[call-arg]
            provider="ollama",
            fallback_provider=None,
            api_key="ollama",
            model="llama3.2:3b",
        )
    )
    agent = Agent(llm_client=client)
    assert agent.run("What is 25 × 4?") == "25 × 4 = 100"
    assert agent.last_tool_calls[0]["result"] == {"result": 100.0}
    second_turn_args = captured_payloads[1]["messages"][1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(second_turn_args, dict)


def test_agent_run_sends_tool_error_back_and_enforces_max_iterations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid tool args send an error payload back and max_iterations is enforced."""
    bad_tool_call = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_err",
                            function=SimpleNamespace(
                                name="calculator",
                                arguments='{"operation": "divide", "a": 10, "b": 0}',
                            ),
                        )
                    ],
                )
            )
        ],
        usage=None,
    )
    final_answer = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Cannot divide by zero.", tool_calls=None)
            )
        ],
        usage=None,
    )
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = [bad_tool_call, final_answer]
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    client = LLMClient(
        config=LLMConfig(
            _env_file=None,  # type: ignore[call-arg]
            provider="openai",
            fallback_provider=None,
            api_key="test-key",
            model="gpt-4o-mini",
        )
    )
    agent = Agent(llm_client=client)
    assert agent.run("What is 10 / 0?") == "Cannot divide by zero."
    assert "error" in agent.last_tool_calls[0]["result"]

    mock_openai_instance.chat.completions.create.side_effect = None
    mock_openai_instance.chat.completions.create.return_value = bad_tool_call
    with pytest.raises(ToolExecutionError, match="maximum tool-calling iterations"):
        agent.run("Loop forever", max_iterations=2)


def test_agent_run_answers_normal_question_directly_without_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify normal questions without tool_calls return a direct answer in 1 LLM call."""
    direct_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Paris is the capital of France.",
                    tool_calls=None,
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=7, total_tokens=17),
    )
    mock_create = MagicMock(return_value=direct_completion)
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    client = LLMClient(
        config=LLMConfig(
            _env_file=None,  # type: ignore[call-arg]
            provider="openai",
            fallback_provider=None,
            api_key="test-key",
            model="gpt-4o-mini",
        )
    )
    agent = Agent(llm_client=client)

    answer = agent.run("What is the capital of France?")
    assert answer == "Paris is the capital of France."
    assert agent.last_tool_calls == []
    assert mock_create.call_count == 1

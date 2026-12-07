import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import BaseModel

from ai_engineer_project.agent import (
    DOCUMENTS,
    Agent,
    BaseTool,
    CalculatorArgs,
    CalculatorTool,
    LookupTool,
    ToolExecutionError,
    ToolValidationError,
    search,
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
    assert {d["function"]["name"] for d in definitions} == {"calculator", "lookup"}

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


def test_lookup_search_matches_and_no_match_message() -> None:
    """Verify search() returns matching documents and a clear message when none match."""
    res = search("FASTAPI")
    assert res == {"matches": {"fastapi": "FastAPI is a Python web framework."}}

    # Matches across both key and value
    python_res = search("python")
    assert set(python_res["matches"]) == {"python", "fastapi"}

    missing = search("rust")
    assert missing == {
        "matches": {},
        "message": "No matching documents found for 'rust'.",
    }

    blank = search("   ")
    assert blank == {
        "matches": {},
        "message": "Please provide a non-empty search query.",
    }


def test_lookup_dataset_is_read_only_and_tool_validates_args() -> None:
    """Verify DOCUMENTS cannot be mutated and LookupTool validates arguments."""
    with pytest.raises(TypeError):
        DOCUMENTS["rust"] = "Systems language."  # type: ignore[index]

    tool = LookupTool()
    assert tool.name == "lookup"
    assert tool.execute({"query": "postgresql"}) == {
        "matches": {"postgresql": "PostgreSQL is a relational database."}
    }
    assert tool.execute('{"query": "unknown"}') == {
        "matches": {},
        "message": "No matching documents found for 'unknown'.",
    }

    with pytest.raises(ToolValidationError):
        tool.execute({"query": "   "})

    agent = Agent()
    assert agent.execute_tool("lookup", {"query": "fastapi"}) == {
        "matches": {"fastapi": "FastAPI is a Python web framework."}
    }


def test_agent_run_uses_lookup_tool_and_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Agent.run lets the LLM call lookup, executes it, and returns the final answer."""
    first_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_lookup_1",
                            function=SimpleNamespace(
                                name="lookup",
                                arguments='{"query": "fastapi"}',
                            ),
                        )
                    ],
                )
            )
        ],
        usage=None,
    )
    second_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="FastAPI is a Python web framework.",
                    tool_calls=None,
                )
            )
        ],
        usage=None,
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

    answer = agent.run("What is FastAPI?")
    assert answer == "FastAPI is a Python web framework."
    assert len(agent.last_tool_calls) == 1
    assert agent.last_tool_calls[0]["name"] == "lookup"
    assert agent.last_tool_calls[0]["result"] == {
        "matches": {"fastapi": "FastAPI is a Python web framework."}
    }

    sent_tools = {t["function"]["name"] for t in mock_create.call_args_list[0].kwargs["tools"]}
    assert sent_tools == {"calculator", "lookup"}
    tool_msg = mock_create.call_args_list[1].kwargs["messages"][-1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["name"] == "lookup"
    assert json.loads(tool_msg["content"]) == {
        "matches": {"fastapi": "FastAPI is a Python web framework."}
    }


def test_agent_defaults_and_max_tool_calls_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default limits (5 calls, 10s timeout) and stop when max_tool_calls is hit."""
    default_agent = Agent()
    assert default_agent.max_tool_calls == 5
    assert default_agent.tool_timeout_seconds == 10.0

    repeated_tool_call = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_loop",
                            function=SimpleNamespace(
                                name="calculator",
                                arguments='{"operation": "add", "a": 1, "b": 1}',
                            ),
                        )
                    ],
                )
            )
        ],
        usage=None,
    )
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.return_value = repeated_tool_call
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

    with pytest.raises(ToolExecutionError, match="maximum tool call limit \\(5\\)"):
        agent.run("Keep adding forever")
    assert len(agent.last_tool_calls) == 5


def test_agent_handles_tool_timeout_and_runtime_error_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify slow tools time out cleanly and tool exceptions don't crash Agent.run."""

    class EmptyArgs(BaseModel):
        pass

    class SlowTool(BaseTool[EmptyArgs]):
        name = "slow_tool"
        description = "Sleeps past timeout."
        args_schema = EmptyArgs

        def run(self, args: EmptyArgs) -> dict[str, str]:
            time.sleep(0.3)
            return {"status": "done"}

    class BrokenTool(BaseTool[EmptyArgs]):
        name = "broken_tool"
        description = "Raises an unexpected error."
        args_schema = EmptyArgs

        def run(self, args: EmptyArgs) -> dict[str, str]:
            raise RuntimeError("boom")

    first_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_slow",
                            function=SimpleNamespace(name="slow_tool", arguments="{}"),
                        ),
                        SimpleNamespace(
                            id="call_broken",
                            function=SimpleNamespace(name="broken_tool", arguments="{}"),
                        ),
                    ],
                )
            )
        ],
        usage=None,
    )
    second_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Handled both tool errors safely.",
                    tool_calls=None,
                )
            )
        ],
        usage=None,
    )
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = [
        first_completion,
        second_completion,
    ]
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
    agent = Agent(
        tools=[SlowTool(), BrokenTool()],
        llm_client=client,
        tool_timeout_seconds=0.05,
    )

    answer = agent.run("Run slow and broken tools")
    assert answer == "Handled both tool errors safely."
    assert len(agent.last_tool_calls) == 2
    assert "timed out after 0.05 seconds" in agent.last_tool_calls[0]["result"]["error"]
    assert agent.last_tool_calls[1]["result"] == {"error": "Tool 'broken_tool' failed: boom"}



def test_agent_inspectable_state_tracks_goal_messages_and_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    tool_calls=[
                        SimpleNamespace(
                            id="call_calc",
                            function=SimpleNamespace(
                                name="calculator",
                                arguments='{"operation": "add", "a": 4, "b": 5}',
                            ),
                        )
                    ],
                )
            )
        ],
        usage=None,
    )
    second_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="The sum is 9.",
                    tool_calls=None,
                )
            )
        ],
        usage=None,
    )
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = [
        first_completion,
        second_completion,
    ]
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
    state = agent.run_with_state("What is 4 + 5?")

    assert agent.last_state is state
    assert state.goal == "What is 4 + 5?"
    assert state.stop_reason == "completed"
    assert state.final_answer == "The sum is 9."
    assert state.iterations == 2
    assert state.tool_calls_made == 1
    assert len(state.observations) == 1
    assert state.observations[0].tool_name == "calculator"
    assert state.observations[0].output == {"result": 9.0}
    assert state.observations[0].error is None
    assert state.messages[-1] == {"role": "assistant", "content": "The sum is 9."}

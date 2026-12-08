import logging
from pathlib import Path

import pytest

from ai_engineer_project.ai import (
    ContextItem,
    ContextPriority,
    ConversationSummarizer,
    InMemoryConversationStore,
    JsonFileConversationStore,
    LLMClient,
    LLMConfig,
    LLMMessage,
    PromptRegistry,
    PromptTemplate,
    apply_history_window,
    select_context_by_priority,
)


def test_prompt_registry_versions_and_rendering() -> None:
    registry = PromptRegistry()
    qa_v1 = registry.get("qa")
    assert qa_v1.version == "1.0"

    qa_v2 = PromptTemplate(
        name="qa",
        version="2.0",
        system_template="Answer briefly.",
        user_template="Q: {question}\nCtx: {context}",
    )
    registry.register(qa_v2)

    assert registry.list_versions("qa") == ["1.0", "2.0"]
    assert registry.get("qa").version == "2.0"
    assert registry.get("qa", version="1.0").version == "1.0"

    rendered = qa_v2.render(question="What is 2+2?", context="Math")
    assert rendered.prompt_name == "qa"
    assert rendered.prompt_version == "2.0"
    assert "What is 2+2?" in rendered.prompt

    with pytest.raises(ValueError, match="Missing variable"):
        qa_v2.render(question="Only question")


def test_complete_template_logs_prompt_version(caplog: pytest.LogCaptureFixture) -> None:
    client = LLMClient(
        config=LLMConfig(
            _env_file=None,  # type: ignore[call-arg]
            provider="mock",
            api_key="mock",
            model="mock",
        )
    )
    template = PromptRegistry().get("qa", version="1.0")

    with caplog.at_level(logging.INFO, logger="ai_engineer_project.ai"):
        response = client.complete_template(
            template,
            variables={"context": "Postgres 16", "question": "Which DB?"},
        )

    assert response.prompt_name == "qa"
    assert response.prompt_version == "1.0"
    assert client.last_metrics is not None
    assert client.last_metrics.prompt_name == "qa"
    assert client.last_metrics.prompt_version == "1.0"
    assert "prompt_name=qa prompt_version=1.0" in caplog.text


def test_conversation_stores_and_history_window(tmp_path: Path) -> None:
    mem_store = InMemoryConversationStore()
    mem_store.append("c1", LLMMessage(role="system", content="Be concise."))
    mem_store.append("c1", LLMMessage(role="user", content="Turn 1"))
    mem_store.append("c1", LLMMessage(role="assistant", content="Reply 1"))
    mem_store.append("c1", LLMMessage(role="user", content="Turn 2"))

    windowed = apply_history_window(mem_store.get_history("c1"), max_turns=2)
    assert [m.content for m in windowed] == ["Be concise.", "Reply 1", "Turn 2"]

    json_path = tmp_path / "conversations.json"
    file_store = JsonFileConversationStore(json_path)
    file_store.append("c2", LLMMessage(role="user", content="Hello"))
    file_store.append("c2", LLMMessage(role="assistant", content="Hi there"))

    reloaded = JsonFileConversationStore(json_path)
    assert reloaded.list_conversations() == ["c2"]
    assert [t.content for t in reloaded.get_history("c2")] == ["Hello", "Hi there"]
    reloaded.clear("c2")
    assert reloaded.list_conversations() == []


def test_select_context_by_priority_respects_budget_and_order() -> None:
    items = [
        ContextItem(
            role="user",
            content="Old filler message " * 15,
            priority=ContextPriority.HISTORY,
            source="history",
        ),
        ContextItem(
            role="system",
            content="System rules",
            priority=ContextPriority.SYSTEM,
            required=True,
            source="system",
        ),
        ContextItem(
            role="system",
            content="Summary of constraints",
            priority=ContextPriority.SUMMARY,
            source="summary",
        ),
        ContextItem(
            role="user",
            content="Final question?",
            priority=ContextPriority.CURRENT_QUERY,
            required=True,
            source="current_query",
        ),
    ]

    result = select_context_by_priority(items, token_budget=40)
    assert result.total_tokens <= 40
    assert [m.content for m in result.messages] == [
        "System rules",
        "Summary of constraints",
        "Final question?",
    ]
    assert len(result.dropped_items) == 1
    assert result.dropped_items[0].source == "history"


def test_conversation_summarizer_compresses_older_turns() -> None:
    client = LLMClient(
        config=LLMConfig(
            _env_file=None,  # type: ignore[call-arg]
            provider="mock",
            api_key="mock",
            model="mock",
        )
    )
    summarizer = ConversationSummarizer(client)
    turns = [
        LLMMessage(role="user", content="Goal: deploy Postgres 16"),
        LLMMessage(role="assistant", content="Noted Postgres 16."),
        LLMMessage(role="user", content="Recent question 1"),
        LLMMessage(role="assistant", content="Recent answer 1"),
    ]

    summary_item, recent = summarizer.compress_history(turns, keep_recent_turns=2)
    assert summary_item is not None
    assert summary_item.priority == ContextPriority.SUMMARY
    assert summary_item.source == "summary"
    assert [m.content for m in recent] == ["Recent question 1", "Recent answer 1"]
    assert client.last_metrics is not None
    assert client.last_metrics.prompt_name == "conversation_summary"
    assert client.last_metrics.prompt_version == "1.0"

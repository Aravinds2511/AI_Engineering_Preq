"""Compare full, trimmed, and summarized+priority-budgeted conversation history."""

from __future__ import annotations

from ai_engineer_project.ai import (
    ContextItem,
    ContextPriority,
    ConversationSummarizer,
    InMemoryConversationStore,
    LLMClient,
    LLMConfig,
    LLMMessage,
    LLMRequest,
    PromptRegistry,
    apply_history_window,
    estimate_messages_tokens,
    select_context_by_priority,
)
from ai_engineer_project.ai.pricing import estimate_cost_usd
from ai_engineer_project.ai.providers.base import LLMResponse
from ai_engineer_project.ai.providers.mock import MockProvider


class FactCheckingMockProvider(MockProvider):
    """Deterministic mock provider that inspects which facts survived in messages."""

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
        joined = "\n".join(m["content"] for m in messages)
        if "Earlier turns to summarize:" in joined:
            # Extract key facts from older turns to simulate faithful summarization.
            facts = []
            if "Postgres 16" in joined:
                facts.append("Database=Postgres 16")
            if "$25/month" in joined or "25 USD/month" in joined:
                facts.append("Budget=$25/month")
            if "eu-central-1" in joined:
                facts.append("Region=eu-central-1")
            summary = "Key facts: " + ", ".join(facts) if facts else "No key facts."
            in_tok = sum(len(m["content"]) // 4 for m in messages)
            out_tok = max(1, len(summary) // 4)
            return LLMResponse(
                content=summary,
                provider="mock",
                model=model or "gpt-4o-mini",
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=in_tok + out_tok,
            )

        has_db = "Postgres 16" in joined
        has_budget = "$25/month" in joined
        has_region = "eu-central-1" in joined
        recalled = sum([has_db, has_budget, has_region])
        answer = (
            f"Recalled {recalled}/3 constraints "
            f"(db={has_db}, budget={has_budget}, region={has_region})."
        )
        in_tok = sum(len(m["content"]) // 4 for m in messages)
        out_tok = max(1, len(answer) // 4)
        return LLMResponse(
            content=answer,
            provider="mock",
            model=model or "gpt-4o-mini",
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=in_tok + out_tok,
        )


def build_sample_conversation() -> InMemoryConversationStore:
    store = InMemoryConversationStore()
    cid = "exp-001"
    turns = [
        ("user", "We are deploying a new service. Constraint 1: database must be Postgres 16."),
        ("assistant", "Noted: Postgres 16 is required for the database."),
        ("user", "Constraint 2: monthly infra budget is $25/month."),
        ("assistant", "Understood: keeping monthly infrastructure budget under $25/month."),
        ("user", "Constraint 3: primary deployment region is eu-central-1."),
        ("assistant", "Got it: deploying in eu-central-1."),
        ("user", "What naming convention should we use for environment variables?"),
        ("assistant", "Use SCREAMING_SNAKE_CASE with a clear service prefix such as APP_."),
        ("user", "Should we enable structured JSON logs?"),
        ("assistant", "Yes, structured JSON logs with request_id make debugging easier."),
        ("user", "What healthcheck path does FastAPI commonly expose?"),
        ("assistant", "A lightweight GET /health endpoint returning HTTP 200 is standard."),
        ("user", "Should database migrations run in CI before tests?"),
        ("assistant", "Yes, running alembic upgrade head before pytest catches schema drift."),
    ]
    for role, content in turns:
        store.append(cid, LLMMessage(role=role, content=content))  # type: ignore[arg-type]
    return store


def main() -> None:
    store = build_sample_conversation()
    history = store.get_history("exp-001")
    system_msg = LLMMessage(
        role="system",
        content="You are an architecture assistant. Answer using constraints from context.",
    )
    current_query = LLMMessage(
        role="user",
        content="Summarize our agreed database, monthly budget, and deployment region.",
    )

    config = LLMConfig(provider="mock", model="gpt-4o-mini")
    client = LLMClient(config=config)
    mock_provider = FactCheckingMockProvider(config)
    client._provider = mock_provider

    # Strategy 1: Full history
    full_messages = [system_msg, *[t.to_message() for t in history], current_query]
    full_tokens = estimate_messages_tokens(full_messages)
    full_resp = client.complete(
        LLMRequest(
            messages=full_messages,
            model="gpt-4o-mini",
            prompt_name="qa",
            prompt_version=PromptRegistry().get("qa").version,
        )
    )

    # Strategy 2: Trimmed history (last 4 turns only)
    trimmed_messages = apply_history_window(
        [system_msg, *[t.to_message() for t in history], current_query],
        max_turns=5,  # last 4 history turns + current_query
    )
    trimmed_tokens = estimate_messages_tokens(trimmed_messages)
    trimmed_resp = client.complete(
        LLMRequest(
            messages=trimmed_messages,
            model="gpt-4o-mini",
            prompt_name="qa",
            prompt_version=PromptRegistry().get("qa").version,
        )
    )

    # Strategy 3: Summarized old turns + priority-based token budget
    summarizer = ConversationSummarizer(client)
    summary_item, recent_turns = summarizer.compress_history(
        history, keep_recent_turns=4, max_summary_tokens=120
    )
    candidate_items = [
        ContextItem(
            role="system",
            content=system_msg.content,
            priority=ContextPriority.SYSTEM,
            required=True,
            source="system",
        ),
        ContextItem(
            role="user",
            content=current_query.content,
            priority=ContextPriority.CURRENT_QUERY,
            required=True,
            source="current_query",
        ),
    ]
    if summary_item is not None:
        candidate_items.append(summary_item)
    for msg in recent_turns:
        candidate_items.append(
            ContextItem(
                role=msg.role,
                content=msg.content,
                priority=ContextPriority.RECENT,
                source="recent",
            )
        )

    budget_result = select_context_by_priority(candidate_items, token_budget=180)
    summarized_resp = client.complete(
        LLMRequest(
            messages=budget_result.messages,
            model="gpt-4o-mini",
            prompt_name="qa",
            prompt_version=PromptRegistry().get("qa").version,
        )
    )

    print("=== Context Engineering Experiment Results ===")
    for name, tokens, resp in [
        ("Full History", full_tokens, full_resp),
        ("Trimmed Window (last 4 + query)", trimmed_tokens, trimmed_resp),
        ("Summarized + Priority Budget (180 tok)", budget_result.total_tokens, summarized_resp),
    ]:
        est_cost = estimate_cost_usd("gpt-4o-mini", resp.input_tokens, resp.output_tokens)
        print(
            f"{name:38s} | est_tokens={tokens:4d} | msgs={len(full_messages) if name == 'Full History' else (len(trimmed_messages) if 'Trimmed' in name else len(budget_result.messages)):2d} "
            f"| cost=${est_cost:.6f} | {resp.content}"
        )


if __name__ == "__main__":
    main()

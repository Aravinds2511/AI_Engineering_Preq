from __future__ import annotations

import json
import math
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from ai_engineer_project.ai.prompts import PromptRegistry
from ai_engineer_project.ai.schemas import LLMMessage

if TYPE_CHECKING:
    from ai_engineer_project.ai.client import LLMClient

TokenCounter = Callable[[str], int]


class ContextPriority(IntEnum):
    """Default priority tiers for token-budgeted context selection."""

    SYSTEM = 100
    CURRENT_QUERY = 90
    PINNED = 80
    SUMMARY = 70
    RECENT = 60
    HISTORY = 30


class ConversationTurn(BaseModel):
    """Single stored conversation turn with timestamp and optional metadata."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_message(self) -> LLMMessage:
        return LLMMessage(role=self.role, content=self.content)


class ContextItem(BaseModel):
    """Candidate context block evaluated by the token-budget selector."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(min_length=1)
    priority: int = ContextPriority.HISTORY
    required: bool = False
    source: str = "history"

    def to_message(self) -> LLMMessage:
        return LLMMessage(role=self.role, content=self.content)


class ContextSelectionResult(BaseModel):
    """Outcome of priority-based token-budget context selection."""

    messages: list[LLMMessage]
    selected_items: list[ContextItem]
    dropped_items: list[ContextItem]
    total_tokens: int
    token_budget: int


def estimate_text_tokens(text: str) -> int:
    """Estimate token count using a deterministic ~4 chars/token heuristic."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def estimate_message_tokens(
    message: LLMMessage | ContextItem | ConversationTurn,
    *,
    token_counter: TokenCounter = estimate_text_tokens,
) -> int:
    """Estimate tokens for one message including a small role/framing overhead."""
    return token_counter(message.content) + 4


def estimate_messages_tokens(
    messages: Sequence[LLMMessage | ContextItem | ConversationTurn],
    *,
    token_counter: TokenCounter = estimate_text_tokens,
) -> int:
    """Estimate total tokens across a sequence of messages."""
    return sum(estimate_message_tokens(msg, token_counter=token_counter) for msg in messages)


class ConversationStore(ABC):
    """Abstract storage interface for multi-turn conversation histories."""

    @abstractmethod
    def append(self, conversation_id: str, turn: ConversationTurn | LLMMessage) -> None:
        """Append a turn to a conversation."""

    @abstractmethod
    def get_history(self, conversation_id: str) -> list[ConversationTurn]:
        """Return all stored turns for a conversation in chronological order."""

    @abstractmethod
    def clear(self, conversation_id: str) -> None:
        """Delete all turns for a conversation."""

    @abstractmethod
    def list_conversations(self) -> list[str]:
        """Return known conversation IDs."""


class InMemoryConversationStore(ConversationStore):
    """Thread-safe in-memory conversation store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conversations: dict[str, list[ConversationTurn]] = {}

    def append(self, conversation_id: str, turn: ConversationTurn | LLMMessage) -> None:
        stored = (
            turn
            if isinstance(turn, ConversationTurn)
            else ConversationTurn(role=turn.role, content=turn.content)
        )
        with self._lock:
            self._conversations.setdefault(conversation_id, []).append(stored)

    def get_history(self, conversation_id: str) -> list[ConversationTurn]:
        with self._lock:
            return [t.model_copy(deep=True) for t in self._conversations.get(conversation_id, [])]

    def clear(self, conversation_id: str) -> None:
        with self._lock:
            self._conversations.pop(conversation_id, None)

    def list_conversations(self) -> list[str]:
        with self._lock:
            return list(self._conversations.keys())


class JsonFileConversationStore(ConversationStore):
    """JSON-file-backed conversation store for lightweight local persistence."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def _read_all(self) -> dict[str, list[dict[str, Any]]]:
        if not self.path.exists():
            return {}
        raw = self.path.read_text(encoding="utf-8")
        if not raw.strip():
            return {}
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        return data

    def _write_all(self, data: dict[str, list[dict[str, Any]]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def append(self, conversation_id: str, turn: ConversationTurn | LLMMessage) -> None:
        stored = (
            turn
            if isinstance(turn, ConversationTurn)
            else ConversationTurn(role=turn.role, content=turn.content)
        )
        with self._lock:
            data = self._read_all()
            data.setdefault(conversation_id, []).append(stored.model_dump(mode="json"))
            self._write_all(data)

    def get_history(self, conversation_id: str) -> list[ConversationTurn]:
        with self._lock:
            data = self._read_all()
            return [
                ConversationTurn.model_validate(item)
                for item in data.get(conversation_id, [])
            ]

    def clear(self, conversation_id: str) -> None:
        with self._lock:
            data = self._read_all()
            if conversation_id in data:
                del data[conversation_id]
                self._write_all(data)

    def list_conversations(self) -> list[str]:
        with self._lock:
            return list(self._read_all().keys())


def apply_history_window(
    messages: Sequence[LLMMessage | ConversationTurn],
    max_turns: int,
    *,
    preserve_system: bool = True,
) -> list[LLMMessage]:
    """Keep leading system messages and the most recent `max_turns` non-system messages."""
    if max_turns < 0:
        raise ValueError("max_turns must be >= 0.")

    normalized = [
        msg.to_message() if isinstance(msg, ConversationTurn) else msg for msg in messages
    ]
    if not preserve_system:
        return list(normalized[-max_turns:]) if max_turns > 0 else []

    system_messages = [m for m in normalized if m.role == "system"]
    non_system = [m for m in normalized if m.role != "system"]
    recent = list(non_system[-max_turns:]) if max_turns > 0 else []
    return [*system_messages, *recent]


def select_context_by_priority(
    items: Sequence[ContextItem],
    token_budget: int,
    *,
    token_counter: TokenCounter = estimate_text_tokens,
) -> ContextSelectionResult:
    """Select context items within `token_budget` by descending priority.

    Required items are evaluated first (still respecting priority), followed by
    optional items. Selected items are returned in logical prompt order:
    system -> pinned/summary -> chronological history/recent -> current query.
    """
    if token_budget <= 0:
        raise ValueError("token_budget must be greater than 0.")

    indexed = list(enumerate(items))
    # Sort by (required desc, priority desc, original index asc) so higher-priority
    # items win, and ties preserve original chronological order.
    ranked = sorted(
        indexed,
        key=lambda pair: (pair[1].required, pair[1].priority, -pair[0]),
        reverse=True,
    )

    chosen_indices: set[int] = set()
    used_tokens = 0
    for idx, item in ranked:
        cost = estimate_message_tokens(item, token_counter=token_counter)
        if used_tokens + cost <= token_budget:
            chosen_indices.add(idx)
            used_tokens += cost

    def _logical_bucket(item: ContextItem) -> int:
        if item.role == "system" and item.source != "summary":
            return 0
        if item.source in {"summary", "pinned"}:
            return 1
        if item.source == "current_query":
            return 3
        return 2

    selected_pairs = sorted(
        [(idx, items[idx]) for idx in chosen_indices],
        key=lambda pair: (_logical_bucket(pair[1]), pair[0]),
    )
    dropped_items = [items[idx] for idx in range(len(items)) if idx not in chosen_indices]
    selected_items = [pair[1] for pair in selected_pairs]

    return ContextSelectionResult(
        messages=[item.to_message() for item in selected_items],
        selected_items=selected_items,
        dropped_items=dropped_items,
        total_tokens=used_tokens,
        token_budget=token_budget,
    )


class ConversationSummarizer:
    """Compresses older conversation turns into a concise summary using an LLMClient."""

    def __init__(
        self,
        client: LLMClient,
        *,
        registry: PromptRegistry | None = None,
        template_version: str | None = None,
    ) -> None:
        self.client = client
        self.registry = registry or PromptRegistry()
        self.template_version = template_version

    def summarize_turns(
        self,
        turns: Sequence[LLMMessage | ConversationTurn],
        *,
        max_tokens: int | None = 200,
        temperature: float = 0.0,
    ) -> ContextItem | None:
        """Summarize a sequence of older turns into a single ContextItem."""
        if not turns:
            return None

        transcript_lines = [f"{t.role.upper()}: {t.content}" for t in turns]
        transcript = "\n".join(transcript_lines)
        template = self.registry.get("conversation_summary", version=self.template_version)
        response = self.client.complete_template(
            template,
            variables={"transcript": transcript},
            temperature=temperature,
            max_tokens=max_tokens,
            task="summarize",
        )
        return ContextItem(
            role="system",
            content=f"Summary of earlier conversation:\n{response.content}",
            priority=ContextPriority.SUMMARY,
            source="summary",
        )

    def compress_history(
        self,
        turns: Sequence[LLMMessage | ConversationTurn],
        *,
        keep_recent_turns: int = 4,
        max_summary_tokens: int | None = 200,
    ) -> tuple[ContextItem | None, list[LLMMessage]]:
        """Split history into older turns (summarized) and recent turns (kept verbatim)."""
        if keep_recent_turns < 0:
            raise ValueError("keep_recent_turns must be >= 0.")

        normalized = [
            t.to_message() if isinstance(t, ConversationTurn) else t for t in turns
        ]
        non_system = [m for m in normalized if m.role != "system"]
        if keep_recent_turns == 0:
            older = non_system
            recent: list[LLMMessage] = []
        elif len(non_system) <= keep_recent_turns:
            return None, non_system
        else:
            older = non_system[:-keep_recent_turns]
            recent = non_system[-keep_recent_turns:]

        summary_item = self.summarize_turns(older, max_tokens=max_summary_tokens)
        return summary_item, recent

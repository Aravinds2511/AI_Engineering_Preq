from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import OpenAIError
from pydantic import ValidationError

from ai_engineer_project.ai import LLMClient, LLMClientError, LLMConfig, LLMResponse


def test_config_loads_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify LLMConfig loads provider, model, and API key from a .env file."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=openai\n"
        "LLM_API_KEY=test-secret-key\n"
        "LLM_MODEL=gpt-4o-mini\n"
        "LLM_BASE_URL=\n"
        "LLM_TIMEOUT_SECONDS=15\n",
        encoding="utf-8",
    )

    config = LLMConfig(_env_file=env_file)  # type: ignore[call-arg]
    assert config.provider == "openai"
    assert config.api_key == "test-secret-key"
    assert config.model == "gpt-4o-mini"
    assert config.base_url is None
    assert config.timeout_seconds == 15.0


def test_missing_api_key_raises_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify missing or empty LLM_API_KEY fails validation."""
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        LLMConfig(_env_file=None)  # type: ignore[call-arg]

    monkeypatch.setenv("LLM_API_KEY", "")
    with pytest.raises(ValidationError):
        LLMConfig(_env_file=None)  # type: ignore[call-arg]


def test_send_message_returns_expected_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock OpenAI chat completions and verify LLMClient returns normalized LLMResponse."""
    mock_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Hello! How can I help you today?")
            )
        ],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=8),
    )
    mock_create = MagicMock(return_value=mock_completion)
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    mock_openai_cls = MagicMock(return_value=mock_openai_instance)

    monkeypatch.setattr("ai_engineer_project.ai.client.OpenAI", mock_openai_cls)

    config = LLMConfig(
        provider="openai",
        api_key="test-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)
    result = client.send_message(
        prompt="Hi there",
        system_prompt="You are a helpful assistant.",
        temperature=0.2,
    )

    assert isinstance(result, LLMResponse)
    assert result.content == "Hello! How can I help you today?"
    assert result.model == "gpt-4o-mini"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 8

    mock_openai_cls.assert_called_once_with(
        api_key="test-key",
        base_url=None,
        timeout=30.0,
    )
    mock_create.assert_called_once_with(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hi there"},
        ],
        temperature=0.2,
    )


def test_send_message_handles_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify provider exceptions are wrapped in LLMClientError."""
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = OpenAIError("API failure")
    monkeypatch.setattr(
        "ai_engineer_project.ai.client.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(provider="openai", api_key="test-key", model="gpt-4o-mini")
    client = LLMClient(config=config)

    with pytest.raises(LLMClientError, match="LLM request failed"):
        client.send_message("Hello")

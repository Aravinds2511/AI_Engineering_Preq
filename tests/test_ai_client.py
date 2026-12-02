from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import OpenAIError
from pydantic import ValidationError

from ai_engineer_project.ai import (
    DocumentExtraction,
    LLMClient,
    LLMClientError,
    LLMConfig,
    LLMResponse,
)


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


def test_generate_structured_returns_validated_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mock JSON completion and verify generate_structured validates into the schema."""
    raw_json = (
        '{"document_type": "invoice", "company": "Acme Corp", '
        '"total": 199.99, "currency": "usd"}'
    )
    mock_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[SimpleNamespace(message=SimpleNamespace(content=raw_json))],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=15),
    )
    mock_create = MagicMock(return_value=mock_completion)
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    monkeypatch.setattr(
        "ai_engineer_project.ai.client.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(provider="openai", api_key="test-key", model="gpt-4o-mini")
    client = LLMClient(config=config)

    result = client.generate_structured(
        prompt="Extract details from: Invoice from Acme Corp for $199.99 USD",
        response_schema=DocumentExtraction,
    )

    assert isinstance(result, DocumentExtraction)
    assert result.document_type == "invoice"
    assert result.company == "Acme Corp"
    assert result.total == 199.99
    assert result.currency == "USD"

    call_kwargs = mock_create.call_args.kwargs
    assert call_kwargs["response_format"] == {"type": "json_object"}
    assert call_kwargs["temperature"] == 0.0


def test_generate_structured_repairs_on_single_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid first response triggers one repair retry and succeeds on valid output."""
    invalid_first = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"document_type": "invoice", "company": "Acme Corp", "total": -10}'
                )
            )
        ],
        usage=None,
    )
    valid_second = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"document_type": "invoice", "company": "Acme Corp", '
                        '"total": 100.0, "currency": "usd"}'
                    )
                )
            )
        ],
        usage=None,
    )
    mock_create = MagicMock(side_effect=[invalid_first, valid_second])
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    monkeypatch.setattr(
        "ai_engineer_project.ai.client.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(provider="openai", api_key="test-key", model="gpt-4o-mini")
    client = LLMClient(config=config)
    result = client.generate_structured("Extract", response_schema=DocumentExtraction)

    assert isinstance(result, DocumentExtraction)
    assert result.total == 100.0
    assert result.currency == "USD"
    assert mock_create.call_count == 2

    retry_messages = mock_create.call_args_list[1].kwargs["messages"]
    assert retry_messages[-2]["role"] == "assistant"
    assert retry_messages[-1]["role"] == "user"
    assert "failed validation" in retry_messages[-1]["content"]


def test_generate_structured_invalid_json_raises_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-JSON output retries once and raises LLMClientError if retry also fails."""
    mock_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[SimpleNamespace(message=SimpleNamespace(content="not valid json"))],
        usage=None,
    )
    mock_create = MagicMock(return_value=mock_completion)
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    monkeypatch.setattr(
        "ai_engineer_project.ai.client.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(provider="openai", api_key="test-key", model="gpt-4o-mini")
    client = LLMClient(config=config)

    with pytest.raises(LLMClientError, match="failed after 1 repair retry"):
        client.generate_structured("Extract", response_schema=DocumentExtraction)
    assert mock_create.call_count == 2


def test_generate_structured_schema_validation_error_raises_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify schema violations retry once and raise LLMClientError if retry also fails."""
    invalid_schema_json = (
        '{"document_type": "invoice", "company": "Acme Corp", '
        '"total": -50, "currency": "USD"}'
    )
    mock_completion = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[SimpleNamespace(message=SimpleNamespace(content=invalid_schema_json))],
        usage=None,
    )
    mock_create = MagicMock(return_value=mock_completion)
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    monkeypatch.setattr(
        "ai_engineer_project.ai.client.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(provider="openai", api_key="test-key", model="gpt-4o-mini")
    client = LLMClient(config=config)

    with pytest.raises(LLMClientError, match="failed after 1 repair retry"):
        client.generate_structured("Extract", response_schema=DocumentExtraction)
    assert mock_create.call_count == 2


def test_generate_structured_missing_required_field_retries_once_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing required field triggers validation failure and stops after 1 retry."""
    missing_currency = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"document_type": "invoice", "company": "Acme Corp", "total": 50}'
                )
            )
        ],
        usage=None,
    )
    valid_third = SimpleNamespace(
        model="gpt-4o-mini",
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"document_type": "invoice", "company": "Acme Corp", '
                        '"total": 50, "currency": "USD"}'
                    )
                )
            )
        ],
        usage=None,
    )
    # 3rd item would succeed if a 2nd retry happened; call_count == 2 proves it stops at 1 retry.
    mock_create = MagicMock(side_effect=[missing_currency, missing_currency, valid_third])
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    monkeypatch.setattr(
        "ai_engineer_project.ai.client.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(provider="openai", api_key="test-key", model="gpt-4o-mini")
    client = LLMClient(config=config)

    with pytest.raises(LLMClientError, match="failed DocumentExtraction validation"):
        client.generate_structured("Extract", response_schema=DocumentExtraction)
    assert mock_create.call_count == 2

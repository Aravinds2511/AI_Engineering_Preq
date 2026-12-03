import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    OpenAIError,
    RateLimitError,
)
from pydantic import ValidationError

from ai_engineer_project.ai import (
    DocumentExtraction,
    LLMAuthenticationError,
    LLMClient,
    LLMClientError,
    LLMConfig,
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
)


@pytest.fixture(autouse=True)
def clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests isolated from LLM_* / PRIMARY_PROVIDER / FALLBACK_PROVIDER env vars."""
    for var in (
        "PRIMARY_PROVIDER",
        "FALLBACK_PROVIDER",
        "LLM_PROVIDER",
        "LLM_FALLBACK_PROVIDER",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LLM_BASE_URL",
        "LLM_TIMEOUT_SECONDS",
    ):
        monkeypatch.delenv(var, raising=False)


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

    monkeypatch.setattr("ai_engineer_project.ai.providers.openai.OpenAI", mock_openai_cls)

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        api_key="test-key",
        model="gpt-4o-mini",
        base_url=None,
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
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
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
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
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
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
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
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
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
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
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
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    with pytest.raises(LLMClientError, match="failed DocumentExtraction validation"):
        client.generate_structured("Extract", response_schema=DocumentExtraction)
    assert mock_create.call_count == 2


def test_stream_message_yields_chunks_as_they_arrive(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify stream_message yields and prints chunks incrementally without buffering."""
    produced_count = 0

    def chunk_generator():
        nonlocal produced_count
        # Leading metadata/role chunk with empty content and trailing finish/usage chunks
        raw_chunks = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="The"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="LLM"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="is"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="generating"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="a"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="response."))]),
            SimpleNamespace(choices=[]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))]),
        ]
        for item in raw_chunks:
            produced_count += 1
            yield item

    mock_create = MagicMock(return_value=chunk_generator())
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    stream = client.stream_message(
        prompt="Explain streaming",
        system_prompt="Be concise.",
        temperature=0.3,
    )

    # First chunk arrives before the remaining chunks are produced by the provider stream
    first_chunk = next(stream)
    assert first_chunk == "The"
    assert produced_count == 2  # skipped initial None chunk, stopped right after "The"
    print(first_chunk, flush=True)

    for chunk in stream:
        print(chunk, flush=True)

    captured = capsys.readouterr()
    assert captured.out == "The\nLLM\nis\ngenerating\na\nresponse.\n"

    mock_create.assert_called_once_with(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Explain streaming"},
        ],
        temperature=0.3,
        stream=True,
    )


def test_stream_message_handles_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify provider errors during stream creation or iteration raise LLMClientError."""
    def failing_stream():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello"))])
        raise OpenAIError("Stream interrupted")

    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.return_value = failing_stream()
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    stream = client.stream_message("Hello")
    assert next(stream) == "Hello"
    with pytest.raises(LLMClientError, match="LLM streaming request failed"):
        next(stream)


def test_send_message_timeout_raises_controlled_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify APITimeoutError is converted into a controlled LLMTimeoutError."""
    dummy_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = APITimeoutError(
        request=dummy_request
    )
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    with pytest.raises(LLMTimeoutError, match="timed out after 30.0 seconds") as exc_info:
        client.send_message("Hello")
    assert isinstance(exc_info.value, LLMClientError)


def test_send_message_custom_timeout_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-request timeout_seconds overrides config default and is forwarded."""
    dummy_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_create = MagicMock(side_effect=APITimeoutError(request=dummy_request))
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create = mock_create
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    with pytest.raises(LLMTimeoutError, match="timed out after 5.0 seconds"):
        client.send_message("Hello", timeout_seconds=5.0)

    assert mock_create.call_args.kwargs["timeout"] == 5.0


def test_stream_message_timeout_raises_controlled_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify APITimeoutError during streaming raises LLMTimeoutError."""
    dummy_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    def timing_out_stream():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Start"))])
        raise APITimeoutError(request=dummy_request)

    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.return_value = timing_out_stream()
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
        timeout_seconds=12.0,
    )
    client = LLMClient(config=config)

    stream = client.stream_message("Hello")
    assert next(stream) == "Start"
    with pytest.raises(LLMTimeoutError, match="timed out after 12.0 seconds"):
        next(stream)


@pytest.mark.parametrize("bad_timeout", [0.0, -5.0])
def test_invalid_timeout_seconds_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
    bad_timeout: float,
) -> None:
    """Verify non-positive per-request timeout_seconds is rejected."""
    monkeypatch.setattr("ai_engineer_project.ai.providers.openai.OpenAI", MagicMock())
    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="test-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    with pytest.raises(ValueError, match="greater than 0"):
        client.send_message("Hello", timeout_seconds=bad_timeout)


def test_hanging_http_request_cancels_at_timeout() -> None:
    """Verify a real hanging socket is cancelled at the configured timeout."""
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.bind(("127.0.0.1", 0))
    server_sock.listen(1)
    port = server_sock.getsockname()[1]
    stop_event = threading.Event()

    def accept_and_hang() -> None:
        conn, _ = server_sock.accept()
        with conn:
            stop_event.wait(timeout=2.0)

    thread = threading.Thread(target=accept_and_hang, daemon=True)
    thread.start()

    try:
        config = LLMConfig(
            _env_file=None,  # type: ignore[call-arg]
            provider="openai",
            fallback_provider=None,
            api_key="test-key",
            model="gpt-4o-mini",
            base_url=f"http://127.0.0.1:{port}/v1",
            timeout_seconds=0.1,
        )
        client = LLMClient(config=config)
        # Disable SDK retries so we measure a single request timeout cleanly.
        client._provider._client = client._provider._client.with_options(max_retries=0)  # type: ignore[attr-defined]

        start = time.monotonic()
        with pytest.raises(LLMTimeoutError, match="timed out after 0.1 seconds"):
            client.send_message("Hello")
        elapsed = time.monotonic() - start
        assert elapsed < 1.0
    finally:
        stop_event.set()
        server_sock.close()
        thread.join(timeout=1.0)


@pytest.mark.parametrize(
    ("sdk_error_factory", "expected_exc", "expected_msg"),
    [
        (
            lambda req: RateLimitError(
                "Rate limit exceeded for sk-secret-123",
                response=httpx.Response(429, request=req),
                body=None,
            ),
            LLMRateLimitError,
            "rate limit reached",
        ),
        (
            lambda req: AuthenticationError(
                "Incorrect API key provided: sk-secret-123",
                response=httpx.Response(401, request=req),
                body=None,
            ),
            LLMAuthenticationError,
            "authentication failed",
        ),
        (
            lambda req: InternalServerError(
                "Internal upstream stacktrace sk-secret-123",
                response=httpx.Response(500, request=req),
                body=None,
            ),
            LLMProviderError,
            "server error",
        ),
        (
            lambda req: APIConnectionError(
                message="DNS failure to internal-host sk-secret-123",
                request=req,
            ),
            LLMConnectionError,
            "network error",
        ),
    ],
)
def test_provider_errors_are_mapped_safely(
    monkeypatch: pytest.MonkeyPatch,
    sdk_error_factory,
    expected_exc: type[LLMProviderError],
    expected_msg: str,
) -> None:
    """Verify HTTP 429/401/500 and network failures map to controlled errors without leaking secrets."""
    dummy_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = sdk_error_factory(dummy_request)
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="sk-secret-123",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    with pytest.raises(expected_exc) as exc_info:
        client.send_message("Hello")

    assert isinstance(exc_info.value, LLMProviderError)
    assert isinstance(exc_info.value, LLMClientError)
    message = str(exc_info.value)
    assert expected_msg in message.lower()
    assert "sk-secret-123" not in message
    assert "stacktrace" not in message


def test_stream_message_maps_rate_limit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify streaming also maps HTTP 429 to LLMRateLimitError without leaking raw details."""
    dummy_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = RateLimitError(
        "Raw rate limit message sk-secret-123",
        response=httpx.Response(429, request=dummy_request),
        body=None,
    )
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider=None,
        api_key="sk-secret-123",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    with pytest.raises(LLMRateLimitError) as exc_info:
        next(client.stream_message("Hello"))
    assert "sk-secret-123" not in str(exc_info.value)


def test_default_config_uses_ollama_primary_and_mock_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify default LLMConfig selects ollama as primary and mock as fallback."""
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    config = LLMConfig(_env_file=None, api_key="ollama")  # type: ignore[call-arg]
    assert config.provider == "ollama"
    assert config.fallback_provider == "mock"
    assert config.model == "llama3.2:3b"


def test_ollama_provider_generate_structured_and_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OllamaProvider implements generate, generate_structured, and stream."""
    def fake_post(self, url: str, json: dict, headers: dict):
        request = httpx.Request("POST", url)
        if json.get("format"):
            content = (
                '{"document_type": "receipt", "company": "Cafe", '
                '"total": 12.5, "currency": "eur"}'
            )
        else:
            content = "Hello from Ollama!"
        return httpx.Response(
            200,
            request=request,
            json={
                "model": "llama3.2:3b",
                "message": {"role": "assistant", "content": content},
                "prompt_eval_count": 10,
                "eval_count": 5,
            },
        )

    class FakeStreamResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        def iter_lines(self):
            yield '{"message": {"content": "Ollama "}, "done": false}'
            yield '{"message": {"content": "streams "}, "done": false}'
            yield '{"message": {"content": "fast."}, "done": false}'
            yield '{"done": true}'

    monkeypatch.setattr(httpx.Client, "post", fake_post)
    monkeypatch.setattr(
        httpx.Client,
        "stream",
        lambda self, method, url, json, headers: FakeStreamResponse(),
    )

    config = LLMConfig(
        provider="ollama",
        fallback_provider=None,
        api_key="ollama",
        model="llama3.2:3b",
    )
    client = LLMClient(config=config)

    gen_resp = client.generate("Hi")
    assert gen_resp.content == "Hello from Ollama!"
    assert gen_resp.model == "llama3.2:3b"
    assert gen_resp.prompt_tokens == 10
    assert gen_resp.completion_tokens == 5

    struct_resp = client.generate_structured("Extract", response_schema=DocumentExtraction)
    assert isinstance(struct_resp, DocumentExtraction)
    assert struct_resp.company == "Cafe"
    assert struct_resp.currency == "EUR"

    chunks = list(client.stream("Stream this"))
    assert chunks == ["Ollama ", "streams ", "fast."]


@pytest.mark.parametrize(
    ("exc_factory", "expected_exc"),
    [
        (lambda req: httpx.ConnectError("Connection refused", request=req), LLMConnectionError),
        (lambda req: httpx.ReadTimeout("Timed out", request=req), LLMTimeoutError),
        (
            lambda req: httpx.HTTPStatusError(
                "429", request=req, response=httpx.Response(429, request=req)
            ),
                LLMRateLimitError,
        ),
        (
            lambda req: httpx.HTTPStatusError(
                "401", request=req, response=httpx.Response(401, request=req)
            ),
            LLMAuthenticationError,
        ),
        (
            lambda req: httpx.HTTPStatusError(
                "500", request=req, response=httpx.Response(500, request=req)
            ),
            LLMProviderError,
        ),
    ],
)
def test_ollama_provider_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    exc_factory,
    expected_exc: type[LLMProviderError],
) -> None:
    """Verify OllamaProvider maps network, timeout, and HTTP errors safely."""
    def failing_post(self, url: str, json: dict, headers: dict):
        raise exc_factory(httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", failing_post)

    config = LLMConfig(
        provider="ollama",
        fallback_provider=None,
        api_key="ollama",
        model="llama3.2:3b",
    )
    client = LLMClient(config=config)

    with pytest.raises(expected_exc):
        client.generate("Hi")


def test_ollama_primary_falls_back_to_mock_on_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LLMClient falls back to MockProvider when Ollama fails."""
    def failing_post(self, url: str, json: dict, headers: dict):
        raise httpx.ConnectError("Connection refused", request=httpx.Request("POST", url))

    def failing_stream(self, method: str, url: str, json: dict, headers: dict):
        raise httpx.ConnectError("Connection refused", request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", failing_post)
    monkeypatch.setattr(httpx.Client, "stream", failing_stream)

    config = LLMConfig(_env_file=None, api_key="ollama")  # type: ignore[call-arg]
    client = LLMClient(config=config)

    gen_resp = client.generate("Hello")
    assert gen_resp.model == "mock"
    assert gen_resp.content == "[mock] Hello"

    struct_resp = client.generate_structured("Extract", response_schema=DocumentExtraction)
    assert isinstance(struct_resp, DocumentExtraction)
    assert struct_resp.currency == "USD"

    chunks = list(client.stream("Hello"))
    assert "".join(chunks) == "[mock] fallback response."


def test_config_loads_primary_and_fallback_provider_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PRIMARY_PROVIDER and FALLBACK_PROVIDER are loaded from .env."""
    for var in (
        "PRIMARY_PROVIDER",
        "FALLBACK_PROVIDER",
        "LLM_PROVIDER",
        "LLM_FALLBACK_PROVIDER",
        "LLM_API_KEY",
        "LLM_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "PRIMARY_PROVIDER=openai\n"
        "FALLBACK_PROVIDER=ollama\n"
        "LLM_API_KEY=test-key\n"
        "LLM_MODEL=gpt-4o-mini\n",
        encoding="utf-8",
    )

    config = LLMConfig(_env_file=env_file)  # type: ignore[call-arg]
    assert config.provider == "openai"
    assert config.fallback_provider == "ollama"
    assert config.model == "gpt-4o-mini"


def test_openai_primary_falls_back_to_ollama(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PRIMARY_PROVIDER=openai + FALLBACK_PROVIDER=ollama initializes and falls back."""
    monkeypatch.setenv("PRIMARY_PROVIDER", "openai")
    monkeypatch.setenv("FALLBACK_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")

    dummy_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = APITimeoutError(
        request=dummy_request
    )
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    def fake_ollama_post(self, url: str, json: dict, headers: dict):
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "model": "gpt-4o-mini",
                "message": {"role": "assistant", "content": "Fallback from Ollama"},
                "prompt_eval_count": 4,
                "eval_count": 3,
            },
        )

    monkeypatch.setattr(httpx.Client, "post", fake_ollama_post)

    config = LLMConfig(_env_file=None)  # type: ignore[call-arg]
    client = LLMClient(config=config)
    resp = client.generate("Hello")
    assert resp.content == "Fallback from Ollama"


def test_gateway_routes_use_configured_client_without_hardcoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FastAPI /ai/generate and /ai/extract use get_llm_client and map errors."""
    from fastapi.testclient import TestClient

    from ai_engineer_project.main import app, get_llm_client

    monkeypatch.setenv("PRIMARY_PROVIDER", "mock")
    monkeypatch.setenv("LLM_API_KEY", "test-key")

    config = LLMConfig(_env_file=None)  # type: ignore[call-arg]
    app.dependency_overrides[get_llm_client] = lambda: LLMClient(config=config)

    try:
        with TestClient(app) as test_client:
            gen_resp = test_client.post("/ai/generate", json={"prompt": "Hello gateway"})
            assert gen_resp.status_code == 200
            assert gen_resp.json()["content"] == "[mock] Hello gateway"

            ext_resp = test_client.post("/ai/extract", json={"prompt": "Invoice $10"})
            assert ext_resp.status_code == 200
            assert ext_resp.json()["currency"] == "USD"

            failing_client = MagicMock()
            failing_client.generate.side_effect = LLMRateLimitError("Rate limit reached")
            app.dependency_overrides[get_llm_client] = lambda: failing_client

            err_resp = test_client.post("/ai/generate", json={"prompt": "Hello"})
            assert err_resp.status_code == 429
    finally:
        app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "temporary_exc_factory",
    [
        lambda req: httpx.ReadTimeout("Timed out", request=req),
        lambda req: httpx.ConnectError("Network down", request=req),
        lambda req: httpx.HTTPStatusError(
            "500", request=req, response=httpx.Response(500, request=req)
        ),
        lambda req: httpx.HTTPStatusError(
            "429", request=req, response=httpx.Response(429, request=req)
        ),
    ],
)
def test_fallback_triggers_on_temporary_failures(
    monkeypatch: pytest.MonkeyPatch,
    temporary_exc_factory,
) -> None:
    """Verify timeouts, network errors, 500s, and 429s trigger the fallback provider."""
    def failing_post(self, url: str, json: dict, headers: dict):
        raise temporary_exc_factory(httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", failing_post)

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="ollama",
        fallback_provider="mock",
        api_key="ollama",
        model="llama3.2:3b",
    )
    client = LLMClient(config=config)

    resp = client.generate("Hello")
    assert resp.model == "mock"
    assert resp.content == "[mock] Hello"


def test_fallback_does_not_trigger_on_invalid_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify HTTP 401 (invalid API key) fails immediately without calling fallback."""
    dummy_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = AuthenticationError(
        "Incorrect API key",
        response=httpx.Response(401, request=dummy_request),
        body=None,
    )
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider="mock",
        api_key="bad-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    mock_fallback = MagicMock()
    client._fallback_provider = mock_fallback

    with pytest.raises(LLMAuthenticationError):
        client.generate("Hello")
    mock_fallback.generate.assert_not_called()


def test_fallback_does_not_trigger_on_invalid_user_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid user input (e.g. non-positive timeout) does not trigger fallback."""
    monkeypatch.setattr("ai_engineer_project.ai.providers.openai.OpenAI", MagicMock())

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider="mock",
        api_key="test-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    mock_fallback = MagicMock()
    client._fallback_provider = mock_fallback

    with pytest.raises(ValueError, match="greater than 0"):
        client.generate("Hello", timeout_seconds=-1.0)
    mock_fallback.generate.assert_not_called()


def test_both_primary_and_fallback_failing_raises_controlled_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a controlled LLMProviderError is raised if both primary and fallback fail."""
    def failing_post(self, url: str, json: dict, headers: dict):
        raise httpx.ConnectError("Connection refused", request=httpx.Request("POST", url))

    dummy_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_openai_instance = MagicMock()
    mock_openai_instance.chat.completions.create.side_effect = APITimeoutError(
        request=dummy_request
    )
    monkeypatch.setattr(
        "ai_engineer_project.ai.providers.openai.OpenAI",
        MagicMock(return_value=mock_openai_instance),
    )
    monkeypatch.setattr(httpx.Client, "post", failing_post)

    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        fallback_provider="ollama",
        api_key="test-key",
        model="gpt-4o-mini",
    )
    client = LLMClient(config=config)

    with pytest.raises(LLMConnectionError, match="network error"):
        client.generate("Hello")


@pytest.mark.parametrize(
    ("provider", "fallback_provider"),
    [
        ("unknown-provider", None),
        ("ollama", "unknown-fallback"),
    ],
)
def test_invalid_provider_configuration_is_rejected(
    provider: str,
    fallback_provider: str | None,
) -> None:
    """Verify unsupported primary or fallback provider names raise ValueError."""
    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider=provider,
        fallback_provider=fallback_provider,
        api_key="test-key",
        model="gpt-4o-mini",
    )
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        LLMClient(config=config)


def test_both_adapters_follow_same_interface(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify OpenAIProvider and OllamaProvider share BaseLLMProvider's common interface."""
    import inspect

    from ai_engineer_project.ai.providers import (
        BaseLLMProvider,
        OllamaProvider,
        OpenAIProvider,
    )

    monkeypatch.setattr("ai_engineer_project.ai.providers.openai.OpenAI", MagicMock())
    config = LLMConfig(
        _env_file=None,  # type: ignore[call-arg]
        provider="openai",
        api_key="test-key",
        model="gpt-4o-mini",
    )
    openai_adapter = OpenAIProvider(config)
    ollama_adapter = OllamaProvider(config)

    assert isinstance(openai_adapter, BaseLLMProvider)
    assert isinstance(ollama_adapter, BaseLLMProvider)

    for method_name in ("generate", "generate_structured", "stream"):
        openai_sig = inspect.signature(getattr(openai_adapter, method_name))
        ollama_sig = inspect.signature(getattr(ollama_adapter, method_name))
        assert list(openai_sig.parameters) == list(ollama_sig.parameters)

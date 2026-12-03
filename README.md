# AI Engineer Project

A **FastAPI** backend and **multi-provider LLM gateway** built with modern Python tooling (`uv`), **PostgreSQL** (`SQLModel` + `Alembic`), **JWT authentication**, **structured data extraction**, **streaming**, **provider fallback**, and **token/latency/cost tracking**.

---

## 1. Project Overview & Architecture

The application separates API routes, database persistence, authentication, and LLM provider adapters behind a unified `LLMClient` interface:

```text
src/ai_engineer_project/
├── main.py                  # FastAPI app, Document CRUD, Auth, and /ai/* gateway routes
├── models.py                # SQLModel tables & Pydantic schemas (Document*, User*, Token)
├── database.py              # PostgreSQL engine & per-request Session dependency
├── security.py              # Argon2 password hashing & PyJWT access tokens
└── ai/
    ├── __init__.py          # Public AI package exports
    ├── config.py            # LLMConfig (pydantic-settings) from .env / environment
    ├── pricing.py           # ModelPricing, DEFAULT_MODEL_PRICING, estimate_cost_usd()
    ├── schemas.py           # AIGenerateRequest & DocumentExtraction schemas
    ├── client.py            # LLMClient: provider selection, fallback, metrics & cost tracking
    └── providers/
        ├── base.py          # BaseLLMProvider ABC, LLMResponse, LLMRequestMetrics, exceptions
        ├── ollama.py        # OllamaProvider (native /api/chat via httpx)
        ├── openai.py        # OpenAIProvider (openai SDK)
        └── mock.py          # MockProvider (deterministic offline fallback)
```

### FastAPI Endpoints
* **Health**: `GET /health` (verifies PostgreSQL connectivity)
* **Documents CRUD**: `POST /documents`, `GET /documents`, `GET /documents/{document_id}`, `PUT /documents/{document_id}`, `DELETE /documents/{document_id}`
* **Auth**: `POST /auth/register`, `POST /auth/login`, `GET /users/me` (Bearer JWT)
* **AI Gateway** (provider-agnostic via `get_llm_client` dependency):
  * `POST /ai/generate` → returns `LLMResponse`
  * `POST /ai/extract` → returns validated `DocumentExtraction`

---

## 2. Supported Providers

All providers implement `BaseLLMProvider` with a common interface (`generate()`, `generate_structured()`, `stream()`):

| Provider Key | Adapter Class | Transport / SDK | Notes |
| :--- | :--- | :--- | :--- |
| `ollama` | `OllamaProvider` | `httpx` → `/api/chat` | Default primary provider (`http://localhost:11434`). Supports native JSON schema `format` and NDJSON streaming. |
| `openai` | `OpenAIProvider` | `openai` SDK | Supports OpenAI and OpenAI-compatible `base_url` endpoints. |
| `mock` | `MockProvider` | In-memory | Deterministic offline provider; default fallback when `ollama` is primary. |

---

## 3. Environment Variable Configuration

Copy `.env.example` to `.env` and configure as needed:

```bash
cp .env.example .env
```

### LLM Gateway Settings (`LLMConfig`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `PRIMARY_PROVIDER` (or `LLM_PROVIDER`) | `ollama` | Primary provider (`ollama`, `openai`, or `mock`). |
| `FALLBACK_PROVIDER` (or `LLM_FALLBACK_PROVIDER`) | `mock` (when primary is `ollama`), else `None` | Optional fallback provider on temporary failures. |
| `LLM_API_KEY` | *(required)* | Provider API key (for local Ollama, any non-empty placeholder such as `ollama`). |
| `LLM_MODEL` | `llama3.2:3b` | Model name sent to the configured provider. |
| `LLM_BASE_URL` | `None` (`http://localhost:11434` for Ollama) | Custom base URL for Ollama or OpenAI-compatible endpoints. |
| `LLM_TIMEOUT_SECONDS` | `30.0` | Default request timeout in seconds (`> 0`). |
| `LLM_MODEL_PRICING` | `DEFAULT_MODEL_PRICING` | Optional JSON dict overriding/adding per-1M-token USD prices. |

### Database & Auth Settings

| Variable | Default | Description |
| :--- | :--- | :--- |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | `postgres` / `postgres` / `ai_engineer_db` | PostgreSQL credentials and database name. |
| `POSTGRES_HOST` / `POSTGRES_PORT` | `localhost` / `5432` | PostgreSQL host and port (`docker-compose.yaml` overrides host to `postgres`). |
| `JWT_SECRET_KEY` / `JWT_ALGORITHM` / `ACCESS_TOKEN_EXPIRE_MINUTES` | `change-me-in-production` / `HS256` / `30` | JWT signing and expiration settings. |

---

## 4. Structured Output & Repair Retry

`LLMClient.generate_structured(prompt, response_schema=...)` extracts typed Pydantic models (such as `DocumentExtraction` with `document_type`, `company`, `total >= 0`, and normalized uppercase `currency`):

1. Injects `response_schema.model_json_schema()` into the system prompt and enables structured JSON output (`response_format={"type": "json_object"}` for OpenAI; native `format` schema for Ollama).
2. Parses the JSON response and validates it with `response_schema.model_validate(...)`.
3. If JSON parsing or Pydantic validation fails on the first attempt, it sends the invalid output and validation error back to the model for **one repair retry** before raising `LLMClientError`.

---

## 5. Streaming, Timeouts & Error Handling

* **Incremental Streaming**: `LLMClient.stream()` (and `stream_message()` alias) yields text chunks as they arrive from the provider without buffering the full response.
* **Configurable Timeouts**: Requests enforce `LLMConfig.timeout_seconds` (default `30.0s`) and accept per-request `timeout_seconds` overrides on `generate()`, `generate_structured()`, and `stream()`.
* **Controlled Exception Hierarchy** (never exposes raw provider errors or API keys):
  * `LLMClientError` (base exception)
  * `LLMProviderError(LLMClientError)` — provider server errors (`5xx`) and general provider failures
  * `LLMRateLimitError(LLMProviderError)` — HTTP `429`
  * `LLMAuthenticationError(LLMProviderError)` — HTTP `401`
  * `LLMTimeoutError(LLMProviderError)` — request/stream timeout
  * `LLMConnectionError(LLMProviderError)` — network/transport failure
* **FastAPI HTTP Mapping** (`main.py`): `LLMTimeoutError` → `504`, `LLMRateLimitError` → `429`, `LLMConnectionError` → `503`, other `LLMClientError` → `502`.

---

## 6. Provider Fallback

```text
Request ─▶ Primary Provider
              ├── Success ─▶ Return response
              └── Failure ─▶ Temporary error? (Timeout, Network, 429, 5xx)
                                ├── Yes ─▶ Try Fallback Provider ─▶ Response or controlled error
                                └── No (HTTP 401 Auth or ValueError / Validation) ─▶ Raise immediately
```

Fallback triggers **only** on temporary failures (`LLMTimeoutError`, `LLMConnectionError`, `LLMRateLimitError`, `LLMProviderError` 5xx) and **never** on invalid API keys (`LLMAuthenticationError`) or invalid user input (`ValueError`).

---

## 7. Token, Latency & Cost Tracking

* **Token Usage & Metadata**: `LLMResponse` captures `provider`, `model`, `input_tokens`, `output_tokens`, and `total_tokens` (mapped from `usage.*` on OpenAI and `prompt_eval_count`/`eval_count` on Ollama, returning `None` when omitted by the provider).
* **Latency Tracking**: `LLMClient` uses `time.perf_counter()` to record `started_at`, `completed_at`, and `duration_ms` on `LLMResponse` (for `generate()`) and in `client.last_metrics` (`LLMRequestMetrics`, recorded across `generate()`, `generate_structured()`, `stream()`, and failed requests).
* **Estimated Cost Tracking**: `estimate_cost_usd()` in `pricing.py` calculates an **estimate** (labeled `estimated_cost_usd` on `LLMResponse` and `LLMRequestMetrics`) using configurable `ModelPricing`:

  $$\text{Estimated Cost (USD)} = \frac{\text{InputTokens} \times \text{InputPrice}}{1\text{M}} + \frac{\text{OutputTokens} \times \text{OutputPrice}}{1\text{M}}$$

  Returns `None` if token counts are unavailable or the model is not in `model_pricing`.

---

## 8. Installation & Testing Instructions

### Prerequisites
* Python `>= 3.14`
* [`uv`](https://docs.astral.sh/uv/)
* Docker & Docker Compose (for PostgreSQL)

### Install Dependencies & Start Services
```bash
uv sync
cp .env.example .env
docker compose up -d
uv run alembic upgrade head
```

### Run the API Server
```bash
uv run uvicorn ai_engineer_project.main:app --reload
# or: uv run ai-engineer-project
```
* API Base URL: `http://127.0.0.1:8000`
* Swagger UI: `http://127.0.0.1:8000/docs`

### Run Linting, Type Checking & Tests
```bash
# Linter & type checker
uv run ruff check .
uv run mypy src

# Offline unit tests (mocked LLM providers + in-memory SQLite auth; no Postgres or live API keys needed)
uv run pytest tests/test_ai_client.py tests/test_auth.py -v

# Full test suite (requires running PostgreSQL for tests/test_api.py)
uv run pytest -v
```

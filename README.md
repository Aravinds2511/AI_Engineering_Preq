# AI Engineer Project

## Setup & Running

### 1. Prerequisites
- Python `>= 3.14`
- [`uv`](https://docs.astral.sh/uv/) package manager
- Docker & Docker Compose

### 2. Install Dependencies
```bash
uv sync
```

### 3. Database Setup (PostgreSQL)

1. **Configure environment variables** (copy `.env.example` to `.env` and set values):
   ```bash
   cp .env.example .env
   ```

2. **Start PostgreSQL container:**
   ```bash
   docker compose up -d
   ```

3. **Apply database migrations:**
   ```bash
   uv run alembic upgrade head
   ```

4. **Check database records (optional):**
   ```bash
   docker compose exec postgres psql -U postgres -d ai_engineer_db -c "SELECT * FROM documents;"
   ```

### 4. Start the Development Server
```bash
uv run uvicorn ai_engineer_project.main:app --reload
```
Alternatively, use the package CLI entrypoint:
```bash
uv run ai-engineer-project
```

- API Base URL: `http://127.0.0.1:8000`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`

### 5. Run Tests
```bash
uv run pytest -v
```

*(Or run the full stack with Docker: `docker compose up --build -d`)*

---

## About the Project

A production-ready **FastAPI** backend built with modern Python tooling (`uv`), **PostgreSQL**, **JWT authentication**, and an **encapsulated LLM client** for structured data extraction.

---

## What We Have Implemented So Far

- **FastAPI, Document CRUD & AI Gateway API** (`src/ai_engineer_project/main.py`, `models.py`)
  - `GET /health` endpoint verifying PostgreSQL connectivity
  - Full CRUD endpoints: `POST /documents`, `GET /documents`, `GET /documents/{id}`, `PUT /documents/{id}`, `DELETE /documents/{id}`
  - Input validation via SQLModel/Pydantic (`filename`, `file_type`, `size_bytes`, optional `description`)
  - Provider-agnostic AI gateway endpoints: `POST /ai/generate` and `POST /ai/extract` wired via `get_llm_client` dependency and mapped to controlled HTTP errors (`429`, `502`, `503`, `504`)

- **PostgreSQL & Alembic Migrations** (`src/ai_engineer_project/database.py`, `migrations/`)
  - Database engine and per-request `Session` dependency (`get_session`)
  - Versioned schema migrations with Alembic (`documents` and `users` tables)

- **Authentication & Security** (`src/ai_engineer_project/security.py`)
  - Argon2 password hashing (`pwdlib[argon2]`)
  - `POST /auth/register` and `POST /auth/login` returning expiring JWT access tokens (`PyJWT`)
  - Protected `GET /users/me` endpoint validating `Authorization: Bearer <token>`

- **Multi-Provider LLM Gateway & Structured Outputs** (`src/ai_engineer_project/ai/`)
  - `config.py`: `LLMConfig` (`pydantic-settings`) loading `PRIMARY_PROVIDER` (default `ollama`), `FALLBACK_PROVIDER` (default `mock` for Ollama), `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`, and `LLM_TIMEOUT_SECONDS` (default `30.0`) from `.env`
  - `schemas.py`: `AIGenerateRequest` and `DocumentExtraction` (`document_type`, `company`, `total >= 0`, normalized `currency`)
  - `providers/`: Common `BaseLLMProvider` interface (`generate()`, `generate_structured()`, `stream()`) implemented by `OllamaProvider` (native `/api/chat` via `httpx`), `OpenAIProvider` (`openai` SDK), and `MockProvider` (offline fallback)
  - `client.py`: `LLMClient` routing requests through the configured primary provider with automatic fallback on temporary failures (timeouts, network errors, HTTP `429`/`5xx`)—never falling back on invalid API keys (`401`) or invalid user input—plus configurable per-request timeouts, streaming, and **one repair retry** on invalid structured output
  - Controlled, user-safe exception hierarchy (`LLMClientError`, `LLMProviderError`, `LLMTimeoutError`, `LLMRateLimitError`, `LLMAuthenticationError`, `LLMConnectionError`) without exposing raw provider errors or API keys

- **Docker & Automated CI/Testing** (`Dockerfile`, `docker-compose.yaml`, `.github/workflows/ci.yaml`, `tests/`)
  - Containerized API + PostgreSQL with persistent volume and health checks
  - GitHub Actions CI running `ruff` (linting), `mypy` (type checking), Alembic migrations, and `pytest`
  - Test suites covering Document API (`tests/test_api.py`), Auth/JWT (`tests/test_auth.py`), and mocked LLM providers, streaming, timeouts, error mapping, fallback logic, and AI gateway routes (`tests/test_ai_client.py`)

from typing import Annotated, NoReturn

import jwt
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel import Session, select

from ai_engineer_project.ai import (
    CostReport,
    DocumentExtraction,
    LLMClient,
    LLMClientError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
)
from ai_engineer_project.ai.schemas import AIGenerateRequest
from ai_engineer_project.database import get_session
from ai_engineer_project.models import (
    Document,
    DocumentCreate,
    DocumentRead,
    Token,
    User,
    UserCreate,
    UserRead,
)
from ai_engineer_project.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

app = FastAPI(title="AI Engineer Project")

security_scheme = HTTPBearer()
SessionDep = Annotated[Session, Depends(get_session)]
CredentialsDep = Annotated[HTTPAuthorizationCredentials, Depends(security_scheme)]


def _get_document_or_404(document_id: int, session: Session) -> Document:
    """Fetch a document by ID or raise a 404 HTTPException."""
    db_doc = session.get(Document, document_id)
    if not db_doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    return db_doc


@app.get("/health")
def health_check(session: SessionDep):
    # Executes a lightweight query to verify PostgreSQL connectivity
    session.exec(select(1))
    return {"status": "healthy"}


@app.post("/documents", response_model=DocumentRead)
def create_document(
    doc: DocumentCreate,
    session: SessionDep,
):
    db_doc = Document.model_validate(doc)
    session.add(db_doc)
    session.commit()
    session.refresh(db_doc)
    return db_doc


@app.get("/documents", response_model=list[DocumentRead])
def list_documents(session: SessionDep):
    return session.exec(select(Document)).all()


@app.get("/documents/{document_id}", response_model=DocumentRead)
def get_document(
    document_id: int,
    session: SessionDep,
):
    return _get_document_or_404(document_id, session)


@app.put("/documents/{document_id}", response_model=DocumentRead)
def update_document(
    document_id: int,
    doc: DocumentCreate,
    session: SessionDep,
):
    db_doc = _get_document_or_404(document_id, session)
    db_doc.sqlmodel_update(doc.model_dump())
    session.add(db_doc)
    session.commit()
    session.refresh(db_doc)
    return db_doc


@app.delete("/documents/{document_id}")
def delete_document(
    document_id: int,
    session: SessionDep,
):
    db_doc = _get_document_or_404(document_id, session)
    session.delete(db_doc)
    session.commit()
    return {"status": "deleted", "id": document_id}


@app.post("/auth/register", response_model=UserRead, status_code=status.HTTP_201_CREATED)
def register_user(
    user_in: UserCreate,
    session: SessionDep,
):
    existing = session.exec(
        select(User).where(User.username == user_in.username)
    ).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered",
        )
    db_user = User(
        username=user_in.username,
        hashed_password=hash_password(user_in.password),
    )
    session.add(db_user)
    session.commit()
    session.refresh(db_user)
    return db_user


@app.post("/auth/login", response_model=Token)
def login_user(
    credentials: UserCreate,
    session: SessionDep,
):
    db_user = session.exec(
        select(User).where(User.username == credentials.username)
    ).first()

    if not db_user or not verify_password(credentials.password, db_user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    access_token = create_access_token(data={"sub": str(db_user.id)})
    return Token(access_token=access_token)


def get_current_user(
    credentials: CredentialsDep,
    session: SessionDep,
) -> User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = decode_access_token(credentials.credentials)
        user_id = payload.get("sub")
        if user_id is None:
            raise credentials_exception
        user_id_int = int(user_id)
    except (jwt.InvalidTokenError, ValueError) as exc:
        raise credentials_exception from exc

    db_user = session.get(User, user_id_int)
    if db_user is None:
        raise credentials_exception
    return db_user


CurrentUserDep = Annotated[User, Depends(get_current_user)]


@app.get("/users/me", response_model=UserRead)
def read_current_user(current_user: CurrentUserDep):
    return current_user


def get_llm_client() -> LLMClient:
    """Initialize the configured LLM gateway client from environment settings."""
    return LLMClient()


LLMClientDep = Annotated[LLMClient, Depends(get_llm_client)]


def _raise_ai_http_error(exc: LLMClientError) -> NoReturn:
    """Translate controlled LLMClientError subclasses into HTTP status codes."""
    if isinstance(exc, LLMTimeoutError):
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        ) from exc
    if isinstance(exc, LLMRateLimitError):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    if isinstance(exc, LLMConnectionError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=str(exc),
    ) from exc


@app.post("/ai/generate", response_model=LLMResponse)
def generate_ai_response(
    request: AIGenerateRequest,
    llm_client: LLMClientDep,
) -> LLMResponse:
    """Send a prompt through the configured LLM provider without hardcoding providers."""
    try:
        temperature = 0.7 if request.temperature is None else request.temperature
        return llm_client.generate(
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            temperature=temperature,
        )
    except LLMClientError as exc:
        _raise_ai_http_error(exc)


@app.post("/ai/extract", response_model=DocumentExtraction)
def extract_document_data(
    request: AIGenerateRequest,
    llm_client: LLMClientDep,
) -> DocumentExtraction:
    """Extract structured document fields through the configured LLM provider."""
    try:
        temperature = 0.0 if request.temperature is None else request.temperature
        return llm_client.generate_structured(
            prompt=request.prompt,
            response_schema=DocumentExtraction,
            system_prompt=request.system_prompt,
            temperature=temperature,
        )
    except LLMClientError as exc:
        _raise_ai_http_error(exc)


@app.post("/ai/stream")
async def stream_ai_response(
    request: AIGenerateRequest,
    llm_client: LLMClientDep,
) -> StreamingResponse:
    """Stream response chunks asynchronously from the configured LLM provider."""
    temperature = 0.7 if request.temperature is None else request.temperature

    async def chunk_generator():
        try:
            async for chunk in llm_client.astream(
                prompt=request.prompt,
                system_prompt=request.system_prompt,
                temperature=temperature,
            ):
                yield chunk
        except LLMClientError as exc:
            _raise_ai_http_error(exc)

    return StreamingResponse(chunk_generator(), media_type="text/plain")


@app.get("/ai/cost-report", response_model=CostReport)
def get_ai_cost_report(llm_client: LLMClientDep) -> CostReport:
    """Return aggregated token, latency, and estimated cost metrics."""
    return llm_client.get_cost_report()
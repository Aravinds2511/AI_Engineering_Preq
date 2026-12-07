from typing import Literal

from pydantic import BaseModel, Field, field_validator


class LLMMessage(BaseModel):
    """Single message in an LLM conversation request."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = Field(min_length=1)


class LLMRequestLimits(BaseModel):
    """Execution limits for an LLM request."""

    max_tokens: int | None = Field(default=None, gt=0)
    timeout_seconds: float | None = Field(default=None, gt=0)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class LLMRequest(BaseModel):
    """Canonical request contract with messages, model, and execution limits."""

    messages: list[LLMMessage] = Field(min_length=1)
    model: str | None = Field(default=None, min_length=1)
    limits: LLMRequestLimits = Field(default_factory=LLMRequestLimits)
    task: str | None = Field(default=None, min_length=1)
    prompt_name: str | None = Field(default=None, min_length=1)
    prompt_version: str | None = Field(default=None, min_length=1)


class ClassificationResult(BaseModel):
    """Structured classification output."""

    label: str = Field(min_length=1, description="Selected label from allowed choices")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score between 0 and 1")
    reasoning: str = Field(min_length=1, description="Brief explanation for the label")


class SummaryResult(BaseModel):
    """Structured summarization output."""

    summary: str = Field(min_length=1, description="Concise summary of the input text")
    key_points: list[str] = Field(
        default_factory=list,
        description="Key bullet points extracted from the input text",
    )


class DocumentExtraction(BaseModel):
    """Structured data extracted from a document by an LLM."""

    document_type: str = Field(min_length=1, description="e.g. invoice, receipt, contract")
    company: str = Field(min_length=1, description="Issuing company or vendor name")
    total: float = Field(ge=0, description="Total amount, must be >= 0")
    currency: str = Field(min_length=3, max_length=10, description="Currency code, e.g. USD")

    @field_validator("currency")
    @classmethod
    def normalize_currency(cls, value: str) -> str:
        return value.strip().upper()


class AIGenerateRequest(BaseModel):
    """Request payload for provider-agnostic AI generation endpoints."""

    prompt: str = Field(min_length=1, description="User prompt sent to the configured LLM")
    system_prompt: str | None = Field(default=None, description="Optional system instruction")
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
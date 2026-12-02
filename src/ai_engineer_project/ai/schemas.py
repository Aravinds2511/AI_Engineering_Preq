from pydantic import BaseModel, Field, field_validator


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
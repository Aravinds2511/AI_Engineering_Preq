from typing import Any

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseSettings):
    """Configuration for the LLM client loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="LLM_",
        extra="ignore",
    )

    provider: str = Field(
        default="ollama",
        min_length=1,
        validation_alias=AliasChoices("PRIMARY_PROVIDER", "LLM_PROVIDER", "provider"),
    )
    fallback_provider: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "FALLBACK_PROVIDER", "LLM_FALLBACK_PROVIDER", "fallback_provider"
        ),
    )
    api_key: str = Field(min_length=1)
    model: str = Field(default="llama3.2:3b", min_length=1)
    base_url: str | None = None
    timeout_seconds: float = Field(default=30.0, gt=0)

    @field_validator("base_url", "fallback_provider", mode="before")
    @classmethod
    def empty_str_to_none(cls, value: str | None) -> str | None:
        """Convert empty string values from .env into None."""
        if value == "":
            return None
        return value

    def model_post_init(self, context: Any, /) -> None:
        """Default to mock fallback when Ollama is the primary provider."""
        if (
            self.provider.lower() == "ollama"
            and "fallback_provider" not in self.model_fields_set
        ):
            self.fallback_provider = "mock"

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Load LLM configuration from environment variables and .env."""
        return cls()  # type: ignore[call-arg]

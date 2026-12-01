from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseSettings):
    """Configuration for the LLM client loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="LLM_",
        extra="ignore",
    )

    provider: str = Field(default="openai", min_length=1)
    api_key: str = Field(min_length=1)
    model: str = Field(default="gpt-4o-mini", min_length=1)
    base_url: str | None = None
    timeout_seconds: float = Field(default=30.0, gt=0)

    @field_validator("base_url", mode="before")
    @classmethod
    def empty_str_to_none(cls, value: str | None) -> str | None:
        """Convert empty string base_url from .env into None."""
        if value == "":
            return None
        return value

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Load LLM configuration from environment variables and .env."""
        return cls()  # type: ignore[call-arg]

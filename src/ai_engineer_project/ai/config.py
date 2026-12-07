from typing import Any

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_engineer_project.ai.pricing import DEFAULT_MODEL_PRICING, ModelPricing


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
    max_retries: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Maximum retry attempts on transient provider failures.",
    )
    retry_base_delay_seconds: float = Field(default=0.5, ge=0.0)
    retry_max_delay_seconds: float = Field(default=8.0, ge=0.0)
    task_models: dict[str, str] = Field(
        default_factory=dict,
        description="Optional mapping from task name (e.g. 'classify') to model name.",
    )
    cache_enabled: bool = Field(
        default=False,
        description="Enable in-memory exact-match caching for deterministic tests/evals.",
    )
    model_pricing: dict[str, ModelPricing] = Field(
        default_factory=lambda: dict(DEFAULT_MODEL_PRICING),
        description="Configurable per-model pricing in USD per 1M tokens.",
    )

    @field_validator("base_url", "fallback_provider", mode="before")
    @classmethod
    def empty_str_to_none(cls, value: str | None) -> str | None:
        """Convert empty string values from .env into None."""
        if value == "":
            return None
        return value

    def model_post_init(self, context: Any, /) -> None:
        """Default to mock fallback for Ollama and merge custom model pricing."""
        if (
            self.provider.lower() == "ollama"
            and "fallback_provider" not in self.model_fields_set
        ):
            self.fallback_provider = "mock"
        if "model_pricing" in self.model_fields_set:
            self.model_pricing = {**DEFAULT_MODEL_PRICING, **self.model_pricing}

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Load LLM configuration from environment variables and .env."""
        return cls()  # type: ignore[call-arg]

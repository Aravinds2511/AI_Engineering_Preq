from pydantic import BaseModel, Field


class ModelPricing(BaseModel):
    """Estimated per-million-token pricing (in USD) for a model."""

    input_price_per_million: float = Field(ge=0, description="Estimated USD per 1M input tokens")
    output_price_per_million: float = Field(ge=0, description="Estimated USD per 1M output tokens")


DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    # OpenAI models (estimated USD per 1M tokens)
    "gpt-4o-mini": ModelPricing(input_price_per_million=0.15, output_price_per_million=0.60),
    "gpt-4o": ModelPricing(input_price_per_million=2.50, output_price_per_million=10.00),
    "gpt-4.1-mini": ModelPricing(input_price_per_million=0.40, output_price_per_million=1.60),
    "gpt-4.1": ModelPricing(input_price_per_million=2.00, output_price_per_million=8.00),
    # Local Ollama & offline mock models ($0.00 API cost)
    "llama3.2:3b": ModelPricing(input_price_per_million=0.0, output_price_per_million=0.0),
    "llama3.2:1b": ModelPricing(input_price_per_million=0.0, output_price_per_million=0.0),
    "qwen2.5:3b": ModelPricing(input_price_per_million=0.0, output_price_per_million=0.0),
    "gemma2:2b": ModelPricing(input_price_per_million=0.0, output_price_per_million=0.0),
    "mock": ModelPricing(input_price_per_million=0.0, output_price_per_million=0.0),
}


def estimate_cost_usd(
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float | None:
    """Calculate estimated request cost in USD from token counts and model pricing.

    Returns None when token counts are unavailable or the model has no configured pricing.
    """
    if input_tokens is None or output_tokens is None:
        return None

    table = pricing_table if pricing_table is not None else DEFAULT_MODEL_PRICING
    pricing = table.get(model) or table.get(model.strip().lower())
    if pricing is None:
        return None

    estimated_cost = (
        (input_tokens * pricing.input_price_per_million) / 1_000_000
        + (output_tokens * pricing.output_price_per_million) / 1_000_000
    )
    return round(estimated_cost, 8)

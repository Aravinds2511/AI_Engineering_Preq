from collections.abc import Sequence

from pydantic import BaseModel, Field

from ai_engineer_project.ai.providers.base import LLMRequestMetrics


class ModelCostSummary(BaseModel):
    """Aggregated usage and estimated cost for a single model."""

    model: str
    requests: int = 0
    successful_requests: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class CostReport(BaseModel):
    """Aggregated cost, token, and request report across recorded LLM calls."""

    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    cache_hits: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_estimated_cost_usd: float = 0.0
    total_duration_ms: float = 0.0
    by_model: dict[str, ModelCostSummary] = Field(default_factory=dict)

    @classmethod
    def from_metrics(cls, metrics: Sequence[LLMRequestMetrics]) -> CostReport:
        """Build a CostReport from a sequence of LLMRequestMetrics records."""
        by_model: dict[str, ModelCostSummary] = {}
        total_requests = len(metrics)
        successful_requests = 0
        failed_requests = 0
        cache_hits = 0
        total_input_tokens = 0
        total_output_tokens = 0
        total_tokens = 0
        total_cost = 0.0
        total_duration_ms = 0.0

        for item in metrics:
            if item.success:
                successful_requests += 1
            else:
                failed_requests += 1
            if item.cache_hit:
                cache_hits += 1

            in_tok = item.input_tokens or 0
            out_tok = item.output_tokens or 0
            tot_tok = item.total_tokens if item.total_tokens is not None else (in_tok + out_tok)
            cost = item.estimated_cost_usd or 0.0

            total_input_tokens += in_tok
            total_output_tokens += out_tok
            total_tokens += tot_tok
            total_cost += cost
            total_duration_ms += item.duration_ms

            summary = by_model.get(item.model)
            if summary is None:
                summary = ModelCostSummary(model=item.model)
                by_model[item.model] = summary

            summary.requests += 1
            if item.success:
                summary.successful_requests += 1
            if item.cache_hit:
                summary.cache_hits += 1
            summary.input_tokens += in_tok
            summary.output_tokens += out_tok
            summary.total_tokens += tot_tok
            summary.estimated_cost_usd = round(summary.estimated_cost_usd + cost, 8)

        return cls(
            total_requests=total_requests,
            successful_requests=successful_requests,
            failed_requests=failed_requests,
            cache_hits=cache_hits,
            total_input_tokens=total_input_tokens,
            total_output_tokens=total_output_tokens,
            total_tokens=total_tokens,
            total_estimated_cost_usd=round(total_cost, 8),
            total_duration_ms=round(total_duration_ms, 3),
            by_model=by_model,
        )

    def format_summary(self) -> str:
        """Render a concise human-readable cost and usage summary."""
        lines = [
            (
                f"Requests: {self.total_requests} "
                f"(ok={self.successful_requests}, failed={self.failed_requests}, cache_hits={self.cache_hits})"
            ),
            f"Tokens: input={self.total_input_tokens}, output={self.total_output_tokens}, total={self.total_tokens}",
            f"Estimated Cost (USD): ${self.total_estimated_cost_usd:.6f}",
            f"Total Latency: {self.total_duration_ms:.1f} ms",
        ]
        if self.by_model:
            lines.append("By Model:")
            for model_name, summary in sorted(self.by_model.items()):
                lines.append(
                    f"  - {model_name}: requests={summary.requests}, "
                    f"tokens={summary.total_tokens}, cost=${summary.estimated_cost_usd:.6f}"
                )
        return "\n".join(lines)

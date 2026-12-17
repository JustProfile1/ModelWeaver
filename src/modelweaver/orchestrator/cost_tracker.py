"""Real-time Cloud vs Edge token accounting and API cost savings calculator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TokenUsage:
    """Recorded token usage for one inference call."""

    tier: str  # "cloud" or "edge"
    role: str  # "planner" | "edge_worker" | "escalation" | "verifier"
    variant: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float


@dataclass
class CostBreakdown:
    """Comparison of actual Cloud-Edge hybrid cost against an All-Cloud baseline."""

    cloud_prompt_tokens: int
    cloud_completion_tokens: int
    edge_prompt_tokens: int
    edge_completion_tokens: int
    total_tokens: int
    edge_offload_ratio_pct: float
    actual_hybrid_cost_usd: float
    all_cloud_baseline_cost_usd: float
    cost_saved_usd: float
    cost_savings_pct: float
    calls: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cloud_prompt_tokens": self.cloud_prompt_tokens,
            "cloud_completion_tokens": self.cloud_completion_tokens,
            "edge_prompt_tokens": self.edge_prompt_tokens,
            "edge_completion_tokens": self.edge_completion_tokens,
            "total_tokens": self.total_tokens,
            "edge_offload_ratio_pct": round(self.edge_offload_ratio_pct, 2),
            "actual_hybrid_cost_usd": round(self.actual_hybrid_cost_usd, 6),
            "all_cloud_baseline_cost_usd": round(self.all_cloud_baseline_cost_usd, 6),
            "cost_saved_usd": round(self.cost_saved_usd, 6),
            "cost_savings_pct": round(self.cost_savings_pct, 2),
            "calls": list(self.calls),
        }


class CostTracker:
    """Tracks token consumption and USD spend across cloud & edge agents."""

    def __init__(
        self,
        cloud_input_cost_per_1m: float = 2.50,
        cloud_output_cost_per_1m: float = 10.00,
    ) -> None:
        self.cloud_input_cost_per_1m = cloud_input_cost_per_1m
        self.cloud_output_cost_per_1m = cloud_output_cost_per_1m
        self._records: list[TokenUsage] = []

    def price_as_cloud(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            (prompt_tokens / 1_000_000.0) * self.cloud_input_cost_per_1m
            + (completion_tokens / 1_000_000.0) * self.cloud_output_cost_per_1m
        )

    def record(
        self,
        tier: str,
        role: str,
        variant: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float | None = None,
    ) -> TokenUsage:
        computed_cost = (
            cost_usd
            if cost_usd is not None
            else (self.price_as_cloud(prompt_tokens, completion_tokens) if tier == "cloud" else 0.0)
        )
        entry = TokenUsage(
            tier=tier,
            role=role,
            variant=variant,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=computed_cost,
        )
        self._records.append(entry)
        return entry

    def summarize(self) -> CostBreakdown:
        cloud_in = sum(r.prompt_tokens for r in self._records if r.tier == "cloud")
        cloud_out = sum(r.completion_tokens for r in self._records if r.tier == "cloud")
        edge_in = sum(r.prompt_tokens for r in self._records if r.tier == "edge")
        edge_out = sum(r.completion_tokens for r in self._records if r.tier == "edge")

        total_in = cloud_in + edge_in
        total_out = cloud_out + edge_out
        total_tokens = total_in + total_out
        edge_tokens = edge_in + edge_out
        offload_pct = (edge_tokens / total_tokens * 100.0) if total_tokens > 0 else 0.0

        actual_cost = sum(r.cost_usd for r in self._records)
        all_cloud_cost = self.price_as_cloud(total_in, total_out)
        saved_usd = max(0.0, all_cloud_cost - actual_cost)
        savings_pct = (saved_usd / all_cloud_cost * 100.0) if all_cloud_cost > 0 else 0.0

        return CostBreakdown(
            cloud_prompt_tokens=cloud_in,
            cloud_completion_tokens=cloud_out,
            edge_prompt_tokens=edge_in,
            edge_completion_tokens=edge_out,
            total_tokens=total_tokens,
            edge_offload_ratio_pct=offload_pct,
            actual_hybrid_cost_usd=actual_cost,
            all_cloud_baseline_cost_usd=all_cloud_cost,
            cost_saved_usd=saved_usd,
            cost_savings_pct=savings_pct,
            calls=[
                {
                    "tier": r.tier,
                    "role": r.role,
                    "variant": r.variant,
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "cost_usd": round(r.cost_usd, 6),
                }
                for r in self._records
            ],
        )

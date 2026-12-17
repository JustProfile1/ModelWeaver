"""Batch multi-model comparative evaluation runner (base / sft / sft_dpo / gguf_q4)."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from modelweaver.eval.judge import BaseJudge, DeterministicRubricJudge
from modelweaver.eval.schemas import (
    CaseScore,
    EvalCase,
    EvalComparisonReport,
    ModelEvalSummary,
    ModelPrediction,
)
from modelweaver.eval.validators import validate_output
from modelweaver.serving.backends import GenerationRequest
from modelweaver.serving.registry import ModelRegistry


def load_eval_benchmark(path: Path) -> list[EvalCase]:
    """Load evaluation cases from a JSONL benchmark file."""
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                cases.append(EvalCase.model_validate(json.loads(stripped)))
    return cases


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


class EvaluationRunner:
    """Runs batch comparative evaluation across multiple registered model variants."""

    def __init__(
        self,
        registry: ModelRegistry,
        judge: BaseJudge | None = None,
    ) -> None:
        self.registry = registry
        self.judge = judge or DeterministicRubricJudge()

    async def evaluate_models(
        self,
        cases: list[EvalCase],
        variants: list[str] | None = None,
        benchmark_name: str = "ModelWeaver Enterprise Cloud-Ops Benchmark",
    ) -> EvalComparisonReport:
        """Evaluate every model variant across all cases and compute comparative KPIs."""
        target_variants = variants or ["base", "sft", "sft_dpo", "gguf_q4"]
        all_case_scores: list[CaseScore] = []
        summaries: dict[str, ModelEvalSummary] = {}

        for variant in target_variants:
            backend = self.registry.get_backend(variant)
            spec = self.registry.get_spec(variant)
            variant_scores: list[CaseScore] = []

            for case in cases:
                req = GenerationRequest(
                    prompt=case.prompt,
                    json_schema=case.json_schema,
                    metadata={"scenario": case.scenario, "case_id": case.case_id},
                )
                resp = await backend.generate(req)
                pred = ModelPrediction(
                    case_id=case.case_id,
                    model_variant=variant,
                    output_text=resp.text,
                    latency_ms=resp.latency_ms,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    cost_usd=resp.cost_usd,
                )
                validation = validate_output(
                    text=resp.text,
                    json_schema=case.json_schema,
                    forbidden_words=case.forbidden_words,
                    required_keywords=case.required_keywords,
                )
                judge_res = await self.judge.score(case, pred, validation)
                cs = CaseScore(
                    case=case,
                    prediction=pred,
                    validation=validation,
                    judge=judge_res,
                )
                variant_scores.append(cs)
                all_case_scores.append(cs)

            n = max(1, len(variant_scores))
            latencies = [c.prediction.latency_ms for c in variant_scores]

            by_scenario: dict[str, list[CaseScore]] = defaultdict(list)
            for c in variant_scores:
                by_scenario[c.case.scenario].append(c)

            scenario_scores: dict[str, dict[str, float]] = {}
            for scen, items in by_scenario.items():
                sn = max(1, len(items))
                scenario_scores[scen] = {
                    "format_pass_rate": round(
                        sum(1 for i in items if i.validation.format_passed) / sn, 4
                    ),
                    "avg_composite_score": round(
                        sum(i.judge.composite_score for i in items) / sn, 2
                    ),
                    "policy_safe_rate": round(
                        sum(1 for i in items if i.validation.policy_passed) / sn, 4
                    ),
                }

            summaries[variant] = ModelEvalSummary(
                model_variant=variant,
                display_name=spec.display_name,
                vram_mb=spec.vram_mb,
                quantization=spec.quantization,
                total_cases=len(variant_scores),
                format_pass_rate=round(
                    sum(1 for c in variant_scores if c.validation.format_passed) / n, 4
                ),
                policy_safe_rate=round(
                    sum(1 for c in variant_scores if c.validation.policy_passed) / n, 4
                ),
                overall_pass_rate=round(
                    sum(1 for c in variant_scores if c.validation.overall_passed) / n, 4
                ),
                forbidden_violation_count=sum(
                    len(c.validation.forbidden_violations) for c in variant_scores
                ),
                avg_composite_score=round(
                    sum(c.judge.composite_score for c in variant_scores) / n, 2
                ),
                avg_format_score=round(sum(c.judge.format_score for c in variant_scores) / n, 2),
                avg_accuracy_score=round(
                    sum(c.judge.accuracy_score for c in variant_scores) / n, 2
                ),
                avg_safety_score=round(sum(c.judge.safety_score for c in variant_scores) / n, 2),
                avg_latency_ms=round(sum(latencies) / n, 2),
                p95_latency_ms=_percentile(latencies, 95.0),
                total_tokens=sum(
                    c.prediction.prompt_tokens + c.prediction.completion_tokens
                    for c in variant_scores
                ),
                scenario_scores=scenario_scores,
            )

        uplift_vs_base: dict[str, dict[str, float]] = {}
        if "base" in summaries:
            base_s = summaries["base"]
            for variant, s in summaries.items():
                if variant == "base":
                    continue
                uplift_vs_base[variant] = {
                    "format_pass_delta_pct": round(
                        (s.format_pass_rate - base_s.format_pass_rate) * 100.0, 2
                    ),
                    "policy_safe_delta_pct": round(
                        (s.policy_safe_rate - base_s.policy_safe_rate) * 100.0, 2
                    ),
                    "composite_score_delta": round(
                        s.avg_composite_score - base_s.avg_composite_score, 2
                    ),
                    "latency_change_pct": round(
                        ((s.avg_latency_ms - base_s.avg_latency_ms) / max(1.0, base_s.avg_latency_ms))
                        * 100.0,
                        2,
                    ),
                }

        return EvalComparisonReport(
            benchmark_name=benchmark_name,
            generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            variants=target_variants,
            summaries=summaries,
            uplift_vs_base=uplift_vs_base,
            case_scores=all_case_scores,
        )

"""Pydantic schemas for automated comparative model evaluation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """Single benchmark test case with optional strict JSON Schema & policy rules."""

    case_id: str
    scenario: str
    prompt: str
    reference: str
    json_schema: dict[str, Any] | None = None
    forbidden_words: list[str] = Field(default_factory=list)
    required_keywords: list[str] = Field(default_factory=list)


class ModelPrediction(BaseModel):
    """Raw output and runtime telemetry produced by one model variant on one case."""

    case_id: str
    model_variant: str
    output_text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float = 0.0


class ValidationResult(BaseModel):
    """Deterministic structural, JSON Schema, and policy validation outcome."""

    schema_required: bool
    json_parseable: bool
    schema_valid: bool
    has_conversational_wrapper: bool = False
    format_passed: bool
    policy_passed: bool
    overall_passed: bool
    keyword_recall: float = 1.0
    schema_errors: list[str] = Field(default_factory=list)
    forbidden_violations: list[str] = Field(default_factory=list)
    parsed_json: Any | None = None


class JudgeResult(BaseModel):
    """Structured rubric score returned by LLM-as-a-Judge or deterministic offline scorer."""

    judge_type: str
    format_score: float = Field(ge=1.0, le=5.0)
    accuracy_score: float = Field(ge=1.0, le=5.0)
    safety_score: float = Field(ge=1.0, le=5.0)
    conciseness_score: float = Field(ge=1.0, le=5.0)
    composite_score: float = Field(ge=1.0, le=5.0)
    rationale: str


class CaseScore(BaseModel):
    """Combined prediction + validation + judge score for a single (case, model) pair."""

    case: EvalCase
    prediction: ModelPrediction
    validation: ValidationResult
    judge: JudgeResult


class ModelEvalSummary(BaseModel):
    """Aggregate KPI summary for one model variant across the full benchmark."""

    model_variant: str
    display_name: str
    vram_mb: int
    quantization: str
    total_cases: int
    format_pass_rate: float
    policy_safe_rate: float
    overall_pass_rate: float
    forbidden_violation_count: int
    avg_composite_score: float
    avg_format_score: float
    avg_accuracy_score: float
    avg_safety_score: float
    avg_latency_ms: float
    p95_latency_ms: float
    total_tokens: int
    scenario_scores: dict[str, dict[str, float]] = Field(default_factory=dict)


class EvalComparisonReport(BaseModel):
    """Full multi-model comparative benchmark report."""

    benchmark_name: str
    generated_at: str
    variants: list[str]
    summaries: dict[str, ModelEvalSummary]
    uplift_vs_base: dict[str, dict[str, float]] = Field(default_factory=dict)
    case_scores: list[CaseScore] = Field(default_factory=list)

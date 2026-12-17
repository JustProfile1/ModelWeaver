"""Automated comparative evaluation, validators, LLM-as-a-Judge, double-blind review, and HTML reporting."""

from modelweaver.eval.double_blind import (
    BlindJudgment,
    BlindReviewReport,
    compute_cohens_kappa,
    create_blind_review_sheet,
    score_blind_reviews,
)
from modelweaver.eval.judge import BaseJudge, DeterministicRubricJudge, OpenAICompatibleJudge
from modelweaver.eval.reporter import export_report, render_eval_html
from modelweaver.eval.runner import EvaluationRunner, load_eval_benchmark
from modelweaver.eval.schemas import (
    CaseScore,
    EvalCase,
    EvalComparisonReport,
    JudgeResult,
    ModelEvalSummary,
    ModelPrediction,
    ValidationResult,
)
from modelweaver.eval.validators import validate_output

__all__ = [
    "EvalCase",
    "ModelPrediction",
    "ValidationResult",
    "JudgeResult",
    "CaseScore",
    "ModelEvalSummary",
    "EvalComparisonReport",
    "validate_output",
    "BaseJudge",
    "DeterministicRubricJudge",
    "OpenAICompatibleJudge",
    "BlindJudgment",
    "BlindReviewReport",
    "create_blind_review_sheet",
    "score_blind_reviews",
    "compute_cohens_kappa",
    "EvaluationRunner",
    "load_eval_benchmark",
    "export_report",
    "render_eval_html",
]

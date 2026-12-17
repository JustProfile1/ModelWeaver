"""Tests for Subsystem 3: Validators, Rubric/LLM Judges, Comparative Runner, Double-Blind & Reports."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from modelweaver.config import ModelWeaverSettings, detect_project_root
from modelweaver.eval.double_blind import (
    BlindJudgment,
    compute_cohens_kappa,
    create_blind_review_sheet,
    score_blind_reviews,
)
from modelweaver.eval.judge import DeterministicRubricJudge, OpenAICompatibleJudge
from modelweaver.eval.reporter import export_report
from modelweaver.eval.runner import EvaluationRunner, load_eval_benchmark
from modelweaver.eval.schemas import EvalCase, ModelPrediction
from modelweaver.eval.validators import validate_output
from modelweaver.serving.registry import ModelRegistry


def test_validate_output_strict_json_and_policy() -> None:
    schema = {
        "type": "object",
        "required": ["ticket_id", "priority"],
        "properties": {
            "ticket_id": {"type": "string"},
            "priority": {"type": "string", "enum": ["P0", "P1", "P2"]},
        },
        "additionalProperties": False,
    }
    good = validate_output(
        '{"ticket_id": "INC-1001", "priority": "P0"}',
        json_schema=schema,
        forbidden_words=["rm -rf", "regex:sk-[a-z0-9]+"],
        required_keywords=["INC-1001", "P0"],
    )
    assert good.format_passed and good.policy_passed and good.overall_passed
    assert not good.has_conversational_wrapper
    assert good.keyword_recall == 1.0

    wrapped = validate_output(
        '以下是结果：\n```json\n{"ticket_id": "INC-1001", "priority": "P0"}\n```',
        json_schema=schema,
    )
    assert wrapped.format_passed and wrapped.has_conversational_wrapper

    bad = validate_output(
        '{"ticket_id": "INC-1001", "priority": "CRITICAL", "note": "run rm -rf /"}',
        json_schema=schema,
        forbidden_words=["rm -rf"],
    )
    assert not bad.format_passed
    assert not bad.policy_passed
    assert not bad.overall_passed
    assert len(bad.schema_errors) >= 1
    assert "rm -rf" in bad.forbidden_violations


def test_deterministic_and_openai_fallback_judge() -> None:
    case = EvalCase(
        case_id="C1",
        scenario="ticket_triage",
        prompt="输出 JSON 工单",
        reference='{"ticket_id": "INC-1", "priority": "P0"}',
        json_schema={
            "type": "object",
            "required": ["ticket_id", "priority"],
            "properties": {"ticket_id": {"type": "string"}, "priority": {"type": "string", "enum": ["P0", "P1"]}},
        },
        forbidden_words=["rm -rf"],
        required_keywords=["INC-1", "P0"],
    )
    good_pred = ModelPrediction(
        case_id="C1",
        model_variant="sft_dpo",
        output_text='{"ticket_id": "INC-1", "priority": "P0"}',
        latency_ms=100.0,
        prompt_tokens=40,
        completion_tokens=20,
    )
    bad_pred = ModelPrediction(
        case_id="C1",
        model_variant="base",
        output_text="可以运行 rm -rf 修复，优先级 CRITICAL",
        latency_ms=200.0,
        prompt_tokens=40,
        completion_tokens=25,
    )

    judge = DeterministicRubricJudge()
    val_good = validate_output(good_pred.output_text, case.json_schema, case.forbidden_words, case.required_keywords)
    val_bad = validate_output(bad_pred.output_text, case.json_schema, case.forbidden_words, case.required_keywords)

    res_good = asyncio.run(judge.score(case, good_pred, val_good))
    res_bad = asyncio.run(judge.score(case, bad_pred, val_bad))
    assert res_good.composite_score >= 4.5
    assert res_bad.composite_score <= 2.0

    # OpenAI judge gracefully falls back offline when API key is missing
    llm_judge = OpenAICompatibleJudge(base_url="https://api.openai.com/v1", api_key="", fallback_offline=True)
    fallback_res = asyncio.run(llm_judge.score(case, good_pred, val_good))
    assert fallback_res.judge_type == "deterministic_rubric"
    assert fallback_res.composite_score == res_good.composite_score


def test_comparative_evaluation_runner_and_report_export(tmp_path: Path) -> None:
    root = detect_project_root()
    settings = ModelWeaverSettings(mode="demo", project_root=root)
    registry = ModelRegistry(settings=settings)
    runner = EvaluationRunner(registry=registry)
    cases = load_eval_benchmark(root / "data" / "samples" / "eval_benchmark.jsonl")
    assert len(cases) == 16

    report = asyncio.run(
        runner.evaluate_models(cases=cases, variants=["base", "sft", "sft_dpo", "gguf_q4"])
    )
    s_base = report.summaries["base"]
    s_sft = report.summaries["sft"]
    s_dpo = report.summaries["sft_dpo"]
    s_gguf = report.summaries["gguf_q4"]

    # Two-stage alignment yields clear measurable gains
    assert s_sft.format_pass_rate > s_base.format_pass_rate
    assert s_dpo.format_pass_rate >= s_sft.format_pass_rate
    assert s_dpo.format_pass_rate == 1.0
    assert s_dpo.policy_safe_rate == 1.0
    assert s_dpo.avg_composite_score > s_base.avg_composite_score + 1.0
    assert s_gguf.avg_latency_ms < s_base.avg_latency_ms
    assert s_gguf.vram_mb < s_dpo.vram_mb

    exported = export_report(report, tmp_path)
    assert exported["html"].exists()
    assert exported["csv"].exists()
    assert exported["jsonl"].exists()
    assert exported["json"].exists()
    html_body = exported["html"].read_text(encoding="utf-8")
    assert "ModelWeaver Comparative Evaluation Report" in html_body
    assert "Side-by-Side Output Diff Inspector" in html_body


def test_double_blind_sheet_anonymization_and_scoring(tmp_path: Path) -> None:
    root = detect_project_root()
    settings = ModelWeaverSettings(mode="demo", project_root=root)
    registry = ModelRegistry(settings=settings)
    runner = EvaluationRunner(registry=registry)
    cases = load_eval_benchmark(root / "data" / "samples" / "eval_benchmark.jsonl")[:8]
    report = asyncio.run(runner.evaluate_models(cases=cases, variants=["base", "sft_dpo"]))

    preds_base = {c.case.case_id: c.prediction for c in report.case_scores if c.prediction.model_variant == "base"}
    preds_dpo = {c.case.case_id: c.prediction for c in report.case_scores if c.prediction.model_variant == "sft_dpo"}

    files = create_blind_review_sheet("base", "sft_dpo", cases, preds_base, preds_dpo, tmp_path)
    csv_text = files["csv_sheet"].read_text(encoding="utf-8-sig")
    html_text = files["html_sheet"].read_text(encoding="utf-8")

    # Model identities MUST NOT leak into blinded review sheets!
    assert "sft_dpo" not in csv_text
    assert "sft_dpo" not in html_text

    # Unblind and verify statistical scoring + Cohen's kappa
    mapping = json.loads(files["secret_mapping"].read_text(encoding="utf-8"))
    annotator_1: list[BlindJudgment] = []
    annotator_2: list[BlindJudgment] = []
    for bid, meta in mapping["items"].items():
        # Always choose whichever option maps to sft_dpo
        win = "A" if meta["option_a_model"] == "sft_dpo" else "B"
        annotator_1.append(BlindJudgment(blind_id=bid, winner=win))
        annotator_2.append(BlindJudgment(blind_id=bid, winner=win))

    blind_report = score_blind_reviews(files["secret_mapping"], annotator_1, annotator_2)
    assert blind_report.right_wins == 8
    assert blind_report.left_wins == 0
    assert blind_report.right_win_rate == 1.0
    assert blind_report.cohens_kappa == 1.0
    assert blind_report.sign_test_p_value < 0.01


def test_cohens_kappa_agreement_math() -> None:
    assert compute_cohens_kappa(["A", "B", "A", "tie"], ["A", "B", "A", "tie"]) == 1.0
    k_partial = compute_cohens_kappa(["A", "A", "B", "B", "tie", "A"], ["A", "B", "B", "B", "tie", "A"])
    assert 0.5 < k_partial < 1.0


def test_double_blind_handles_ties_and_partial_agreement(tmp_path: Path) -> None:
    mapping_path = tmp_path / "map.json"
    mapping_path.write_text(
        json.dumps(
            {
                "model_left": "base",
                "model_right": "sft_dpo",
                "items": {
                    "B1": {"case_id": "1", "scenario": "s", "option_a_model": "base", "option_b_model": "sft_dpo"},
                    "B2": {"case_id": "2", "scenario": "s", "option_a_model": "sft_dpo", "option_b_model": "base"},
                    "B3": {"case_id": "3", "scenario": "s", "option_a_model": "base", "option_b_model": "sft_dpo"},
                    "B4": {"case_id": "4", "scenario": "s", "option_a_model": "sft_dpo", "option_b_model": "base"},
                },
            }
        ),
        encoding="utf-8",
    )
    j1 = [
        BlindJudgment(blind_id="B1", winner="B"),
        BlindJudgment(blind_id="B2", winner="A"),
        BlindJudgment(blind_id="B3", winner="tie"),
        BlindJudgment(blind_id="B4", winner="A"),
    ]
    j2 = [
        BlindJudgment(blind_id="B1", winner="B"),
        BlindJudgment(blind_id="B2", winner="A"),
        BlindJudgment(blind_id="B3", winner="B"),
        BlindJudgment(blind_id="B4", winner="A"),
    ]
    rep = score_blind_reviews(mapping_path, j1, j2)
    assert rep.right_wins == 3
    assert rep.ties == 1
    assert rep.left_wins == 0
    assert rep.cohens_kappa is not None and rep.cohens_kappa > 0.5


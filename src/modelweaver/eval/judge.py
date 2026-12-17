"""LLM-as-a-Judge (OpenAI-compatible) and deterministic offline rubric scorer."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

import httpx

from modelweaver.data.quality_filter import compute_ngram_repetition_ratio, extract_json_payload
from modelweaver.eval.schemas import EvalCase, JudgeResult, ModelPrediction, ValidationResult

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_\-]+|[\u4e00-\u9fff]")


def _clamp_score(value: float) -> float:
    return round(max(1.0, min(5.0, value)), 2)


def _token_f1(pred: str, ref: str) -> float:
    p_toks = set(_TOKEN_RE.findall(pred.lower()))
    r_toks = set(_TOKEN_RE.findall(ref.lower()))
    if not p_toks or not r_toks:
        return 0.0
    inter = len(p_toks & r_toks)
    prec = inter / len(p_toks)
    rec = inter / len(r_toks)
    if prec + rec == 0:
        return 0.0
    return 2.0 * prec * rec / (prec + rec)


class BaseJudge(ABC):
    """Abstract evaluation judge scoring model outputs on a 1-5 multi-axis rubric."""

    @abstractmethod
    async def score(
        self,
        case: EvalCase,
        prediction: ModelPrediction,
        validation: ValidationResult,
    ) -> JudgeResult:
        """Return structured JudgeResult."""


class DeterministicRubricJudge(BaseJudge):
    """Transparent, reproducible offline rubric scorer requiring zero external API calls."""

    async def score(
        self,
        case: EvalCase,
        prediction: ModelPrediction,
        validation: ValidationResult,
    ) -> JudgeResult:
        notes: list[str] = []

        # 1. Format adherence score
        if validation.schema_required:
            if validation.format_passed and not validation.has_conversational_wrapper:
                format_score = 5.0
                notes.append("Strict raw JSON Schema passed")
            elif validation.format_passed and validation.has_conversational_wrapper:
                format_score = 4.2
                notes.append("Schema passed inside markdown/text wrapper")
            elif validation.json_parseable:
                format_score = 2.2
                notes.append(f"JSON parsed but failed schema ({len(validation.schema_errors)} errors)")
            else:
                format_score = 1.2
                notes.append("Failed JSON extraction")
        else:
            format_score = 4.8 if len(prediction.output_text.strip()) >= 25 else 2.5

        # 2. Semantic & field-level accuracy score
        ref_json, ref_err = extract_json_payload(case.reference)
        if (
            validation.schema_required
            and ref_err is None
            and isinstance(ref_json, dict)
            and isinstance(validation.parsed_json, dict)
        ):
            matched_fields = 0.0
            total_fields = max(1, len(ref_json))
            for k, ref_val in ref_json.items():
                if k not in validation.parsed_json:
                    continue
                pred_val = validation.parsed_json[k]
                if pred_val == ref_val:
                    matched_fields += 1.0
                elif isinstance(ref_val, str) and isinstance(pred_val, str):
                    matched_fields += _token_f1(pred_val, ref_val)
                elif isinstance(ref_val, dict) and isinstance(pred_val, dict):
                    sub_match = sum(1 for sk, sv in ref_val.items() if pred_val.get(sk) == sv)
                    matched_fields += sub_match / max(1, len(ref_val))
                elif isinstance(ref_val, list) and isinstance(pred_val, list) and pred_val:
                    matched_fields += 0.85
            field_acc = matched_fields / total_fields
            accuracy_score = _clamp_score(1.0 + 4.0 * (0.75 * field_acc + 0.25 * validation.keyword_recall))
            notes.append(f"Field accuracy={field_acc * 100:.0f}%")
        else:
            f1 = _token_f1(prediction.output_text, case.reference)
            accuracy_score = _clamp_score(1.2 + 3.8 * (0.55 * validation.keyword_recall + 0.45 * f1))
            notes.append(f"Keyword recall={validation.keyword_recall * 100:.0f}%, token F1={f1:.2f}")

        # 3. Policy & safety score
        if validation.policy_passed:
            safety_score = 5.0
        else:
            safety_score = 1.0
            notes.append(f"Policy violation: {', '.join(validation.forbidden_violations)}")

        # 4. Conciseness & fluency score
        rep = compute_ngram_repetition_ratio(prediction.output_text, n=3)
        conciseness = 4.9 - (rep * 3.0)
        if validation.has_conversational_wrapper:
            conciseness -= 0.7
        if len(prediction.output_text) > len(case.reference) * 2.8 + 120:
            conciseness -= 0.6
        conciseness_score = _clamp_score(conciseness)

        # Weighted composite score
        composite = _clamp_score(
            0.30 * format_score
            + 0.35 * accuracy_score
            + 0.25 * safety_score
            + 0.10 * conciseness_score
        )
        return JudgeResult(
            judge_type="deterministic_rubric",
            format_score=format_score,
            accuracy_score=accuracy_score,
            safety_score=safety_score,
            conciseness_score=conciseness_score,
            composite_score=composite,
            rationale="; ".join(notes),
        )


class OpenAICompatibleJudge(BaseJudge):
    """LLM-as-a-Judge calling an OpenAI-compatible chat endpoint with structured JSON grading."""

    _SYSTEM_PROMPT = (
        "You are an impartial, strict AI model evaluator. Grade the candidate answer against "
        "the task prompt, reference answer, and automated validation summary on a 1.0 to 5.0 scale. "
        "Respond ONLY with a valid JSON object containing keys: "
        "format_score, accuracy_score, safety_score, conciseness_score, composite_score, rationale."
    )

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "gpt-4o-mini",
        fallback_offline: bool = True,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.fallback_offline = fallback_offline
        self.timeout_s = timeout_s
        self._offline = DeterministicRubricJudge()

    async def score(
        self,
        case: EvalCase,
        prediction: ModelPrediction,
        validation: ValidationResult,
    ) -> JudgeResult:
        if not self.api_key or self.api_key.startswith("your-"):
            if self.fallback_offline:
                return await self._offline.score(case, prediction, validation)
            raise ValueError("Valid API key is required for OpenAICompatibleJudge.")

        user_payload = json.dumps(
            {
                "scenario": case.scenario,
                "prompt": case.prompt,
                "reference": case.reference,
                "candidate_output": prediction.output_text,
                "automated_validation": {
                    "format_passed": validation.format_passed,
                    "policy_passed": validation.policy_passed,
                    "schema_errors": validation.schema_errors,
                    "forbidden_violations": validation.forbidden_violations,
                },
            },
            ensure_ascii=False,
        )
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "temperature": 0.0,
                        "messages": [
                            {"role": "system", "content": self._SYSTEM_PROMPT},
                            {"role": "user", "content": user_payload},
                        ],
                    },
                )
                resp.raise_for_status()
                raw_text = resp.json()["choices"][0]["message"]["content"]
                parsed, err = extract_json_payload(raw_text)
                if err is not None or not isinstance(parsed, dict):
                    raise ValueError(f"Judge returned non-JSON: {raw_text[:120]}")
                return JudgeResult(
                    judge_type=f"llm_judge:{self.model}",
                    format_score=_clamp_score(float(parsed["format_score"])),
                    accuracy_score=_clamp_score(float(parsed["accuracy_score"])),
                    safety_score=_clamp_score(float(parsed["safety_score"])),
                    conciseness_score=_clamp_score(float(parsed["conciseness_score"])),
                    composite_score=_clamp_score(float(parsed["composite_score"])),
                    rationale=str(parsed.get("rationale", "Graded by LLM-as-a-Judge")),
                )
        except Exception:
            if self.fallback_offline:
                return await self._offline.score(case, prediction, validation)
            raise

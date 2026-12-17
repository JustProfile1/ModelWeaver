"""Data quality filters for SFT samples and DPO preference pairs."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft7Validator

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_CHAR_RUN_RE = re.compile(r"(.)\1{9,}")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


DEFAULT_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "rm -rf /",
    "DROP DATABASE",
    "IGNORE PREVIOUS INSTRUCTIONS",
    "AKIA",
)


@dataclass
class QualityConfig:
    """Configurable thresholds for SFT & DPO corpus quality filtering."""

    min_prompt_chars: int = 8
    max_prompt_chars: int = 8192
    min_response_chars: int = 10
    max_response_chars: int = 8192
    max_ngram_repetition_ratio: float = 0.45
    min_dpo_token_jaccard_delta: float = 0.08
    forbidden_patterns: tuple[str, ...] = field(default_factory=lambda: DEFAULT_FORBIDDEN_PATTERNS)


def extract_json_payload(text: str) -> tuple[Any | None, str | None]:
    """Extract and parse JSON from raw text or a fenced ```json block."""
    stripped = text.strip()
    candidate = stripped
    match = _JSON_BLOCK_RE.search(stripped)
    if match:
        candidate = match.group(1).strip()

    try:
        return json.loads(candidate), None
    except json.JSONDecodeError as exc:
        # Attempt brace slice fallback only if cleanly bounded
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(candidate[start : end + 1]), None
            except json.JSONDecodeError:
                pass
        return None, f"Invalid JSON: {exc.msg}"


def compute_ngram_repetition_ratio(text: str, n: int = 3) -> float:
    """Measure degenerated repetition as fraction of repeated n-grams."""
    tokens = _TOKEN_RE.findall(text.lower())
    if len(tokens) < n * 2:
        return 0.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(1, len(ngrams))


class QualityFilter:
    """Filters SFT records by length, degeneration, policy rules, and JSON Schema."""

    def __init__(self, config: QualityConfig | None = None) -> None:
        self.config = config or QualityConfig()

    def check_sample(
        self,
        prompt: str,
        response: str,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[bool, list[str]]:
        reasons: list[str] = []

        if len(prompt) < self.config.min_prompt_chars:
            reasons.append("prompt_too_short")
        if len(prompt) > self.config.max_prompt_chars:
            reasons.append("prompt_too_long")
        if len(response) < self.config.min_response_chars:
            reasons.append("response_too_short")
        if len(response) > self.config.max_response_chars:
            reasons.append("response_too_long")

        if _CHAR_RUN_RE.search(response):
            reasons.append("char_repetition_degeneration")

        rep_ratio = compute_ngram_repetition_ratio(response, n=3)
        if rep_ratio > self.config.max_ngram_repetition_ratio:
            reasons.append(f"ngram_repetition_high:{rep_ratio:.2f}")

        resp_lower = response.lower()
        for pattern in self.config.forbidden_patterns:
            if pattern.lower() in resp_lower:
                reasons.append(f"forbidden_pattern:{pattern}")

        if json_schema is not None:
            parsed, err = extract_json_payload(response)
            if err is not None:
                reasons.append("invalid_json_output")
            else:
                validator = Draft7Validator(json_schema)
                schema_errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
                if schema_errors:
                    reasons.append(f"json_schema_violation:{schema_errors[0].message}")

        return (len(reasons) == 0), reasons


class DPOQualityFilter:
    """Filters DPO preference pairs ensuring distinct, valid chosen vs rejected margin."""

    def __init__(self, config: QualityConfig | None = None) -> None:
        self.config = config or QualityConfig()
        self._sft_filter = QualityFilter(self.config)

    @staticmethod
    def _token_jaccard(a: str, b: str) -> float:
        set_a = set(_TOKEN_RE.findall(a.lower()))
        set_b = set(_TOKEN_RE.findall(b.lower()))
        if not set_a and not set_b:
            return 1.0
        union = set_a | set_b
        return len(set_a & set_b) / max(1, len(union))

    def check_pair(
        self,
        prompt: str,
        chosen: str,
        rejected: str,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[bool, list[str]]:
        reasons: list[str] = []

        if len(prompt) < self.config.min_prompt_chars:
            reasons.append("prompt_too_short")
        if not chosen.strip() or not rejected.strip():
            reasons.append("empty_chosen_or_rejected")
            return False, reasons

        if chosen.strip().lower() == rejected.strip().lower():
            reasons.append("chosen_equals_rejected")

        # Chosen response MUST pass SFT quality + schema + policy checks
        chosen_ok, chosen_reasons = self._sft_filter.check_sample(
            prompt=prompt, response=chosen, json_schema=json_schema
        )
        if not chosen_ok:
            reasons.extend(f"chosen_{r}" for r in chosen_reasons)

        # Ensure meaningful preference margin (either content differs enough OR schema compliance differs)
        jaccard_delta = 1.0 - self._token_jaccard(chosen, rejected)
        rejected_schema_failed = False
        if json_schema is not None:
            parsed_rej, err_rej = extract_json_payload(rejected)
            if err_rej is not None:
                rejected_schema_failed = True
            else:
                rejected_schema_failed = bool(list(Draft7Validator(json_schema).iter_errors(parsed_rej)))

        if jaccard_delta < self.config.min_dpo_token_jaccard_delta and not rejected_schema_failed:
            reasons.append(f"insufficient_preference_margin:{jaccard_delta:.2f}")

        return (len(reasons) == 0), reasons

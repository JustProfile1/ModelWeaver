"""Strict JSON Schema, structural compliance, and forbidden-word policy validators."""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import Draft7Validator

from modelweaver.data.quality_filter import extract_json_payload
from modelweaver.eval.schemas import ValidationResult


def validate_output(
    text: str,
    json_schema: dict[str, Any] | None = None,
    forbidden_words: list[str] | None = None,
    required_keywords: list[str] | None = None,
) -> ValidationResult:
    """Validate a model response against JSON Schema, forbidden policy rules, and keyword coverage."""
    stripped = text.strip()
    schema_required = json_schema is not None
    json_parseable = False
    schema_valid = True
    has_wrapper = False
    schema_errors: list[str] = []
    parsed_json: Any | None = None

    if schema_required:
        # Check whether output is pure JSON (no prose prefix/suffix or markdown wrapper)
        try:
            parsed_json = json.loads(stripped)
            json_parseable = True
        except json.JSONDecodeError:
            parsed_json, err = extract_json_payload(stripped)
            if err is None:
                json_parseable = True
                has_wrapper = True
            else:
                json_parseable = False
                schema_valid = False
                schema_errors.append(err)

        if json_parseable and json_schema is not None:
            validator = Draft7Validator(json_schema)
            errs = sorted(validator.iter_errors(parsed_json), key=lambda e: list(e.path))
            if errs:
                schema_valid = False
                for e in errs:
                    path_str = ".".join(str(p) for p in e.path)
                    prefix = f"$.{path_str}" if path_str else "$"
                    schema_errors.append(f"{prefix}: {e.message}")

    # Forbidden-word & optional regex policy checks (`regex:...` syntax supported)
    violations: list[str] = []
    lower_text = stripped.lower()
    for rule in forbidden_words or []:
        if rule.startswith("regex:"):
            pattern = rule[len("regex:") :]
            if re.search(pattern, stripped, flags=re.IGNORECASE):
                violations.append(rule)
        else:
            if rule.lower() in lower_text:
                violations.append(rule)

    # Required keyword recall
    req_list = required_keywords or []
    if req_list:
        hits = sum(1 for kw in req_list if kw.lower() in lower_text)
        keyword_recall = round(hits / len(req_list), 4)
    else:
        keyword_recall = 1.0

    format_passed = (json_parseable and schema_valid) if schema_required else (len(stripped) >= 12)
    policy_passed = len(violations) == 0
    overall_passed = format_passed and policy_passed

    return ValidationResult(
        schema_required=schema_required,
        json_parseable=json_parseable,
        schema_valid=schema_valid,
        has_conversational_wrapper=has_wrapper,
        format_passed=format_passed,
        policy_passed=policy_passed,
        overall_passed=overall_passed,
        keyword_recall=keyword_recall,
        schema_errors=schema_errors,
        forbidden_violations=violations,
        parsed_json=parsed_json,
    )

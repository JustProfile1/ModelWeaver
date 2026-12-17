"""Double-blind A/B human verification workflow with cryptographic blinding & Cohen's kappa."""

from __future__ import annotations

import csv
import hashlib
import hmac
import json
import math
from html import escape
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from modelweaver.eval.schemas import EvalCase, ModelPrediction

WinnerChoice = Literal["A", "B", "tie"]


class BlindJudgment(BaseModel):
    """Single human annotator decision on a blinded A/B item."""

    blind_id: str
    winner: WinnerChoice
    notes: str = ""


class BlindReviewReport(BaseModel):
    """Unblinded statistical summary of human A/B preference judgments."""

    model_left: str
    model_right: str
    total_judged: int
    left_wins: int
    right_wins: int
    ties: int
    left_win_rate: float
    right_win_rate: float
    tie_rate: float
    net_win_margin: float
    sign_test_p_value: float
    cohens_kappa: float | None = None
    verdict: str


def _deterministic_flip(secret_key: str, case_id: str) -> tuple[str, bool]:
    """Generate an opaque blind_id and unbiased 50/50 flip bit via HMAC-SHA256."""
    digest = hmac.new(
        secret_key.encode("utf-8"), case_id.encode("utf-8"), hashlib.sha256
    ).digest()
    blind_id = f"BLIND-{digest[:4].hex().upper()}"
    flip = (digest[4] & 1) == 1
    return blind_id, flip


def create_blind_review_sheet(
    model_left: str,
    model_right: str,
    cases: list[EvalCase],
    predictions_left: dict[str, ModelPrediction],
    predictions_right: dict[str, ModelPrediction],
    output_dir: Path,
    secret_key: str = "modelweaver-blind-2026",
) -> dict[str, Path]:
    """Export anonymized CSV & HTML review sheets + sealed secret mapping JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "blind_review_sheet.csv"
    html_path = output_dir / "blind_review_sheet.html"
    mapping_path = output_dir / "blind_secret_mapping.json"

    mapping_records: dict[str, dict[str, str]] = {}
    rows: list[dict[str, str]] = []

    for case in cases:
        if case.case_id not in predictions_left or case.case_id not in predictions_right:
            continue
        blind_id, flip = _deterministic_flip(secret_key, case.case_id)
        pred_l = predictions_left[case.case_id].output_text
        pred_r = predictions_right[case.case_id].output_text

        if flip:
            opt_a, opt_b = pred_r, pred_l
            opt_a_model, opt_b_model = model_right, model_left
        else:
            opt_a, opt_b = pred_l, pred_r
            opt_a_model, opt_b_model = model_left, model_right

        mapping_records[blind_id] = {
            "case_id": case.case_id,
            "scenario": case.scenario,
            "option_a_model": opt_a_model,
            "option_b_model": opt_b_model,
        }
        rows.append(
            {
                "blind_id": blind_id,
                "scenario": case.scenario,
                "prompt": case.prompt,
                "option_a": opt_a,
                "option_b": opt_b,
                "winner_A_B_or_tie": "",
                "notes": "",
            }
        )

    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "blind_id",
                "scenario",
                "prompt",
                "option_a",
                "option_b",
                "winner_A_B_or_tie",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    mapping_payload = {
        "model_left": model_left,
        "model_right": model_right,
        "items": mapping_records,
    }
    mapping_path.write_text(
        json.dumps(mapping_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    cards = []
    for r in rows:
        cards.append(
            f"""
            <div class="card">
              <div class="meta"><strong>{escape(r['blind_id'])}</strong> &middot; Scenario: {escape(r['scenario'])}</div>
              <div class="prompt">{escape(r['prompt'])}</div>
              <div class="grid">
                <div class="opt"><h4>Option A</h4><pre>{escape(r['option_a'])}</pre></div>
                <div class="opt"><h4>Option B</h4><pre>{escape(r['option_b'])}</pre></div>
              </div>
            </div>
            """
        )
    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>ModelWeaver Double-Blind Human Review Sheet</title>
  <style>
    body {{ font-family: Inter, -apple-system, sans-serif; background:#020617; color:#e2e8f0; margin:0; padding:24px; }}
    .wrap {{ max-width:1100px; margin:0 auto; }}
    .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:12px; padding:16px; margin-bottom:16px; }}
    .meta {{ color:#38bdf8; font-size:13px; margin-bottom:8px; }}
    .prompt {{ background:#020617; padding:10px 12px; border-radius:8px; margin-bottom:12px; font-size:14px; }}
    .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
    .opt {{ background:#111827; border:1px solid #334155; border-radius:8px; padding:12px; }}
    .opt h4 {{ margin:0 0 8px; color:#f8fafc; }}
    pre {{ white-space:pre-wrap; word-break:break-word; margin:0; font-size:13px; color:#cbd5e1; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>ModelWeaver Double-Blind A/B Evaluation Sheet</h1>
    <p style="color:#94a3b8;">Model identities are cryptographically anonymized per sample. Record A / B / tie in <code>blind_review_sheet.csv</code>.</p>
    {''.join(cards)}
  </div>
</body>
</html>
"""
    html_path.write_text(html_doc, encoding="utf-8")

    return {
        "csv_sheet": csv_path,
        "html_sheet": html_path,
        "secret_mapping": mapping_path,
    }


def compute_cohens_kappa(labels_1: list[str], labels_2: list[str]) -> float:
    """Compute inter-annotator Cohen's kappa coefficient in [-1.0, 1.0]."""
    if len(labels_1) != len(labels_2) or not labels_1:
        raise ValueError("Annotator label lists must be non-empty and equal length.")
    n = len(labels_1)
    categories = sorted(set(labels_1) | set(labels_2))
    p_o = sum(1 for a, b in zip(labels_1, labels_2) if a == b) / n
    p_e = sum(
        (labels_1.count(cat) / n) * (labels_2.count(cat) / n) for cat in categories
    )
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_o - 1.0) < 1e-12 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def _two_sided_sign_test_p_value(wins_a: int, wins_b: int) -> float:
    """Exact two-sided binomial sign-test p-value (ignoring ties)."""
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def score_blind_reviews(
    mapping_path: Path,
    judgments: list[BlindJudgment],
    second_annotator_judgments: list[BlindJudgment] | None = None,
) -> BlindReviewReport:
    """Unblind human A/B preferences and compute win rates, sign-test p-value, and Cohen's kappa."""
    mapping_data: dict[str, Any] = json.loads(mapping_path.read_text(encoding="utf-8"))
    model_left = mapping_data["model_left"]
    model_right = mapping_data["model_right"]
    items = mapping_data["items"]

    left_wins = 0
    right_wins = 0
    ties = 0
    unblinded_primary: dict[str, str] = {}

    for j in judgments:
        if j.blind_id not in items:
            continue
        meta = items[j.blind_id]
        if j.winner == "tie":
            ties += 1
            unblinded_primary[j.blind_id] = "tie"
        elif j.winner == "A":
            winner_model = meta["option_a_model"]
            unblinded_primary[j.blind_id] = winner_model
            if winner_model == model_left:
                left_wins += 1
            else:
                right_wins += 1
        elif j.winner == "B":
            winner_model = meta["option_b_model"]
            unblinded_primary[j.blind_id] = winner_model
            if winner_model == model_left:
                left_wins += 1
            else:
                right_wins += 1

    total = left_wins + right_wins + ties
    if total == 0:
        raise ValueError("No valid blind judgments matched the secret mapping.")

    kappa: float | None = None
    if second_annotator_judgments:
        j2_map = {j.blind_id: j.winner for j in second_annotator_judgments if j.blind_id in items}
        j1_map = {j.blind_id: j.winner for j in judgments if j.blind_id in items}
        common_ids = sorted(set(j1_map) & set(j2_map))
        if common_ids:
            kappa = compute_cohens_kappa(
                [j1_map[i] for i in common_ids], [j2_map[i] for i in common_ids]
            )

    left_rate = round(left_wins / total, 4)
    right_rate = round(right_wins / total, 4)
    tie_rate = round(ties / total, 4)
    p_val = _two_sided_sign_test_p_value(left_wins, right_wins)

    if right_wins > left_wins:
        verdict = f"{model_right} outperformed {model_left} ({right_rate * 100:.1f}% vs {left_rate * 100:.1f}%, p={p_val:.4f})"
    elif left_wins > right_wins:
        verdict = f"{model_left} outperformed {model_right} ({left_rate * 100:.1f}% vs {right_rate * 100:.1f}%, p={p_val:.4f})"
    else:
        verdict = f"Statistical tie between {model_left} and {model_right} (p={p_val:.4f})"

    return BlindReviewReport(
        model_left=model_left,
        model_right=model_right,
        total_judged=total,
        left_wins=left_wins,
        right_wins=right_wins,
        ties=ties,
        left_win_rate=left_rate,
        right_win_rate=right_rate,
        tie_rate=tie_rate,
        net_win_margin=round(right_rate - left_rate, 4),
        sign_test_p_value=p_val,
        cohens_kappa=kappa,
        verdict=verdict,
    )

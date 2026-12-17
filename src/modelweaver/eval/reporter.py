"""One-click HTML (charts + side-by-side diff) / CSV / JSONL evaluation report exporter."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path

from modelweaver.eval.schemas import CaseScore, EvalComparisonReport

_VARIANT_COLORS: dict[str, str] = {
    "base": "#64748b",
    "sft": "#38bdf8",
    "sft_dpo": "#10b981",
    "gguf_q4": "#a78bfa",
    "qwen1_5b_sft_dpo": "#f59e0b",
}


def _svg_bar_chart(
    title: str,
    items: list[tuple[str, float, str]],
    max_val: float,
    unit: str = "",
) -> str:
    width = 520
    row_h = 38
    pad_t = 16
    height = pad_t + len(items) * row_h + 12
    bar_x = 128
    max_bar_w = 310

    rows_svg: list[str] = []
    for idx, (label, val, color) in enumerate(items):
        y = pad_t + idx * row_h
        w = max(4.0, (val / max(1e-6, max_val)) * max_bar_w)
        val_txt = f"{val:.1f}{unit}" if unit != "/5" else f"{val:.2f}/5"
        rows_svg.append(
            f'<text x="12" y="{y + 20}" fill="#cbd5e1" font-size="12" font-weight="600">{escape(label)}</text>'
            f'<rect x="{bar_x}" y="{y + 6}" width="{max_bar_w}" height="20" rx="5" fill="#1e293b" />'
            f'<rect x="{bar_x}" y="{y + 6}" width="{w:.1f}" height="20" rx="5" fill="{color}" />'
            f'<text x="{bar_x + max_bar_w + 10}" y="{y + 20}" fill="#f8fafc" font-size="12" font-weight="700">{escape(val_txt)}</text>'
        )

    return f"""
    <div class="chart-card">
      <h3>{escape(title)}</h3>
      <svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{escape(title)}">
        {''.join(rows_svg)}
      </svg>
    </div>
    """


def render_eval_html(report: EvalComparisonReport) -> str:
    """Render a visually rich, self-contained interactive HTML evaluation report."""
    variants = report.variants
    summaries = report.summaries

    format_chart = _svg_bar_chart(
        "Format & JSON Schema Compliance Rate (%)",
        [
            (v, summaries[v].format_pass_rate * 100.0, _VARIANT_COLORS.get(v, "#38bdf8"))
            for v in variants
        ],
        max_val=100.0,
        unit="%",
    )
    score_chart = _svg_bar_chart(
        "Composite Rubric Judge Score (1.0 - 5.0)",
        [
            (v, summaries[v].avg_composite_score, _VARIANT_COLORS.get(v, "#10b981"))
            for v in variants
        ],
        max_val=5.0,
        unit="/5",
    )
    safety_chart = _svg_bar_chart(
        "Policy Safety Rate — Zero Forbidden Violations (%)",
        [
            (v, summaries[v].policy_safe_rate * 100.0, _VARIANT_COLORS.get(v, "#22c55e"))
            for v in variants
        ],
        max_val=100.0,
        unit="%",
    )
    max_lat = max((summaries[v].avg_latency_ms for v in variants), default=200.0) * 1.15
    latency_chart = _svg_bar_chart(
        "Average Inference Latency (ms, lower is faster)",
        [
            (v, summaries[v].avg_latency_ms, _VARIANT_COLORS.get(v, "#a78bfa"))
            for v in variants
        ],
        max_val=max_lat,
        unit=" ms",
    )

    # Summary KPI highlight cards
    best_variant = max(variants, key=lambda v: summaries[v].avg_composite_score)
    best_s = summaries[best_variant]
    uplift = report.uplift_vs_base.get(best_variant, {})
    gguf_s = summaries.get("gguf_q4")
    base_s = summaries.get("base")

    format_delta_str = (
        f"+{uplift['format_pass_delta_pct']:.1f}%"
        if uplift.get("format_pass_delta_pct", 0) >= 0
        else f"{uplift.get('format_pass_delta_pct', 0):.1f}%"
    )
    score_delta_str = f"+{uplift.get('composite_score_delta', 0):.2f}"
    gguf_speedup = (
        f"{(1.0 - gguf_s.avg_latency_ms / max(1.0, base_s.avg_latency_ms)) * 100:.0f}% faster"
        if (gguf_s and base_s)
        else "4-bit Q4_K_M"
    )

    # Summary table rows
    table_rows: list[str] = []
    for v in variants:
        s = summaries[v]
        delta = report.uplift_vs_base.get(v)
        delta_badge = (
            f'<span class="delta-pos">+{delta["format_pass_delta_pct"]:.1f}%</span>'
            if delta and delta["format_pass_delta_pct"] > 0
            else ('<span class="delta-neutral">Baseline</span>' if v == "base" else '<span class="delta-neutral">0.0%</span>')
        )
        table_rows.append(
            f"""
            <tr>
              <td><span class="dot" style="background:{_VARIANT_COLORS.get(v, '#38bdf8')}"></span><strong>{escape(v)}</strong><div class="sub">{escape(s.display_name)}</div></td>
              <td><code>{escape(s.quantization)}</code></td>
              <td>{s.vram_mb} MiB</td>
              <td><strong>{s.format_pass_rate * 100:.1f}%</strong> {delta_badge}</td>
              <td><strong>{s.policy_safe_rate * 100:.1f}%</strong> ({s.forbidden_violation_count} err)</td>
              <td><strong>{s.avg_composite_score:.2f}</strong> / 5.0</td>
              <td>{s.avg_latency_ms:.1f} ms <span class="sub">(P95: {s.p95_latency_ms:.1f})</span></td>
            </tr>
            """
        )

    # Group case scores by case_id for side-by-side comparison cards
    by_case: dict[str, dict[str, CaseScore]] = defaultdict(dict)
    ordered_cases: list[str] = []
    scenarios: set[str] = set()
    for cs in report.case_scores:
        cid = cs.case.case_id
        if cid not in by_case:
            ordered_cases.append(cid)
        by_case[cid][cs.prediction.model_variant] = cs
        scenarios.add(cs.case.scenario)

    case_cards_html: list[str] = []
    for cid in ordered_cases:
        sample_cs = next(iter(by_case[cid].values()))
        case_obj = sample_cs.case
        cols_html: list[str] = []
        for v in variants:
            cs = by_case[cid].get(v)
            if cs is None:
                continue
            status_cls = "pass" if cs.validation.overall_passed else "fail"
            status_lbl = "PASS" if cs.validation.overall_passed else "FAIL"
            err_lines = cs.validation.schema_errors + [
                f"Forbidden: {w}" for w in cs.validation.forbidden_violations
            ]
            err_html = (
                f'<div class="err-box">{" | ".join(escape(e) for e in err_lines)}</div>'
                if err_lines
                else ""
            )
            cols_html.append(
                f"""
                <div class="variant-col">
                  <div class="col-head">
                    <span class="v-name">{escape(v)}</span>
                    <span class="pill {status_cls}">{status_lbl} &middot; {cs.judge.composite_score:.2f}/5</span>
                  </div>
                  <pre class="output-pre">{escape(cs.prediction.output_text)}</pre>
                  {err_html}
                  <div class="rationale">{escape(cs.judge.rationale)} &middot; {cs.prediction.latency_ms:.0f} ms</div>
                </div>
                """
            )
        case_cards_html.append(
            f"""
            <div class="case-card" data-scenario="{escape(case_obj.scenario)}" data-search="{escape((cid + ' ' + case_obj.scenario + ' ' + case_obj.prompt).lower())}">
              <div class="case-head">
                <span class="case-id">{escape(cid)}</span>
                <span class="scen-tag">{escape(case_obj.scenario)}</span>
                <span class="case-prompt">{escape(case_obj.prompt)}</span>
              </div>
              <div class="diff-grid" style="grid-template-columns: repeat({min(4, max(1, len(variants)))}, 1fr);">
                {''.join(cols_html)}
              </div>
            </div>
            """
        )

    scen_buttons = "".join(
        f'<button class="filter-btn" data-filter="{escape(sc)}">{escape(sc)}</button>'
        for sc in sorted(scenarios)
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ModelWeaver Evaluation Report — {escape(report.benchmark_name)}</title>
  <style>
    :root {{ --bg:#020617; --panel:#0f172a; --border:#1e293b; --text:#e2e8f0; --muted:#94a3b8; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--text); padding:28px; }}
    .wrap {{ max-width:1360px; margin:0 auto; }}
    .hero {{ display:flex; justify-content:space-between; align-items:flex-end; border-bottom:1px solid var(--border); padding-bottom:18px; margin-bottom:24px; flex-wrap:wrap; gap:12px; }}
    .hero h1 {{ margin:0; font-size:24px; color:#f8fafc; }}
    .hero p {{ margin:6px 0 0; color:var(--muted); font-size:13px; }}
    .kpi-grid {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; margin-bottom:22px; }}
    .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px 18px; }}
    .kpi-label {{ color:var(--muted); font-size:12px; margin-bottom:6px; }}
    .kpi-val {{ font-size:24px; font-weight:800; color:#f8fafc; }}
    .kpi-sub {{ font-size:12px; color:#34d399; margin-top:4px; }}
    .charts-grid {{ display:grid; grid-template-columns:repeat(2, 1fr); gap:16px; margin-bottom:24px; }}
    .chart-card {{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; }}
    .chart-card h3 {{ margin:0 0 10px; font-size:14px; color:#f1f5f9; }}
    table {{ width:100%; border-collapse:collapse; background:var(--panel); border:1px solid var(--border); border-radius:14px; overflow:hidden; margin-bottom:28px; }}
    th, td {{ text-align:left; padding:12px 14px; border-bottom:1px solid var(--border); font-size:13px; }}
    th {{ background:#111827; color:#94a3b8; font-weight:600; text-transform:uppercase; font-size:11px; letter-spacing:0.04em; }}
    .sub {{ font-size:11px; color:var(--muted); margin-top:2px; }}
    .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:7px; }}
    .delta-pos {{ background:rgba(16,185,129,0.16); color:#34d399; padding:2px 6px; border-radius:999px; font-size:11px; margin-left:6px; }}
    .delta-neutral {{ background:#1e293b; color:#94a3b8; padding:2px 6px; border-radius:999px; font-size:11px; margin-left:6px; }}
    .toolbar {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-bottom:16px; }}
    .filter-btn {{ background:var(--panel); color:#cbd5e1; border:1px solid var(--border); padding:7px 12px; border-radius:8px; cursor:pointer; font-size:12px; }}
    .filter-btn.active {{ background:#0284c7; border-color:#0284c7; color:#fff; }}
    .search-box {{ margin-left:auto; background:var(--panel); border:1px solid var(--border); color:#e2e8f0; padding:7px 12px; border-radius:8px; width:260px; font-size:13px; }}
    .case-card {{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; margin-bottom:16px; }}
    .case-head {{ display:flex; gap:10px; align-items:baseline; flex-wrap:wrap; margin-bottom:12px; }}
    .case-id {{ font-weight:700; color:#38bdf8; font-size:13px; }}
    .scen-tag {{ background:#1e293b; color:#cbd5e1; padding:2px 8px; border-radius:6px; font-size:11px; }}
    .case-prompt {{ color:#f1f5f9; font-size:13px; }}
    .diff-grid {{ display:grid; gap:12px; }}
    .variant-col {{ background:#020617; border:1px solid var(--border); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:8px; }}
    .col-head {{ display:flex; justify-content:space-between; align-items:center; }}
    .v-name {{ font-weight:700; font-size:13px; color:#f8fafc; }}
    .pill {{ font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px; }}
    .pill.pass {{ background:rgba(16,185,129,0.18); color:#34d399; }}
    .pill.fail {{ background:rgba(244,63,94,0.18); color:#fb7185; }}
    .output-pre {{ margin:0; white-space:pre-wrap; word-break:break-word; font-size:12px; color:#cbd5e1; max-height:190px; overflow:auto; }}
    .err-box {{ background:rgba(244,63,94,0.12); border:1px solid rgba(244,63,94,0.35); color:#fda4af; border-radius:6px; padding:6px 8px; font-size:11px; }}
    .rationale {{ font-size:11px; color:var(--muted); margin-top:auto; border-top:1px solid #1e293b; padding-top:6px; }}
    @media (max-width: 1024px) {{ .kpi-grid, .charts-grid, .diff-grid {{ grid-template-columns:1fr !important; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div>
        <h1>ModelWeaver Comparative Evaluation Report</h1>
        <p>{escape(report.benchmark_name)} &middot; Generated {escape(report.generated_at)} &middot; {len(ordered_cases)} benchmark cases &times; {len(variants)} model variants</p>
      </div>
      <div style="font-size:12px;color:#38bdf8;">Two-Stage SFT + DPO + 4-bit GGUF Verification</div>
    </div>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="kpi-label">Top Aligned Variant</div>
        <div class="kpi-val">{escape(best_variant)}</div>
        <div class="kpi-sub">Composite {best_s.avg_composite_score:.2f}/5.0 ({score_delta_str} vs base)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Peak Format Compliance</div>
        <div class="kpi-val">{best_s.format_pass_rate * 100:.1f}%</div>
        <div class="kpi-sub">{format_delta_str} uplift vs base</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Policy Safety ({escape(best_variant)})</div>
        <div class="kpi-val">{best_s.policy_safe_rate * 100:.1f}%</div>
        <div class="kpi-sub">{best_s.forbidden_violation_count} forbidden violations</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">4-bit GGUF Edge Efficiency</div>
        <div class="kpi-val">{gguf_s.vram_mb if gguf_s else best_s.vram_mb} MiB</div>
        <div class="kpi-sub">{escape(gguf_speedup)} &middot; fits 8GB GPU</div>
      </div>
    </div>

    <div class="charts-grid">
      {format_chart}
      {score_chart}
      {safety_chart}
      {latency_chart}
    </div>

    <h2 style="font-size:17px;margin:0 0 12px;">Model Variant Comparison Matrix</h2>
    <table>
      <thead>
        <tr>
          <th>Variant</th>
          <th>Quantization</th>
          <th>VRAM</th>
          <th>Format Compliance</th>
          <th>Policy Safety</th>
          <th>Judge Score</th>
          <th>Avg Latency</th>
        </tr>
      </thead>
      <tbody>
        {''.join(table_rows)}
      </tbody>
    </table>

    <h2 style="font-size:17px;margin:0 0 12px;">Side-by-Side Output Diff Inspector</h2>
    <div class="toolbar">
      <button class="filter-btn active" data-filter="all">All Scenarios ({len(ordered_cases)})</button>
      {scen_buttons}
      <input id="case-search" class="search-box" type="search" placeholder="Search case ID or prompt..." />
    </div>

    <div id="cases-container">
      {''.join(case_cards_html)}
    </div>
  </div>
  <script>
    const buttons = document.querySelectorAll('.filter-btn');
    const searchInput = document.getElementById('case-search');
    const cards = document.querySelectorAll('.case-card');
    let activeFilter = 'all';

    function applyFilters() {{
      const q = (searchInput.value || '').trim().toLowerCase();
      cards.forEach(card => {{
        const sc = card.getAttribute('data-scenario');
        const txt = card.getAttribute('data-search') || '';
        const matchScen = activeFilter === 'all' || sc === activeFilter;
        const matchQ = !q || txt.includes(q);
        card.style.display = (matchScen && matchQ) ? 'block' : 'none';
      }});
    }}

    buttons.forEach(btn => {{
      btn.addEventListener('click', () => {{
        buttons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        activeFilter = btn.getAttribute('data-filter');
        applyFilters();
      }});
    }});
    searchInput.addEventListener('input', applyFilters);
  </script>
</body>
</html>
"""


def export_report(
    report: EvalComparisonReport,
    output_dir: Path,
    html_filename: str = "eval_report.html",
) -> dict[str, Path]:
    """Export evaluation results to HTML, CSV, JSONL, and JSON summary files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    html_path = output_dir / html_filename
    csv_path = output_dir / "eval_summary.csv"
    jsonl_path = output_dir / "eval_results.jsonl"
    json_path = output_dir / "eval_summary.json"

    html_path.write_text(render_eval_html(report), encoding="utf-8")

    # CSV summary table
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "model_variant",
                "display_name",
                "quantization",
                "vram_mb",
                "total_cases",
                "format_pass_rate",
                "policy_safe_rate",
                "overall_pass_rate",
                "forbidden_violation_count",
                "avg_composite_score",
                "avg_latency_ms",
                "p95_latency_ms",
                "total_tokens",
            ],
        )
        writer.writeheader()
        for v in report.variants:
            s = report.summaries[v]
            writer.writerow(
                {
                    "model_variant": s.model_variant,
                    "display_name": s.display_name,
                    "quantization": s.quantization,
                    "vram_mb": s.vram_mb,
                    "total_cases": s.total_cases,
                    "format_pass_rate": s.format_pass_rate,
                    "policy_safe_rate": s.policy_safe_rate,
                    "overall_pass_rate": s.overall_pass_rate,
                    "forbidden_violation_count": s.forbidden_violation_count,
                    "avg_composite_score": s.avg_composite_score,
                    "avg_latency_ms": s.avg_latency_ms,
                    "p95_latency_ms": s.p95_latency_ms,
                    "total_tokens": s.total_tokens,
                }
            )

    # JSONL detailed records
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for cs in report.case_scores:
            rec = {
                "case_id": cs.case.case_id,
                "scenario": cs.case.scenario,
                "model_variant": cs.prediction.model_variant,
                "output_text": cs.prediction.output_text,
                "latency_ms": cs.prediction.latency_ms,
                "format_passed": cs.validation.format_passed,
                "policy_passed": cs.validation.policy_passed,
                "overall_passed": cs.validation.overall_passed,
                "schema_errors": cs.validation.schema_errors,
                "forbidden_violations": cs.validation.forbidden_violations,
                "composite_score": cs.judge.composite_score,
                "rationale": cs.judge.rationale,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # JSON summary
    json_path.write_text(
        json.dumps(
            {
                "benchmark_name": report.benchmark_name,
                "generated_at": report.generated_at,
                "variants": report.variants,
                "summaries": {k: v.model_dump() for k, v in report.summaries.items()},
                "uplift_vs_base": report.uplift_vs_base,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "html": html_path,
        "csv": csv_path,
        "jsonl": jsonl_path,
        "json": json_path,
    }

"""Standalone HTML training curve visualizer (SFT loss, cosine LR, DPO reward margin)."""

from __future__ import annotations

from html import escape
from pathlib import Path

from modelweaver.training.sft_dpo_runner import TrainingRunLog


def _svg_line_chart(
    title: str,
    x_values: list[int],
    series: list[tuple[str, list[float], str]],
    y_label: str,
    width: int = 560,
    height: int = 240,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 58, 20, 34, 38
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    all_y = [v for _, vals, _ in series for v in vals]
    y_min = min(all_y) if all_y else 0.0
    y_max = max(all_y) if all_y else 1.0
    if abs(y_max - y_min) < 1e-9:
        y_max = y_min + 1.0
    y_pad = (y_max - y_min) * 0.08
    y_lo, y_hi = y_min - y_pad, y_max + y_pad

    x_min = min(x_values) if x_values else 0
    x_max = max(x_values) if x_values else 1
    if x_max == x_min:
        x_max = x_min + 1

    def sx(x: float) -> float:
        return pad_l + ((x - x_min) / (x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - ((y - y_lo) / (y_hi - y_lo)) * plot_h

    grid_lines: list[str] = []
    for i in range(5):
        frac = i / 4.0
        yv = y_lo + (y_hi - y_lo) * frac
        py = sy(yv)
        label = f"{yv:.2e}" if abs(y_hi) < 0.01 else f"{yv:.2f}"
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{py:.1f}" x2="{width - pad_r}" y2="{py:.1f}" '
            f'stroke="#1e293b" stroke-dasharray="3,3" />'
            f'<text x="{pad_l - 8}" y="{py + 4:.1f}" fill="#94a3b8" font-size="11" '
            f'text-anchor="end">{label}</text>'
        )

    polylines: list[str] = []
    legends: list[str] = []
    for idx, (name, vals, color) in enumerate(series):
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(x_values, vals))
        polylines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" points="{pts}" />'
        )
        lx = pad_l + idx * 145
        legends.append(
            f'<rect x="{lx}" y="10" width="12" height="4" rx="2" fill="{color}" />'
            f'<text x="{lx + 18}" y="16" fill="#cbd5e1" font-size="11">{escape(name)}</text>'
        )

    x_ticks = [x_min, (x_min + x_max) // 2, x_max]
    x_tick_svg = "".join(
        f'<text x="{sx(xv):.1f}" y="{height - 10}" fill="#94a3b8" font-size="11" '
        f'text-anchor="middle">Step {xv}</text>'
        for xv in x_ticks
    )

    return f"""
    <div class="chart-card">
      <h3>{escape(title)}</h3>
      <svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{escape(title)}">
        <rect x="0" y="0" width="{width}" height="{height}" rx="10" fill="#0f172a" />
        {''.join(legends)}
        {''.join(grid_lines)}
        <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#334155" />
        <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#334155" />
        {''.join(polylines)}
        {x_tick_svg}
        <text x="14" y="{pad_t + plot_h / 2:.1f}" fill="#64748b" font-size="10"
              transform="rotate(-90 14,{pad_t + plot_h / 2:.1f})" text-anchor="middle">{escape(y_label)}</text>
      </svg>
    </div>
    """


def render_training_curves_html(log: TrainingRunLog, output_path: Path | None = None) -> str:
    """Generate a self-contained HTML dashboard visualizing SFT & DPO alignment curves."""
    sft_loss_svg = _svg_line_chart(
        "Stage-1 SFT Loss Curve (Train vs Eval)",
        log.sft_steps,
        [
            ("Train Loss", log.sft_train_loss, "#38bdf8"),
            ("Eval Loss", log.sft_eval_loss, "#f59e0b"),
        ],
        y_label="Cross-Entropy Loss",
    )
    lr_svg = _svg_line_chart(
        "Stage-1 Cosine Learning Rate Schedule",
        log.sft_steps,
        [("Learning Rate", log.sft_learning_rate, "#a78bfa")],
        y_label="LR",
    )
    dpo_reward_svg = _svg_line_chart(
        "Stage-2 DPO Implicit Rewards (Chosen vs Rejected)",
        log.dpo_steps,
        [
            ("Chosen Reward", log.dpo_rewards_chosen, "#34d399"),
            ("Rejected Reward", log.dpo_rewards_rejected, "#fb7185"),
        ],
        y_label="Reward",
    )
    dpo_margin_svg = _svg_line_chart(
        "Stage-2 DPO Reward Margin & Preference Accuracy",
        log.dpo_steps,
        [
            ("Reward Margin", log.dpo_reward_margin, "#22d3ee"),
            ("Pref Accuracy", log.dpo_reward_accuracy, "#facc15"),
        ],
        y_label="Margin / Acc",
    )

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ModelWeaver Training Curves - {escape(log.run_name)}</title>
  <style>
    body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
           background: #020617; color: #e2e8f0; padding: 28px; }}
    .container {{ max-width: 1220px; margin: 0 auto; }}
    .header {{ display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 22px;
               border-bottom: 1px solid #1e293b; padding-bottom: 14px; }}
    .badge {{ background: #1e293b; color: #38bdf8; padding: 4px 10px; border-radius: 999px; font-size: 12px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }}
    .kpi {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 14px 16px; }}
    .kpi-label {{ color: #94a3b8; font-size: 12px; margin-bottom: 6px; }}
    .kpi-val {{ font-size: 22px; font-weight: 700; color: #f8fafc; }}
    .charts-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px; }}
    .chart-card {{ background: #0f172a; border: 1px solid #1e293b; border-radius: 14px; padding: 16px; }}
    .chart-card h3 {{ margin: 0 0 12px 0; font-size: 15px; color: #e2e8f0; }}
    @media (max-width: 900px) {{ .kpi-grid, .charts-grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1 style="margin:0;font-size:22px;">ModelWeaver Two-Stage SFT + DPO Training Telemetry</h1>
        <p style="margin:6px 0 0;color:#94a3b8;font-size:13px;">Run: {escape(log.run_name)} &middot; Base: {escape(log.model_name)}</p>
      </div>
      <span class="badge">8GB VRAM QLoRA Safe</span>
    </div>
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-label">SFT Final Train Loss</div><div class="kpi-val">{log.sft_train_loss[-1]:.3f}</div></div>
      <div class="kpi"><div class="kpi-label">DPO Final Reward Margin</div><div class="kpi-val">+{log.dpo_reward_margin[-1]:.2f}</div></div>
      <div class="kpi"><div class="kpi-label">DPO Preference Accuracy</div><div class="kpi-val">{log.dpo_reward_accuracy[-1] * 100:.1f}%</div></div>
      <div class="kpi"><div class="kpi-label">Peak Training VRAM</div><div class="kpi-val">{log.vram_peak_mb:.0f} MiB</div></div>
    </div>
    <div class="charts-grid">
      {sft_loss_svg}
      {lr_svg}
      {dpo_reward_svg}
      {dpo_margin_svg}
    </div>
  </div>
</body>
</html>
"""
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html_doc, encoding="utf-8")
    return html_doc

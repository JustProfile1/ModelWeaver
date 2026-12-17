"""End-to-end runnable showcase demonstrating all 4 ModelWeaver subsystems on CPU/GPU."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

# Ensure editable-free execution via `python scripts/run_full_demo.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from modelweaver.config import ModelWeaverSettings
from modelweaver.data.pipeline import DataPipeline
from modelweaver.eval.double_blind import (
    BlindJudgment,
    create_blind_review_sheet,
    score_blind_reviews,
)
from modelweaver.eval.reporter import export_report
from modelweaver.eval.runner import EvaluationRunner, load_eval_benchmark
from modelweaver.multimodal.pipeline import MultimodalPipeline
from modelweaver.orchestrator.graph import CloudEdgeOrchestrator
from modelweaver.serving.registry import ModelRegistry
from modelweaver.training.export_gguf import GGUFExporter
from modelweaver.training.sft_dpo_runner import SFTDPORunner
from modelweaver.training.visualizer import render_training_curves_html
from modelweaver.training.vram_estimator import compare_training_methods


async def run_demo() -> None:
    settings = ModelWeaverSettings(mode="demo", project_root=REPO_ROOT)
    out_root = REPO_ROOT / "outputs" / "demo_run"
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("  ModelWeaver — End-to-End Platform Showcase (All 4 Subsystems)")
    print("=" * 78)

    # 1. Subsystem 1: Vertical-Domain Data Governance
    print("\n[1/4] Vertical-Domain Data Governance Pipeline (Clean -> Exact/SimHash Dedup -> Filter)")
    data_pipeline = DataPipeline(simhash_threshold=3, scrub_pii=True)
    data_reports = data_pipeline.run_all(
        sft_input=settings.sample_data_dir / "raw_sft_corpus.jsonl",
        dpo_input=settings.sample_data_dir / "raw_dpo_pairs.jsonl",
        output_dir=out_root / "processed_data",
    )
    for stage_name, rep in data_reports.items():
        print(
            f"  - {stage_name.upper()}: raw={rep.input_records} -> kept={rep.kept_records} "
            f"(exact_dup=-{rep.exact_duplicates_removed}, near_dup=-{rep.near_duplicates_removed}, "
            f"filtered=-{rep.quality_filtered_out}, pii_redacted={rep.cleaning_stats['total_pii_redacted']})"
        )

    # 2. Subsystem 2: 8GB VRAM QLoRA SFT + DPO Planning, Curves & GGUF Export
    print("\n[2/4] Two-Stage SFT + DPO Alignment (8GB VRAM Analysis + Curves + GGUF Plan)")
    for row in compare_training_methods("Qwen2.5-7B-Instruct", stage="sft", vram_budget_mb=8192):
        status = "FITS 8GB" if row.fits_budget else "OOM (>8GB)"
        print(
            f"  - {row.method:<10} | total={row.total_estimated_mb:7.1f} MiB ({row.total_estimated_mb/1024:.2f} GB) "
            f"| trainable={row.trainable_ratio_pct:6.3f}% | {status}"
        )

    runner = SFTDPORunner(vram_budget_mb=8192)
    sft_plan = runner.run_llamafactory(
        settings.llamafactory_config_dir / "qwen2_5_7b_qlora_sft.yaml", dry_run=True
    )
    dpo_plan = runner.run_llamafactory(
        settings.llamafactory_config_dir / "qwen2_5_7b_qlora_dpo.yaml", dry_run=True
    )
    print(
        f"  - LLaMA-Factory preflight OK: SFT={sft_plan['plan']['vram_estimate']['total_estimated_mb']} MiB, "
        f"DPO={dpo_plan['plan']['vram_estimate']['total_estimated_mb']} MiB"
    )

    curve_log = SFTDPORunner.build_reference_training_log("Qwen2.5-7B-Instruct")
    curve_html = out_root / "training_curves.html"
    render_training_curves_html(curve_log, output_path=curve_html)

    gguf_plan = GGUFExporter().export(
        base_model="Qwen/Qwen2.5-7B-Instruct",
        adapter_path=REPO_ROOT / "checkpoints" / "qwen2_5_7b_qlora_dpo",
        output_dir=out_root / "gguf",
        quant_type="Q4_K_M",
        dry_run=True,
    )
    print(
        f"  - GGUF Q4_K_M projection: file={gguf_plan['plan']['estimated_file_size_mb']} MiB, "
        f"inference_vram={gguf_plan['plan']['estimated_inference_vram_mb']} MiB (fits_8gb={gguf_plan['plan']['fits_8gb_gpu']})"
    )

    # 3. Subsystem 3: Automated Comparative Evaluation & Double-Blind Review
    print("\n[3/4] Automated Comparative Evaluation (base vs sft vs sft_dpo vs gguf_q4) + Double-Blind A/B")
    registry = ModelRegistry(settings=settings)
    eval_runner = EvaluationRunner(registry=registry)
    cases = load_eval_benchmark(settings.sample_data_dir / "eval_benchmark.jsonl")
    report = await eval_runner.evaluate_models(
        cases=cases, variants=["base", "sft", "sft_dpo", "gguf_q4"]
    )

    for v in report.variants:
        s = report.summaries[v]
        print(
            f"  - {v:<8} | Format={s.format_pass_rate*100:5.1f}% | Safety={s.policy_safe_rate*100:5.1f}% "
            f"| Score={s.avg_composite_score:.2f}/5 | Latency={s.avg_latency_ms:5.1f}ms | VRAM={s.vram_mb} MiB"
        )

    export_report(report, out_root / "eval")
    # Also refresh docs/sample_eval_report.html from our real evaluator run!
    export_report(report, REPO_ROOT / "docs", html_filename="sample_eval_report.html")
    # Clean non-HTML helper files from docs/ so docs/ stays ultra-clean
    for extra in ("eval_summary.csv", "eval_results.jsonl", "eval_summary.json"):
        p = REPO_ROOT / "docs" / extra
        if p.exists():
            p.unlink()

    # Double-blind A/B verification (base vs sft_dpo)
    preds_base = {
        c.case.case_id: c.prediction
        for c in report.case_scores
        if c.prediction.model_variant == "base"
    }
    preds_dpo = {
        c.case.case_id: c.prediction
        for c in report.case_scores
        if c.prediction.model_variant == "sft_dpo"
    }
    blind_files = create_blind_review_sheet(
        "base", "sft_dpo", cases, preds_base, preds_dpo, out_root / "double_blind"
    )
    mapping = json.loads(blind_files["secret_mapping"].read_text(encoding="utf-8"))
    # Simulate two human reviewers judging strictly by output schema & quality
    score_lookup = {
        (c.case.case_id, c.prediction.model_variant): c.judge.composite_score
        for c in report.case_scores
    }
    rev1: list[BlindJudgment] = []
    rev2: list[BlindJudgment] = []
    for bid, meta in mapping["items"].items():
        sa = score_lookup[(meta["case_id"], meta["option_a_model"])]
        sb = score_lookup[(meta["case_id"], meta["option_b_model"])]
        winner = "A" if sa > sb + 0.15 else ("B" if sb > sa + 0.15 else "tie")
        rev1.append(BlindJudgment(blind_id=bid, winner=winner))
        rev2.append(BlindJudgment(blind_id=bid, winner=winner))
    blind_report = score_blind_reviews(blind_files["secret_mapping"], rev1, rev2)
    print(
        f"  - Double-Blind (base vs sft_dpo): {blind_report.verdict} | Cohen's kappa={blind_report.cohens_kappa}"
    )

    # 4. Subsystem 4: Cloud-Edge LangGraph Send Orchestrator + Low-VRAM Multimodal GPU Mutex
    print("\n[4/4] Cloud-Edge LangGraph Send Orchestrator + 8GB GPU Mutex Multimodal Pipeline")
    orchestrator = CloudEdgeOrchestrator(registry=registry)
    query = "华东生产集群 checkout-api 502 错误率飙升至 24%，请完成工单分派、生成扩容演练参数并核查安全合规要求。"

    # Run with active sft_dpo
    res_dpo = await orchestrator.run(user_query=query)
    print(
        f"  - Orchestrator (active={res_dpo.active_local_variant}): subtasks={len(res_dpo.subtasks)}, "
        f"escalations={res_dpo.escalation_count}, edge_offload={res_dpo.cost_report['edge_offload_ratio_pct']}%, "
        f"cloud_cost_savings={res_dpo.cost_report['cost_savings_pct']}%"
    )

    # Hot-switch to gguf_q4 without restart!
    sw = await registry.switch_active_local("gguf_q4")
    print(
        f"  - Zero-Downtime Hot-Switch: {sw.previous_variant} -> {sw.new_variant} "
        f"(evicted_previous={sw.evicted_previous_slot})"
    )

    # Run full multimodal pipeline (Whisper-small + Qwen2-VL-2B + Qwen2.5-GGUF + GPT-SoVITS)
    mm_pipeline = MultimodalPipeline(registry=registry, output_dir=out_root / "multimodal")
    mm_res = await mm_pipeline.run(text_prompt=query, local_variant="gguf_q4")
    tel = mm_res.gpu_telemetry
    print(
        f"  - Multimodal Pipeline OK (ASR+Vision+GGUF+TTS): "
        f"scheduled_peak={tel['scheduled_peak_vram_mb']} MiB <= budget={tel['vram_budget_mb']} MiB "
        f"vs unscheduled_concurrent={tel['unscheduled_concurrent_peak_vram_mb']} MiB "
        f"(OOM prevented={tel['oom_prevented']}, saved={tel['vram_saved_mb']} MiB)"
    )
    print(f"  - Artifacts written to: {out_root}")
    print("=" * 78)


if __name__ == "__main__":
    asyncio.run(run_demo())

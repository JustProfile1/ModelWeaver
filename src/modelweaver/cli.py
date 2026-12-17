"""Unified ModelWeaver CLI (`python -m modelweaver <command>`)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Sequence

from modelweaver.config import get_settings
from modelweaver.data.pipeline import DataPipeline
from modelweaver.eval.double_blind import BlindJudgment, create_blind_review_sheet, score_blind_reviews
from modelweaver.eval.reporter import export_report
from modelweaver.eval.runner import EvaluationRunner, load_eval_benchmark
from modelweaver.multimodal.pipeline import MultimodalPipeline
from modelweaver.orchestrator.graph import CloudEdgeOrchestrator
from modelweaver.serving.registry import ModelRegistry
from modelweaver.training.export_gguf import GGUFExporter
from modelweaver.training.sft_dpo_runner import SFTDPORunner
from modelweaver.training.visualizer import render_training_curves_html
from modelweaver.training.vram_estimator import compare_training_methods


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _cmd_data_build(args: argparse.Namespace) -> int:
    settings = get_settings()
    sft_in = Path(args.sft_input) if args.sft_input else (settings.sample_data_dir / "raw_sft_corpus.jsonl")
    dpo_in = Path(args.dpo_input) if args.dpo_input else (settings.sample_data_dir / "raw_dpo_pairs.jsonl")
    out_dir = Path(args.output_dir) if args.output_dir else (settings.outputs_dir / "processed_data")

    pipeline = DataPipeline(simhash_threshold=args.simhash_threshold)
    reports = pipeline.run_all(sft_in, dpo_in, out_dir, val_ratio=args.val_ratio)
    _print_json({k: v.to_dict() for k, v in reports.items()})
    return 0


def _cmd_train_vram(args: argparse.Namespace) -> int:
    results = compare_training_methods(
        model_name=args.model,
        stage=args.stage,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vram_budget_mb=args.budget_mb,
    )
    _print_json([r.to_dict() for r in results])
    return 0


def _cmd_train_plan(args: argparse.Namespace) -> int:
    runner = SFTDPORunner(vram_budget_mb=args.budget_mb)
    res = runner.run_llamafactory(Path(args.config), dry_run=not args.execute)
    _print_json(res)
    return 0


def _cmd_train_plot(args: argparse.Namespace) -> int:
    settings = get_settings()
    out = Path(args.output) if args.output else (settings.outputs_dir / "training_curves.html")
    log = SFTDPORunner.build_reference_training_log(model_name=args.model)
    render_training_curves_html(log, output_path=out)
    _print_json({"status": "rendered", "output_html": str(out), "vram_peak_mb": log.vram_peak_mb})
    return 0


def _cmd_train_export_gguf(args: argparse.Namespace) -> int:
    exporter = GGUFExporter()
    res = exporter.export(
        base_model=args.base_model,
        adapter_path=Path(args.adapter_path),
        output_dir=Path(args.output_dir),
        quant_type=args.quant_type,
        dry_run=not args.execute,
    )
    _print_json(res)
    return 0


def _cmd_eval_run(args: argparse.Namespace) -> int:
    settings = get_settings()
    bench = Path(args.benchmark) if args.benchmark else (settings.sample_data_dir / "eval_benchmark.jsonl")
    out_dir = Path(args.output_dir) if args.output_dir else (settings.outputs_dir / "eval")
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    async def _run() -> dict[str, object]:
        registry = ModelRegistry(settings=settings)
        runner = EvaluationRunner(registry=registry)
        cases = load_eval_benchmark(bench)
        report = await runner.evaluate_models(cases=cases, variants=variants)
        files = export_report(report, out_dir, html_filename=args.html_name)
        return {
            "variants": report.variants,
            "summaries": {k: v.model_dump() for k, v in report.summaries.items()},
            "uplift_vs_base": report.uplift_vs_base,
            "files": {k: str(v) for k, v in files.items()},
        }

    _print_json(asyncio.run(_run()))
    return 0


def _cmd_eval_blind(args: argparse.Namespace) -> int:
    settings = get_settings()
    bench = Path(args.benchmark) if args.benchmark else (settings.sample_data_dir / "eval_benchmark.jsonl")
    out_dir = Path(args.output_dir) if args.output_dir else (settings.outputs_dir / "double_blind")

    async def _run() -> dict[str, object]:
        registry = ModelRegistry(settings=settings)
        runner = EvaluationRunner(registry=registry)
        cases = load_eval_benchmark(bench)
        report = await runner.evaluate_models(cases=cases, variants=[args.model_a, args.model_b])
        preds_a = {c.case.case_id: c.prediction for c in report.case_scores if c.prediction.model_variant == args.model_a}
        preds_b = {c.case.case_id: c.prediction for c in report.case_scores if c.prediction.model_variant == args.model_b}
        files = create_blind_review_sheet(args.model_a, args.model_b, cases, preds_a, preds_b, out_dir)
        return {k: str(v) for k, v in files.items()}

    _print_json(asyncio.run(_run()))
    return 0


def _cmd_orchestrate(args: argparse.Namespace) -> int:
    settings = get_settings()

    async def _run() -> dict[str, object]:
        registry = ModelRegistry(settings=settings)
        orch = CloudEdgeOrchestrator(registry=registry)
        res = await orch.run(
            user_query=args.query,
            local_variant=args.variant,
            enable_escalation=not args.no_escalation,
        )
        return res.model_dump()

    _print_json(asyncio.run(_run()))
    return 0


def _cmd_multimodal(args: argparse.Namespace) -> int:
    settings = get_settings()

    async def _run() -> dict[str, object]:
        registry = ModelRegistry(settings=settings)
        mm = MultimodalPipeline(registry=registry)
        res = await mm.run(
            text_prompt=args.prompt,
            local_variant=args.variant,
        )
        return res.model_dump()

    _print_json(asyncio.run(_run()))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "modelweaver.api.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelweaver",
        description="ModelWeaver: Lightweight LLM Fine-Tuning, Evaluation & Cloud-Edge Multimodal Platform",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # data build
    p_data = sub.add_parser("data", help="Vertical-domain data governance commands")
    data_sub = p_data.add_subparsers(dest="data_cmd", required=True)
    p_db = data_sub.add_parser("build", help="Clean, dedup, filter, and export LLaMA-Factory SFT+DPO datasets")
    p_db.add_argument("--sft-input", default=None)
    p_db.add_argument("--dpo-input", default=None)
    p_db.add_argument("--output-dir", default=None)
    p_db.add_argument("--simhash-threshold", type=int, default=3)
    p_db.add_argument("--val-ratio", type=float, default=0.15)
    p_db.set_defaults(func=_cmd_data_build)

    # train
    p_train = sub.add_parser("train", help="8GB VRAM estimation, SFT+DPO planning, curve plots, and GGUF export")
    train_sub = p_train.add_subparsers(dest="train_cmd", required=True)

    p_vram = train_sub.add_parser("estimate-vram", help="Compare FP16 vs LoRA vs 4-bit QLoRA VRAM usage")
    p_vram.add_argument("--model", default="Qwen2.5-7B-Instruct")
    p_vram.add_argument("--stage", choices=["sft", "dpo"], default="sft")
    p_vram.add_argument("--batch-size", type=int, default=1)
    p_vram.add_argument("--seq-len", type=int, default=1024)
    p_vram.add_argument("--budget-mb", type=int, default=8192)
    p_vram.set_defaults(func=_cmd_train_vram)

    p_plan = train_sub.add_parser("plan", help="Validate LLaMA-Factory YAML with 8GB VRAM preflight")
    p_plan.add_argument("--config", required=True)
    p_plan.add_argument("--budget-mb", type=int, default=8192)
    p_plan.add_argument("--execute", action="store_true", help="Execute llamafactory-cli instead of dry-run")
    p_plan.set_defaults(func=_cmd_train_plan)

    p_plot = train_sub.add_parser("plot", help="Render standalone HTML training curve dashboard")
    p_plot.add_argument("--model", default="Qwen2.5-7B-Instruct")
    p_plot.add_argument("--output", default=None)
    p_plot.set_defaults(func=_cmd_train_plot)

    p_gguf = train_sub.add_parser("export-gguf", help="Merge LoRA & export 4-bit GGUF via llama.cpp")
    p_gguf.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    p_gguf.add_argument("--adapter-path", default="checkpoints/qwen2_5_7b_qlora_dpo")
    p_gguf.add_argument("--output-dir", default="outputs/gguf")
    p_gguf.add_argument("--quant-type", choices=["Q4_0", "Q4_K_M", "Q5_K_M", "Q8_0"], default="Q4_K_M")
    p_gguf.add_argument("--execute", action="store_true")
    p_gguf.set_defaults(func=_cmd_train_export_gguf)

    # eval
    p_eval = sub.add_parser("eval", help="Automated comparative evaluation & double-blind review")
    eval_sub = p_eval.add_subparsers(dest="eval_cmd", required=True)

    p_er = eval_sub.add_parser("run", help="Evaluate base/sft/sft_dpo/gguf_q4 and export HTML/CSV/JSONL reports")
    p_er.add_argument("--benchmark", default=None)
    p_er.add_argument("--variants", default="base,sft,sft_dpo,gguf_q4")
    p_er.add_argument("--output-dir", default=None)
    p_er.add_argument("--html-name", default="eval_report.html")
    p_er.set_defaults(func=_cmd_eval_run)

    p_eb = eval_sub.add_parser("blind-create", help="Generate double-blind human review CSV & HTML sheets")
    p_eb.add_argument("--model-a", default="base")
    p_eb.add_argument("--model-b", default="sft_dpo")
    p_eb.add_argument("--benchmark", default=None)
    p_eb.add_argument("--output-dir", default=None)
    p_eb.set_defaults(func=_cmd_eval_blind)

    # orchestrate
    p_orch = sub.add_parser("orchestrate", help="Run Cloud-Edge LangGraph Send multi-agent DAG")
    p_orch.add_argument("--query", required=True)
    p_orch.add_argument("--variant", default=None)
    p_orch.add_argument("--no-escalation", action="store_true")
    p_orch.set_defaults(func=_cmd_orchestrate)

    # multimodal
    p_mm = sub.add_parser("multimodal", help="Run Whisper + Qwen2-VL + Local LLM + GPT-SoVITS under GPU mutex")
    p_mm.add_argument("--prompt", default="华东集群 checkout-api 发生 502 支付异常，请生成工单分派并语音播报。")
    p_mm.add_argument("--variant", default="gguf_q4")
    p_mm.set_defaults(func=_cmd_multimodal)

    # serve
    p_srv = sub.add_parser("serve", help="Start FastAPI server and Web Workbench")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))

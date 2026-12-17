"""FastAPI application exposing ModelWeaver REST APIs and serving the interactive Web Workbench."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from modelweaver import __version__
from modelweaver.config import ModelWeaverSettings, get_settings
from modelweaver.eval.reporter import export_report
from modelweaver.eval.runner import EvaluationRunner, load_eval_benchmark
from modelweaver.eval.schemas import EvalComparisonReport
from modelweaver.multimodal.pipeline import MultimodalPipeline
from modelweaver.orchestrator.graph import CloudEdgeOrchestrator
from modelweaver.serving.registry import ModelRegistry
from modelweaver.training.vram_estimator import (
    compare_training_methods,
    estimate_training_vram,
)


class ModelSwitchRequest(BaseModel):
    variant: str = Field(..., description="Target local variant: base | sft | sft_dpo | gguf_q4 | qwen1_5b_sft_dpo")
    evict_previous: bool = True


class GPUEvictRequest(BaseModel):
    slot_name: str | None = None


class OrchestrateRequest(BaseModel):
    query: str = Field(..., min_length=4, description="User enterprise cloud-ops request")
    local_variant: str | None = Field(
        default=None, description="Optional edge variant override; defaults to active local variant"
    )
    enable_escalation: bool = True


class MultimodalRequest(BaseModel):
    text_prompt: str | None = Field(
        default="华东集群 checkout-api 发生 502 支付异常，请结合监控截图与语音记录生成工单分派并语音播报。"
    )
    enable_asr: bool = True
    enable_vision: bool = True
    enable_tts: bool = True
    image_hint: str | None = "grafana_checkout_502_panel.png"
    transcript_hint: str | None = None
    local_variant: str | None = None


class EvalRunRequest(BaseModel):
    variants: list[str] = Field(default_factory=lambda: ["base", "sft", "sft_dpo", "gguf_q4"])
    export_artifacts: bool = False


class VRAMEstimateRequest(BaseModel):
    model_name: str = "Qwen2.5-7B-Instruct"
    method: Literal["full_fp16", "lora_bf16", "qlora_nf4"] = "qlora_nf4"
    stage: Literal["sft", "dpo"] = "sft"
    batch_size: int = Field(default=1, ge=1, le=32)
    seq_len: int = Field(default=1024, ge=128, le=8192)
    lora_rank: int = Field(default=16, ge=4, le=128)
    gradient_checkpointing: bool = True
    optimizer: Literal["adamw_torch", "paged_adamw_8bit"] = "paged_adamw_8bit"
    vram_budget_mb: int = Field(default=8192, ge=2048, le=81920)


class PlatformRuntime:
    """Container holding live subsystem instances for the FastAPI app."""

    def __init__(self, settings: ModelWeaverSettings) -> None:
        self.settings = settings
        self.registry = ModelRegistry(settings=settings)
        self.orchestrator = CloudEdgeOrchestrator(registry=self.registry)
        self.multimodal = MultimodalPipeline(registry=self.registry)
        self.eval_runner = EvaluationRunner(registry=self.registry)
        self.latest_eval: EvalComparisonReport | None = None


def create_app(settings: ModelWeaverSettings | None = None) -> FastAPI:
    """Create and wire a FastAPI ModelWeaver application instance."""
    cfg = settings or get_settings()
    runtime = PlatformRuntime(cfg)

    api = FastAPI(
        title="ModelWeaver Platform API",
        version=__version__,
        description=(
            "Lightweight LLM Fine-Tuning (SFT+DPO), Automated Comparative Evaluation, "
            "Cloud-Edge LangGraph Multi-Agent Orchestration, and 8GB Low-VRAM Multimodal Serving."
        ),
    )
    api.state.runtime = runtime

    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    web_dir: Path = cfg.web_dir
    if web_dir.exists():
        api.mount("/web", StaticFiles(directory=str(web_dir)), name="web")

    @api.get("/", include_in_schema=False)
    async def serve_workbench() -> FileResponse:
        index_file = web_dir / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Web workbench index.html not found.")
        return FileResponse(str(index_file))

    @api.get("/api/health")
    async def health() -> dict[str, Any]:
        telemetry = runtime.registry.gpu_scheduler.get_telemetry()
        return {
            "status": "ok",
            "version": __version__,
            "mode": cfg.mode,
            "active_local_variant": runtime.registry.active_local_variant,
            "vram_budget_mb": telemetry["vram_budget_mb"],
            "current_vram_mb": telemetry["current_vram_mb"],
            "scheduled_peak_vram_mb": telemetry["scheduled_peak_vram_mb"],
        }

    @api.get("/api/models")
    async def get_models() -> dict[str, Any]:
        return runtime.registry.list_models()

    @api.post("/api/models/switch")
    async def switch_model(req: ModelSwitchRequest) -> dict[str, Any]:
        try:
            rec = await runtime.registry.switch_active_local(
                new_variant=req.variant, evict_previous=req.evict_previous
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "status": "switched",
            "switch_record": rec.model_dump(),
            "active_local_variant": runtime.registry.active_local_variant,
            "gpu_telemetry": runtime.registry.gpu_scheduler.get_telemetry(),
        }

    @api.get("/api/gpu/status")
    async def gpu_status() -> dict[str, Any]:
        return runtime.registry.gpu_scheduler.get_telemetry()

    @api.post("/api/gpu/evict")
    async def gpu_evict(req: GPUEvictRequest) -> dict[str, Any]:
        if req.slot_name:
            evicted = await runtime.registry.gpu_scheduler.evict_slot(req.slot_name)
            return {
                "evicted_count": 1 if evicted else 0,
                "gpu_telemetry": runtime.registry.gpu_scheduler.get_telemetry(),
            }
        count = await runtime.registry.gpu_scheduler.evict_all()
        return {
            "evicted_count": count,
            "gpu_telemetry": runtime.registry.gpu_scheduler.get_telemetry(),
        }

    @api.post("/api/orchestrate")
    async def orchestrate(req: OrchestrateRequest) -> dict[str, Any]:
        try:
            result = await runtime.orchestrator.run(
                user_query=req.query,
                local_variant=req.local_variant,
                enable_escalation=req.enable_escalation,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            **result.model_dump(),
            "gpu_telemetry": runtime.registry.gpu_scheduler.get_telemetry(),
        }

    @api.post("/api/multimodal/run")
    async def run_multimodal(req: MultimodalRequest) -> dict[str, Any]:
        try:
            result = await runtime.multimodal.run(
                text_prompt=req.text_prompt,
                enable_asr=req.enable_asr,
                enable_vision=req.enable_vision,
                enable_tts=req.enable_tts,
                image_hint=req.image_hint,
                transcript_hint=req.transcript_hint,
                local_variant=req.local_variant,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return result.model_dump()

    @api.post("/api/eval/run")
    async def run_eval(req: EvalRunRequest) -> dict[str, Any]:
        bench_path = cfg.sample_data_dir / "eval_benchmark.jsonl"
        if not bench_path.exists():
            raise HTTPException(status_code=404, detail="eval_benchmark.jsonl not found.")
        cases = load_eval_benchmark(bench_path)
        try:
            report = await runtime.eval_runner.evaluate_models(
                cases=cases, variants=req.variants
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        runtime.latest_eval = report

        exported: dict[str, str] = {}
        if req.export_artifacts:
            paths = export_report(report, cfg.outputs_dir / "eval")
            exported = {k: str(v) for k, v in paths.items()}

        return {
            "benchmark_name": report.benchmark_name,
            "generated_at": report.generated_at,
            "variants": report.variants,
            "summaries": {k: v.model_dump() for k, v in report.summaries.items()},
            "uplift_vs_base": report.uplift_vs_base,
            "exported_files": exported,
        }

    @api.get("/api/eval/latest")
    async def get_latest_eval() -> dict[str, Any]:
        if runtime.latest_eval is None:
            bench_path = cfg.sample_data_dir / "eval_benchmark.jsonl"
            cases = load_eval_benchmark(bench_path)
            runtime.latest_eval = await runtime.eval_runner.evaluate_models(
                cases=cases, variants=["base", "sft", "sft_dpo", "gguf_q4"]
            )
        report = runtime.latest_eval
        return {
            "benchmark_name": report.benchmark_name,
            "generated_at": report.generated_at,
            "variants": report.variants,
            "summaries": {k: v.model_dump() for k, v in report.summaries.items()},
            "uplift_vs_base": report.uplift_vs_base,
        }

    @api.post("/api/training/vram-estimate")
    async def vram_estimate(req: VRAMEstimateRequest) -> dict[str, Any]:
        try:
            selected = estimate_training_vram(
                model_name=req.model_name,
                method=req.method,
                stage=req.stage,
                batch_size=req.batch_size,
                seq_len=req.seq_len,
                lora_rank=req.lora_rank,
                gradient_checkpointing=req.gradient_checkpointing,
                optimizer=req.optimizer,
                vram_budget_mb=req.vram_budget_mb,
            )
            comparison = compare_training_methods(
                model_name=req.model_name,
                stage=req.stage,
                batch_size=req.batch_size,
                seq_len=req.seq_len,
                vram_budget_mb=req.vram_budget_mb,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "selected": selected.to_dict(),
            "comparison": [c.to_dict() for c in comparison],
        }

    return api


app = create_app()

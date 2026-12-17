"""Unified low-VRAM multimodal pipeline: Whisper-small + Qwen2-VL-2B + LLM + GPT-SoVITS without OOM."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from modelweaver.multimodal.asr import ASRResult, WhisperASRAdapter
from modelweaver.multimodal.tts import GPTSoVITSAdapter, TTSResult
from modelweaver.multimodal.vision import Qwen2VLAdapter, VisionResult
from modelweaver.serving.backends import GenerationRequest
from modelweaver.serving.gpu_scheduler import GPUScheduler
from modelweaver.serving.registry import ModelRegistry


class MultimodalWorkflowResult(BaseModel):
    """End-to-end result & VRAM governance proof for a multimodal task."""

    asr: ASRResult | None = None
    vision: VisionResult | None = None
    llm_variant: str
    llm_response: str
    tts: TTSResult | None = None
    total_latency_ms: float
    gpu_telemetry: dict[str, Any]


class MultimodalPipeline:
    """Coordinates ASR -> Vision -> Local Quantized LLM -> TTS on a single 8GB VRAM GPU.

    All four models share one GPUScheduler mutex with lazy loading and immediate post-task
    eviction for multimodal spike models, ensuring peak VRAM stays safely below 8,192 MiB
    even though the combined concurrent footprint exceeds 12,900 MiB.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        output_dir: Path | None = None,
    ) -> None:
        self.registry = registry
        self.gpu_scheduler: GPUScheduler = registry.gpu_scheduler
        self.output_dir = output_dir or (registry.settings.outputs_dir / "multimodal")
        mode = registry.settings.mode

        self.vision = Qwen2VLAdapter(
            gpu_scheduler=self.gpu_scheduler,
            model_id=registry.settings.qwen_vl_model,
            vram_mb=4300,
            mode=mode,
        )
        self.asr = WhisperASRAdapter(
            gpu_scheduler=self.gpu_scheduler,
            model_id=registry.settings.whisper_model,
            vram_mb=1150,
            mode=mode,
        )
        self.tts = GPTSoVITSAdapter(
            gpu_scheduler=self.gpu_scheduler,
            sidecar_url=registry.settings.gpt_sovits_url,
            vram_mb=2800,
            mode=mode,
        )

    async def run(
        self,
        text_prompt: str | None = None,
        enable_asr: bool = True,
        enable_vision: bool = True,
        enable_tts: bool = True,
        audio_path: Path | None = None,
        image_path: Path | None = None,
        transcript_hint: str | None = None,
        image_hint: str | None = None,
        local_variant: str | None = None,
    ) -> MultimodalWorkflowResult:
        """Execute serialized multimodal pipeline without exceeding the 8GB VRAM budget."""
        t0 = time.perf_counter()
        asr_res: ASRResult | None = None
        vision_res: VisionResult | None = None
        tts_res: TTSResult | None = None

        # Stage 1: Whisper-small ASR (1,150 MiB -> immediately evicted)
        if enable_asr:
            asr_res = await self.asr.transcribe(
                audio_path=audio_path,
                transcript_hint=transcript_hint or text_prompt,
            )

        # Stage 2: Qwen2-VL-2B Vision (4,300 MiB -> immediately evicted)
        if enable_vision:
            vision_res = await self.vision.analyze(
                prompt="识别监控截图中的关键错误率、连接池与延迟告警",
                image_path=image_path,
                image_hint=image_hint,
            )

        # Stage 3: Local Fine-Tuned / Quantized LLM reasoning (e.g., gguf_q4 4,750 MiB)
        variant = local_variant or self.registry.active_local_variant
        llm_backend = self.registry.get_backend(variant)
        fused_parts = []
        if text_prompt:
            fused_parts.append(f"用户文本指令：{text_prompt}")
        if asr_res:
            fused_parts.append(f"语音转写内容：{asr_res.transcript}")
        if vision_res:
            fused_parts.append(f"视觉监控解析：{vision_res.description}")
        fused_prompt = (
            "请根据以下多模态运维告警信息输出严格 JSON 工单分派对象（仅输出 JSON）：\n"
            + "\n".join(fused_parts)
        )
        llm_resp = await llm_backend.generate(
            GenerationRequest(
                prompt=fused_prompt,
                metadata={"scenario": "ticket_triage", "multimodal": True},
            )
        )

        # Stage 4: GPT-SoVITS Voice Reply (2,800 MiB -> budget-aware eviction of LLM if needed, then immediate release!)
        if enable_tts:
            wav_out = self.output_dir / f"reply_{int(time.time() * 1000)}.wav"
            summary_speech = (
                f"ModelWeaver 已完成多模态告警分析，由本地模型 {variant} 生成工单分派结果，请及时确认处理。"
            )
            tts_res = await self.tts.synthesize(text=summary_speech, output_path=wav_out)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return MultimodalWorkflowResult(
            asr=asr_res,
            vision=vision_res,
            llm_variant=variant,
            llm_response=llm_resp.text,
            tts=tts_res,
            total_latency_ms=total_ms,
            gpu_telemetry=self.gpu_scheduler.get_telemetry(),
        )

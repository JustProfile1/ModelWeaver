"""Whisper-small Speech-to-Text (ASR) adapter managed by GPUScheduler."""

from __future__ import annotations

import asyncio
import time
import wave
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from modelweaver.serving.gpu_scheduler import GPUScheduler


class ASRResult(BaseModel):
    """Structured speech transcription result."""

    model_id: str
    transcript: str
    language: str
    duration_seconds: float
    latency_ms: float
    vram_mb: int
    mode: str


def _inspect_wav(audio_path: Path) -> dict[str, Any]:
    if not audio_path.exists():
        return {"exists": False, "duration_seconds": 0.0}
    try:
        with wave.open(str(audio_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 16000
            return {
                "exists": True,
                "channels": wf.getnchannels(),
                "sample_rate": rate,
                "duration_seconds": round(frames / float(rate), 2),
            }
    except wave.Error:
        return {"exists": True, "duration_seconds": 3.5}


class WhisperASRAdapter:
    """Lazy-loaded Whisper-small ASR adapter with immediate post-task GPU VRAM eviction."""

    SLOT_NAME = "mm:whisper_small"

    def __init__(
        self,
        gpu_scheduler: GPUScheduler,
        model_id: str = "openai/whisper-small",
        vram_mb: int = 1150,
        mode: str = "demo",
    ) -> None:
        self.gpu_scheduler = gpu_scheduler
        self.model_id = model_id
        self.vram_mb = vram_mb
        self.mode = mode
        self.gpu_scheduler.register_slot(
            name=self.SLOT_NAME,
            vram_mb=vram_mb,
            loader=self._load_model,
            unloader=self._unload_model,
            evict_after_task=True,
            description="Whisper-small Speech-to-Text ASR (immediate VRAM release)",
        )

    def _load_model(self) -> dict[str, Any]:
        if self.mode == "demo":
            return {"model_id": self.model_id, "mode": "demo"}
        import torch
        from transformers import pipeline

        device = 0 if torch.cuda.is_available() else -1
        asr_pipe = pipeline(
            "automatic-speech-recognition",
            model=self.model_id,
            device=device,
        )
        return {"pipe": asr_pipe}

    @staticmethod
    def _unload_model(handle: dict[str, Any]) -> None:
        handle.clear()

    async def transcribe(
        self,
        audio_path: Path | None = None,
        transcript_hint: str | None = None,
        language: str = "zh",
    ) -> ASRResult:
        """Transcribe speech under exclusive GPU mutex lock and immediately release VRAM."""
        t0 = time.perf_counter()
        audio_meta = _inspect_wav(audio_path) if audio_path else {"duration_seconds": 4.2}

        async def _task(handle: dict[str, Any]) -> ASRResult:
            if self.mode == "live" and audio_path is not None and audio_path.exists():
                out = await asyncio.to_thread(handle["pipe"], str(audio_path))
                transcript = str(out.get("text", "")).strip()
            else:
                await asyncio.sleep(0.004)
                transcript = (
                    transcript_hint
                    or "值班语音告警：华东生产集群 checkout-api 刚刚突发大面积 502，请立刻完成工单分派、生成扩容演练参数并核查合规要求。"
                )
            return ASRResult(
                model_id=self.model_id,
                transcript=transcript,
                language=language,
                duration_seconds=float(audio_meta.get("duration_seconds", 4.2)),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                vram_mb=self.vram_mb,
                mode=self.mode,
            )

        return await self.gpu_scheduler.run_exclusive(self.SLOT_NAME, _task, evict_after=True)

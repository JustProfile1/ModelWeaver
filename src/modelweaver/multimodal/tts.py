"""GPT-SoVITS voice synthesis adapter managed by GPUScheduler."""

from __future__ import annotations

import asyncio
import math
import struct
import time
import wave
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel

from modelweaver.serving.gpu_scheduler import GPUScheduler


class TTSResult(BaseModel):
    """Structured voice synthesis output metadata."""

    model_id: str
    text_synthesized: str
    audio_path: str
    duration_seconds: float
    size_bytes: int
    sample_rate: int
    latency_ms: float
    vram_mb: int
    mode: str


def _write_synthetic_wav(output_path: Path, duration_sec: float = 0.8, sample_rate: int = 16000) -> int:
    """Write a clean, valid 16-bit PCM WAV chime for offline/demo verification."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1600, int(duration_sec * sample_rate))
    freq_hz = 440.0
    frames = bytearray()
    for i in range(n_frames):
        t = i / sample_rate
        envelope = math.sin(math.pi * (i / n_frames))
        sample = int(9000 * envelope * math.sin(2.0 * math.pi * freq_hz * t))
        frames.extend(struct.pack("<h", sample))
    with wave.open(str(output_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return output_path.stat().st_size


class GPTSoVITSAdapter:
    """GPT-SoVITS voice synthesis adapter coordinated via GPUScheduler mutex."""

    SLOT_NAME = "mm:gpt_sovits"

    def __init__(
        self,
        gpu_scheduler: GPUScheduler,
        sidecar_url: str = "http://localhost:9880",
        vram_mb: int = 2800,
        mode: str = "demo",
    ) -> None:
        self.gpu_scheduler = gpu_scheduler
        self.sidecar_url = sidecar_url.rstrip("/")
        self.vram_mb = vram_mb
        self.mode = mode
        self.gpu_scheduler.register_slot(
            name=self.SLOT_NAME,
            vram_mb=vram_mb,
            loader=lambda: {"url": self.sidecar_url, "mode": self.mode},
            unloader=lambda handle: handle.clear(),
            evict_after_task=True,
            description="GPT-SoVITS Voice Cloning TTS (immediate VRAM release)",
        )

    async def synthesize(
        self,
        text: str,
        output_path: Path,
        text_lang: str = "zh",
        ref_audio_path: str | None = None,
    ) -> TTSResult:
        """Synthesize voice audio under exclusive GPU mutex lock and immediately release VRAM."""
        t0 = time.perf_counter()
        spoken = text[:280].strip() or "ModelWeaver 运维播报完成。"

        async def _task(_handle: dict[str, Any]) -> TTSResult:
            sample_rate = 16000
            if self.mode == "live":
                payload: dict[str, Any] = {
                    "text": spoken,
                    "text_lang": text_lang,
                    "media_type": "wav",
                }
                if ref_audio_path:
                    payload["ref_audio_path"] = ref_audio_path
                async with httpx.AsyncClient(timeout=60.0) as client:
                    resp = await client.post(f"{self.sidecar_url}/tts", json=payload)
                    resp.raise_for_status()
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_bytes(resp.content)
                    size_bytes = len(resp.content)
                duration = round(max(0.5, len(spoken) * 0.14), 2)
            else:
                await asyncio.sleep(0.004)
                duration = round(min(2.5, max(0.4, len(spoken) * 0.02)), 2)
                size_bytes = _write_synthetic_wav(output_path, duration_sec=duration, sample_rate=sample_rate)

            return TTSResult(
                model_id="gpt-sovits-v2",
                text_synthesized=spoken,
                audio_path=str(output_path),
                duration_seconds=duration,
                size_bytes=size_bytes,
                sample_rate=sample_rate,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                vram_mb=self.vram_mb,
                mode=self.mode,
            )

        return await self.gpu_scheduler.run_exclusive(self.SLOT_NAME, _task, evict_after=True)

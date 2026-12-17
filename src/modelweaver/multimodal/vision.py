"""Qwen2-VL-2B-Instruct vision understanding adapter managed by GPUScheduler."""

from __future__ import annotations

import asyncio
import struct
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from modelweaver.serving.gpu_scheduler import GPUScheduler


class VisionResult(BaseModel):
    """Structured output of Qwen2-VL-2B visual inspection."""

    model_id: str
    description: str
    detected_signals: list[str]
    image_metadata: dict[str, Any]
    latency_ms: float
    vram_mb: int
    mode: str


def _inspect_image_header(image_path: Path) -> dict[str, Any]:
    """Read basic image dimensions & format using stdlib only (PNG/JPEG/BMP)."""
    if not image_path.exists():
        return {"exists": False, "path": str(image_path)}
    data = image_path.read_bytes()
    meta: dict[str, Any] = {
        "exists": True,
        "file_name": image_path.name,
        "size_bytes": len(data),
    }
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        meta.update({"format": "PNG", "width": w, "height": h})
    elif data[:2] == b"\xff\xd8":
        meta["format"] = "JPEG"
    else:
        meta["format"] = image_path.suffix.lstrip(".").upper() or "BINARY"
    return meta


class Qwen2VLAdapter:
    """Lazy-loaded Qwen2-VL-2B adapter with immediate post-task GPU VRAM release."""

    SLOT_NAME = "mm:qwen2_vl_2b"

    def __init__(
        self,
        gpu_scheduler: GPUScheduler,
        model_id: str = "Qwen/Qwen2-VL-2B-Instruct",
        vram_mb: int = 4300,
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
            description="Qwen2-VL-2B-Instruct Vision Understanding (immediate VRAM release)",
        )

    def _load_model(self) -> dict[str, Any]:
        if self.mode == "demo":
            return {"model_id": self.model_id, "mode": "demo"}
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        model.eval()
        return {"model": model, "processor": processor}

    @staticmethod
    def _unload_model(handle: dict[str, Any]) -> None:
        handle.clear()

    def _infer_live(self, handle: dict[str, Any], image_path: Path, prompt: str) -> str:
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        processor = handle["processor"]
        model = handle["model"]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=256)
        gen = out_ids[0][inputs["input_ids"].shape[1] :]
        return processor.decode(gen, skip_special_tokens=True).strip()

    async def analyze(
        self,
        prompt: str = "分析运维监控截图中的异常指标与告警来源",
        image_path: Path | None = None,
        image_hint: str | None = None,
    ) -> VisionResult:
        """Analyze an image under exclusive GPU mutex lock and immediately release VRAM."""
        t0 = time.perf_counter()
        meta = _inspect_image_header(image_path) if image_path else {"source": "inline_hint"}

        async def _task(handle: dict[str, Any]) -> VisionResult:
            if self.mode == "live" and image_path is not None and image_path.exists():
                desc = await asyncio.to_thread(self._infer_live, handle, image_path, prompt)
                signals = ["live_qwen2_vl_inference"]
            else:
                await asyncio.sleep(0.005)
                context = image_hint or (image_path.name if image_path else "grafana_checkout_502_panel.png")
                desc = (
                    f"[Qwen2-VL-2B 视觉解析] 已识别运维监控截图（{context}）："
                    "checkout-api 5xx 错误率曲线在 14:22 跃升至 22.4%，"
                    "billing-postgres 活跃连接数触及 98% 红线，P99 延迟达到 3.8s。"
                )
                signals = [
                    "checkout-api:502_rate=22.4%",
                    "billing-postgres:pool_util=98%",
                    "p99_latency=3800ms",
                ]
            return VisionResult(
                model_id=self.model_id,
                description=desc,
                detected_signals=signals,
                image_metadata=meta,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                vram_mb=self.vram_mb,
                mode=self.mode,
            )

        return await self.gpu_scheduler.run_exclusive(self.SLOT_NAME, _task, evict_after=True)

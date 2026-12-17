"""Tests for Subsystem 4 & 6: GPUScheduler mutex, eviction, ModelRegistry hot-switch, and Multimodal pipeline."""

from __future__ import annotations

import asyncio
import wave
from pathlib import Path

import pytest

from modelweaver.config import ModelWeaverSettings, detect_project_root
from modelweaver.multimodal.pipeline import MultimodalPipeline
from modelweaver.serving.gpu_scheduler import GPUScheduler
from modelweaver.serving.registry import ModelRegistry


def test_gpu_scheduler_mutex_prevents_concurrent_overlap() -> None:
    scheduler = GPUScheduler(vram_budget_mb=8192)
    scheduler.register_slot("m1", vram_mb=4000, loader=lambda: "h1", evict_after_task=False)
    scheduler.register_slot("m2", vram_mb=4500, loader=lambda: "h2", evict_after_task=True)

    active = 0
    max_active = 0

    async def worker(slot_name: str) -> str:
        async def _inner(_h: str) -> str:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            await asyncio.sleep(0.015)
            active -= 1
            return slot_name

        return await scheduler.run_exclusive(slot_name, _inner)

    async def _run() -> list[str]:
        return await asyncio.gather(worker("m1"), worker("m2"), worker("m1"))

    results = asyncio.run(_run())
    assert sorted(results) == ["m1", "m1", "m2"]
    assert max_active == 1  # Strict mutual exclusion!
    assert scheduler.peak_vram_mb <= 8192
    assert scheduler.unscheduled_concurrent_peak_mb == 8500
    assert scheduler.get_telemetry()["oom_prevented"] is True


def test_gpu_scheduler_lazy_load_and_immediate_eviction() -> None:
    scheduler = GPUScheduler(vram_budget_mb=8192)
    unloaded = False

    def _unload(_handle: object) -> None:
        nonlocal unloaded
        unloaded = True

    scheduler.register_slot(
        "vision", vram_mb=4300, loader=lambda: {"loaded": True}, unloader=_unload, evict_after_task=True
    )
    assert scheduler.current_vram_mb == 0  # Lazy: not loaded yet

    out = asyncio.run(scheduler.run_exclusive("vision", lambda h: h["loaded"]))
    assert out is True
    assert unloaded is True
    assert scheduler.current_vram_mb == 0  # Released immediately after task
    assert scheduler.peak_vram_mb == 4300


def test_gpu_scheduler_rejects_oversized_single_model() -> None:
    scheduler = GPUScheduler(vram_budget_mb=4096)
    scheduler.register_slot("too_big", vram_mb=6000, loader=lambda: "x")
    with pytest.raises(MemoryError):
        asyncio.run(scheduler.run_exclusive("too_big", lambda h: h))


def test_model_registry_zero_downtime_hot_switch() -> None:
    root = detect_project_root()
    settings = ModelWeaverSettings(mode="demo", project_root=root, active_local_variant="sft_dpo")
    registry = ModelRegistry(settings=settings)
    assert registry.active_local_variant == "sft_dpo"

    rec = asyncio.run(registry.switch_active_local("gguf_q4"))
    assert rec.previous_variant == "sft_dpo"
    assert rec.new_variant == "gguf_q4"
    assert registry.active_local_variant == "gguf_q4"

    # Cloud tier cannot be set as active local edge model
    with pytest.raises(ValueError):
        asyncio.run(registry.switch_active_local("cloud"))

    # Unknown variant raises KeyError
    with pytest.raises(KeyError):
        asyncio.run(registry.switch_active_local("nonexistent_variant"))


def test_multimodal_pipeline_prevents_8gb_oom_and_generates_wav(tmp_path: Path) -> None:
    root = detect_project_root()
    settings = ModelWeaverSettings(mode="demo", project_root=root, vram_budget_mb=8192)
    registry = ModelRegistry(settings=settings)
    mm = MultimodalPipeline(registry=registry, output_dir=tmp_path)

    res = asyncio.run(
        mm.run(
            text_prompt="华东集群 checkout-api 发生 502 支付异常",
            enable_asr=True,
            enable_vision=True,
            enable_tts=True,
            local_variant="sft_dpo",
        )
    )
    assert res.asr is not None and len(res.asr.transcript) > 10
    assert res.vision is not None and len(res.vision.detected_signals) >= 1
    assert res.tts is not None
    wav_path = Path(res.tts.audio_path)
    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getnframes() > 0

    tel = res.gpu_telemetry
    assert tel["scheduled_peak_vram_mb"] <= 8192
    assert tel["unscheduled_concurrent_peak_vram_mb"] > 12000
    assert tel["oom_prevented"] is True
    assert tel["current_vram_mb"] == 0  # GPT-SoVITS evicted after LLM was budget-evicted!


def test_gpu_scheduler_lru_eviction_order() -> None:
    scheduler = GPUScheduler(vram_budget_mb=6000)
    scheduler.register_slot("slot_a", vram_mb=2500, loader=lambda: "a", evict_after_task=False)
    scheduler.register_slot("slot_b", vram_mb=2500, loader=lambda: "b", evict_after_task=False)
    scheduler.register_slot("slot_c", vram_mb=2500, loader=lambda: "c", evict_after_task=False)

    async def _run() -> None:
        await scheduler.run_exclusive("slot_a", lambda h: h)
        await asyncio.sleep(0.01)
        await scheduler.run_exclusive("slot_b", lambda h: h)
        # Touch slot_a again so slot_b becomes LRU
        await asyncio.sleep(0.01)
        await scheduler.run_exclusive("slot_a", lambda h: h)
        # Loading slot_c (2500) + 5000 > 6000 must evict LRU slot_b, keeping slot_a!
        await scheduler.run_exclusive("slot_c", lambda h: h)

    asyncio.run(_run())
    loaded = set(scheduler.get_telemetry()["loaded_slots"])
    assert loaded == {"slot_a", "slot_c"}
    assert scheduler.current_vram_mb == 5000


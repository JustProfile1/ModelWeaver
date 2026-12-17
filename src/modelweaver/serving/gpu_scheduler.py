"""Shared GPU Mutex Scheduler with lazy loading, budget-aware eviction, and immediate VRAM release."""

from __future__ import annotations

import asyncio
import gc
import inspect
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


def _release_cuda_cache() -> bool:
    """Release PyTorch CUDA allocator cache if torch is already imported and CUDA is active."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
            if hasattr(cuda, "ipc_collect"):
                cuda.ipc_collect()
            return True
    return False


@dataclass
class GPUEvent:
    """Audit event for GPU lock acquisition, model load, eviction, and VRAM snapshots."""

    step: int
    timestamp: float
    action: str
    slot_name: str
    vram_after_mb: int
    wait_ms: float = 0.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "timestamp": round(self.timestamp, 3),
            "action": self.action,
            "slot_name": self.slot_name,
            "vram_after_mb": self.vram_after_mb,
            "wait_ms": round(self.wait_ms, 2),
            "note": self.note,
        }


@dataclass
class ModelSlot:
    """Managed GPU model residency slot."""

    name: str
    vram_mb: int
    loader: Callable[[], Any]
    unloader: Callable[[Any], Any] | None = None
    evict_after_task: bool = False
    description: str = ""
    loaded: bool = False
    handle: Any = None
    last_used_ts: float = 0.0
    load_count: int = 0
    evict_count: int = 0
    ever_used: bool = False

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "vram_mb": self.vram_mb,
            "evict_after_task": self.evict_after_task,
            "loaded": self.loaded,
            "load_count": self.load_count,
            "evict_count": self.evict_count,
            "ever_used": self.ever_used,
            "description": self.description,
        }


class GPUScheduler:
    """Serializes heavy GPU workloads on consumer 8GB VRAM GPUs to prevent CUDA OOM.

    Key guarantees:
    1. Mutually exclusive GPU access via a shared `asyncio.Lock`.
    2. Lazy on-demand loading: models consume 0 VRAM until actually invoked.
    3. Budget-aware LRU eviction: evicts idle models before loading a new one so
       `current_vram_mb + required_vram_mb <= vram_budget_mb`.
    4. Immediate post-task VRAM release (`evict_after_task=True`) for multimodal models
       (Qwen2-VL-2B, Whisper-small, GPT-SoVITS), calling `gc.collect()` and CUDA cache clear.
    """

    def __init__(self, vram_budget_mb: int = 8192) -> None:
        if vram_budget_mb < 512:
            raise ValueError("vram_budget_mb must be at least 512 MiB")
        self.vram_budget_mb = vram_budget_mb
        self._lock = asyncio.Lock()
        self._slots: dict[str, ModelSlot] = {}
        self._events: list[GPUEvent] = []
        self._peak_vram_mb: int = 0
        self._total_acquisitions: int = 0
        self._total_evictions: int = 0
        self._total_wait_ms: float = 0.0
        self._active_slot: str | None = None

    @property
    def current_vram_mb(self) -> int:
        return sum(slot.vram_mb for slot in self._slots.values() if slot.loaded)

    @property
    def peak_vram_mb(self) -> int:
        return self._peak_vram_mb

    @property
    def unscheduled_concurrent_peak_mb(self) -> int:
        """Total VRAM if all used (or registered) GPU slots stayed resident simultaneously."""
        used_sum = sum(slot.vram_mb for slot in self._slots.values() if slot.ever_used)
        if used_sum > 0:
            return used_sum
        return sum(slot.vram_mb for slot in self._slots.values())

    def register_slot(
        self,
        name: str,
        vram_mb: int,
        loader: Callable[[], Any],
        unloader: Callable[[Any], Any] | None = None,
        evict_after_task: bool = False,
        description: str = "",
    ) -> ModelSlot:
        """Register or update a GPU-resident model slot without loading it yet."""
        if vram_mb < 0:
            raise ValueError("vram_mb cannot be negative")
        if name in self._slots:
            existing = self._slots[name]
            existing.vram_mb = vram_mb
            existing.loader = loader
            existing.unloader = unloader
            existing.evict_after_task = evict_after_task
            existing.description = description
            return existing
        slot = ModelSlot(
            name=name,
            vram_mb=vram_mb,
            loader=loader,
            unloader=unloader,
            evict_after_task=evict_after_task,
            description=description,
        )
        self._slots[name] = slot
        return slot

    def _record_event(self, action: str, slot_name: str, wait_ms: float = 0.0, note: str = "") -> None:
        vram = self.current_vram_mb
        if vram > self._peak_vram_mb:
            self._peak_vram_mb = vram
        self._events.append(
            GPUEvent(
                step=len(self._events) + 1,
                timestamp=time.time(),
                action=action,
                slot_name=slot_name,
                vram_after_mb=vram,
                wait_ms=wait_ms,
                note=note,
            )
        )

    async def _unload_slot_unlocked(self, slot: ModelSlot, reason: str) -> None:
        if not slot.loaded:
            return
        if slot.unloader is not None and slot.handle is not None:
            res = slot.unloader(slot.handle)
            if inspect.isawaitable(res):
                await res
        slot.handle = None
        slot.loaded = False
        slot.evict_count += 1
        self._total_evictions += 1
        cuda_cleared = _release_cuda_cache()
        self._record_event(
            action="evict",
            slot_name=slot.name,
            note=f"{reason}; cuda_cache_cleared={cuda_cleared}",
        )

    async def _ensure_loaded_unlocked(self, slot: ModelSlot) -> None:
        if slot.vram_mb > self.vram_budget_mb:
            raise MemoryError(
                f"Model '{slot.name}' requires {slot.vram_mb} MiB, exceeding total "
                f"GPU budget {self.vram_budget_mb} MiB."
            )
        if slot.loaded:
            slot.last_used_ts = time.time()
            slot.ever_used = True
            return

        # Evict least-recently-used loaded slots until budget accommodates the new model
        while self.current_vram_mb + slot.vram_mb > self.vram_budget_mb:
            evictable = [s for s in self._slots.values() if s.loaded and s.name != slot.name]
            if not evictable:
                raise MemoryError(
                    f"Cannot free enough VRAM for '{slot.name}' ({slot.vram_mb} MiB)."
                )
            lru_slot = min(evictable, key=lambda s: s.last_used_ts)
            await self._unload_slot_unlocked(lru_slot, reason=f"budget_evict_for:{slot.name}")

        handle = slot.loader()
        if inspect.isawaitable(handle):
            handle = await handle
        slot.handle = handle
        slot.loaded = True
        slot.ever_used = True
        slot.load_count += 1
        slot.last_used_ts = time.time()
        self._record_event(action="load", slot_name=slot.name, note=f"+{slot.vram_mb} MiB")

    async def run_exclusive(
        self,
        slot_name: str,
        task_fn: Callable[[Any], Any | Awaitable[Any]],
        evict_after: bool | None = None,
    ) -> Any:
        """Acquire GPU mutex, lazily load slot under budget, execute task, and optionally evict."""
        if slot_name not in self._slots:
            raise KeyError(f"GPU slot '{slot_name}' is not registered.")
        slot = self._slots[slot_name]

        t0 = time.perf_counter()
        async with self._lock:
            wait_ms = (time.perf_counter() - t0) * 1000.0
            self._total_acquisitions += 1
            self._total_wait_ms += wait_ms
            self._active_slot = slot_name
            self._record_event(action="acquire_lock", slot_name=slot_name, wait_ms=wait_ms)
            try:
                await self._ensure_loaded_unlocked(slot)
                result = task_fn(slot.handle)
                if inspect.isawaitable(result):
                    result = await result
                return result
            finally:
                should_evict = slot.evict_after_task if evict_after is None else evict_after
                if should_evict and slot.loaded:
                    await self._unload_slot_unlocked(slot, reason="post_task_immediate_release")
                self._active_slot = None
                self._record_event(action="release_lock", slot_name=slot_name)

    async def evict_slot(self, slot_name: str, reason: str = "manual_evict") -> bool:
        """Explicitly evict a single model slot and reclaim VRAM."""
        if slot_name not in self._slots:
            return False
        async with self._lock:
            slot = self._slots[slot_name]
            if not slot.loaded:
                return False
            await self._unload_slot_unlocked(slot, reason=reason)
            return True

    async def evict_all(self, reason: str = "evict_all") -> int:
        """Evict all currently loaded models and flush CUDA cache."""
        count = 0
        async with self._lock:
            for slot in list(self._slots.values()):
                if slot.loaded:
                    await self._unload_slot_unlocked(slot, reason=reason)
                    count += 1
        return count

    def get_telemetry(self) -> dict[str, Any]:
        """Return structured VRAM telemetry, mutex stats, and OOM prevention metrics."""
        unscheduled = self.unscheduled_concurrent_peak_mb
        scheduled = self._peak_vram_mb
        avg_wait = (
            self._total_wait_ms / self._total_acquisitions if self._total_acquisitions else 0.0
        )
        return {
            "vram_budget_mb": self.vram_budget_mb,
            "current_vram_mb": self.current_vram_mb,
            "scheduled_peak_vram_mb": scheduled,
            "unscheduled_concurrent_peak_vram_mb": unscheduled,
            "vram_saved_mb": max(0, unscheduled - scheduled),
            "oom_prevented": (unscheduled > self.vram_budget_mb) and (scheduled <= self.vram_budget_mb),
            "active_slot": self._active_slot,
            "loaded_slots": [s.name for s in self._slots.values() if s.loaded],
            "registered_slots": [s.to_status_dict() for s in self._slots.values()],
            "total_acquisitions": self._total_acquisitions,
            "total_evictions": self._total_evictions,
            "avg_mutex_wait_ms": round(avg_wait, 2),
            "timeline": [e.to_dict() for e in self._events[-60:]],
        }

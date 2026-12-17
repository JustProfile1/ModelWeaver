"""Hot-swappable model registry coordinating cloud & edge model variants with GPUScheduler."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from modelweaver.config import ModelWeaverSettings, get_settings
from modelweaver.serving.backends import (
    CloudOpenAIBackend,
    DeterministicDemoBackend,
    InferenceBackend,
    LlamaCppBackend,
    TransformersPEFTBackend,
    VLLMBackend,
)
from modelweaver.serving.gpu_scheduler import GPUScheduler


class ModelSpec(BaseModel):
    """Configuration metadata for a registered Cloud or Edge model variant."""

    variant: str
    display_name: str
    tier: Literal["edge", "cloud"]
    backend: Literal["vllm", "llama_cpp", "transformers_peft", "openai", "demo"]
    model_id: str
    quantization: str = "fp16"
    vram_mb: int = 0
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    adapter_path: str | None = None
    gguf_path: str | None = None
    base_url_env: str | None = None
    api_key_env: str | None = None
    description: str = ""


class SwitchRecord(BaseModel):
    """Audit trail entry for zero-downtime active local model hot-switching."""

    timestamp: float = Field(default_factory=time.time)
    previous_variant: str
    new_variant: str
    evicted_previous_slot: bool


class ModelRegistry:
    """Central registry of edge and cloud models supporting runtime zero-downtime hot-switching."""

    def __init__(
        self,
        settings: ModelWeaverSettings | None = None,
        gpu_scheduler: GPUScheduler | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.gpu_scheduler = gpu_scheduler or GPUScheduler(
            vram_budget_mb=self.settings.vram_budget_mb
        )
        self.config_path = config_path or self.settings.models_config_path
        self._switch_lock = asyncio.Lock()
        self._specs: dict[str, ModelSpec] = {}
        self._backends: dict[str, InferenceBackend] = {}
        self._active_local_variant: str = self.settings.active_local_variant
        self._cloud_variant: str = "cloud"
        self._switch_history: list[SwitchRecord] = []
        self._load_registry()

    def _load_registry(self) -> None:
        with self.config_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)

        default_local = raw.get("default_local_variant", "sft_dpo")
        self._cloud_variant = raw.get("default_cloud_variant", "cloud")

        for variant_name, cfg in raw.get("models", {}).items():
            spec = ModelSpec(variant=variant_name, **cfg)
            self._specs[variant_name] = spec
            self._backends[variant_name] = self._build_backend(spec)

        if self._active_local_variant not in self._specs:
            self._active_local_variant = default_local

    def _build_backend(self, spec: ModelSpec) -> InferenceBackend:
        if self.settings.mode == "demo":
            return DeterministicDemoBackend(
                variant=spec.variant,
                model_id=spec.model_id,
                gpu_scheduler=self.gpu_scheduler if spec.tier == "edge" else None,
                vram_mb=spec.vram_mb,
                input_cost_per_1m=spec.input_cost_per_1m,
                output_cost_per_1m=spec.output_cost_per_1m,
            )

        # Live serving backends
        if spec.backend == "openai":
            base_url = os.getenv(spec.base_url_env or "", self.settings.cloud_api_base)
            api_key = os.getenv(spec.api_key_env or "", self.settings.cloud_api_key)
            return CloudOpenAIBackend(
                variant=spec.variant,
                model_id=self.settings.cloud_model or spec.model_id,
                base_url=base_url,
                api_key=api_key,
                input_cost_per_1m=spec.input_cost_per_1m,
                output_cost_per_1m=spec.output_cost_per_1m,
            )
        if spec.backend == "vllm":
            base_url = os.getenv(spec.base_url_env or "", self.settings.vllm_base_url)
            return VLLMBackend(
                variant=spec.variant,
                model_id=spec.model_id,
                base_url=base_url,
                gpu_scheduler=self.gpu_scheduler,
                vram_mb=spec.vram_mb,
            )
        if spec.backend == "llama_cpp":
            base_url = os.getenv(spec.base_url_env or "", self.settings.llama_cpp_base_url)
            return LlamaCppBackend(
                variant=spec.variant,
                model_id=spec.model_id,
                base_url=base_url,
                gpu_scheduler=self.gpu_scheduler,
                vram_mb=spec.vram_mb,
            )
        return TransformersPEFTBackend(
            variant=spec.variant,
            model_id=spec.model_id,
            adapter_path=spec.adapter_path,
            gpu_scheduler=self.gpu_scheduler,
            vram_mb=spec.vram_mb,
            load_in_4bit=("nf4" in spec.quantization.lower()),
        )

    @property
    def active_local_variant(self) -> str:
        return self._active_local_variant

    def get_spec(self, variant: str) -> ModelSpec:
        if variant not in self._specs:
            raise KeyError(f"Unknown model variant '{variant}'. Registered: {sorted(self._specs)}")
        return self._specs[variant]

    def get_backend(self, variant: str) -> InferenceBackend:
        if variant not in self._backends:
            raise KeyError(f"Unknown model variant '{variant}'. Registered: {sorted(self._backends)}")
        return self._backends[variant]

    def get_active_local_backend(self) -> InferenceBackend:
        return self._backends[self._active_local_variant]

    def get_cloud_backend(self) -> InferenceBackend:
        return self._backends[self._cloud_variant]

    async def switch_active_local(
        self, new_variant: str, evict_previous: bool = True
    ) -> SwitchRecord:
        """Atomically hot-switch the active edge model variant without service restart."""
        if new_variant not in self._specs:
            raise KeyError(f"Unknown model variant '{new_variant}'.")
        spec = self._specs[new_variant]
        if spec.tier != "edge":
            raise ValueError(f"Variant '{new_variant}' is tier='{spec.tier}'; only 'edge' variants can be set active locally.")

        async with self._switch_lock:
            prev = self._active_local_variant
            evicted = False
            if evict_previous and prev != new_variant:
                evicted = await self.gpu_scheduler.evict_slot(
                    f"llm:{prev}", reason=f"hot_switch_to:{new_variant}"
                )
            self._active_local_variant = new_variant
            record = SwitchRecord(
                previous_variant=prev,
                new_variant=new_variant,
                evicted_previous_slot=evicted,
            )
            self._switch_history.append(record)
            return record

    def list_models(self) -> dict[str, Any]:
        """Return full catalog, active local variant, and hot-switch history."""
        return {
            "mode": self.settings.mode,
            "active_local_variant": self._active_local_variant,
            "cloud_variant": self._cloud_variant,
            "models": [
                {
                    **spec.model_dump(),
                    "is_active_local": (spec.variant == self._active_local_variant),
                }
                for spec in self._specs.values()
            ],
            "switch_history": [r.model_dump() for r in self._switch_history[-20:]],
        }

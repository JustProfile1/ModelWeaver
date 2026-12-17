"""Centralized Pydantic configuration for ModelWeaver."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def detect_project_root() -> Path:
    """Locate repository root dynamically without hardcoded filesystem paths."""
    current = Path(__file__).resolve()
    for candidate in [current.parent.parent.parent, Path.cwd()]:
        if (candidate / "configs" / "models.yaml").exists():
            return candidate
    return Path.cwd()


class ModelWeaverSettings(BaseSettings):
    """Application settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_prefix="MODELWEAVER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mode: Literal["demo", "live"] = Field(
        default="demo",
        description="Execution mode: 'demo' for deterministic offline/CPU runs, 'live' for real GPUs & APIs.",
    )
    log_level: str = Field(default="INFO")
    active_local_variant: str = Field(
        default="sft_dpo",
        description="Active edge model variant: base | sft | sft_dpo | gguf_q4 | qwen1_5b_sft_dpo",
    )
    vram_budget_mb: int = Field(
        default=8192,
        ge=1024,
        description="Consumer GPU VRAM ceiling in MiB (default 8GB = 8192 MiB).",
    )

    # Cloud planner / verifier / judge endpoints (OpenAI-compatible)
    cloud_api_base: str = Field(default="https://api.openai.com/v1")
    cloud_api_key: str = Field(default="")
    cloud_model: str = Field(default="gpt-4o-mini")

    # Local serving endpoints
    vllm_base_url: str = Field(default="http://localhost:8001/v1")
    llama_cpp_base_url: str = Field(default="http://localhost:8080/v1")

    # Multimodal model & sidecar settings
    gpt_sovits_url: str = Field(default="http://localhost:9880")
    qwen_vl_model: str = Field(default="Qwen/Qwen2-VL-2B-Instruct")
    whisper_model: str = Field(default="openai/whisper-small")

    # Server bind
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    # Paths (resolved dynamically from project root)
    project_root: Path = Field(default_factory=detect_project_root)

    @property
    def models_config_path(self) -> Path:
        return self.project_root / "configs" / "models.yaml"

    @property
    def llamafactory_config_dir(self) -> Path:
        return self.project_root / "configs" / "llamafactory"

    @property
    def sample_data_dir(self) -> Path:
        return self.project_root / "data" / "samples"

    @property
    def outputs_dir(self) -> Path:
        return self.project_root / "outputs"

    @property
    def web_dir(self) -> Path:
        return self.project_root / "web"


@lru_cache(maxsize=1)
def get_settings() -> ModelWeaverSettings:
    """Return cached singleton settings instance."""
    return ModelWeaverSettings()

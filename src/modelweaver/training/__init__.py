"""Lightweight SFT + DPO training, 8GB VRAM estimation, GGUF export, and curve plotting."""

from modelweaver.training.export_gguf import GGUFExportPlan, GGUFExporter, GGUFQuantType
from modelweaver.training.sft_dpo_runner import SFTDPORunner, TrainingPlan, TrainingRunLog
from modelweaver.training.visualizer import render_training_curves_html
from modelweaver.training.vram_estimator import (
    MODEL_ARCH_PRESETS,
    ModelArchSpec,
    VRAMBreakdown,
    compare_training_methods,
    estimate_training_vram,
)

__all__ = [
    "MODEL_ARCH_PRESETS",
    "ModelArchSpec",
    "VRAMBreakdown",
    "estimate_training_vram",
    "compare_training_methods",
    "SFTDPORunner",
    "TrainingPlan",
    "TrainingRunLog",
    "GGUFExporter",
    "GGUFExportPlan",
    "GGUFQuantType",
    "render_training_curves_html",
]

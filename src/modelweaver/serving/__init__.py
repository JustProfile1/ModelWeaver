"""Low-VRAM GPU mutex scheduler, multi-backend serving, and hot-swappable model registry."""

from modelweaver.serving.backends import (
    CloudOpenAIBackend,
    DeterministicDemoBackend,
    GenerationRequest,
    GenerationResponse,
    InferenceBackend,
    LlamaCppBackend,
    TransformersPEFTBackend,
    VLLMBackend,
)
from modelweaver.serving.gpu_scheduler import GPUEvent, GPUScheduler, ModelSlot
from modelweaver.serving.registry import ModelRegistry, ModelSpec

__all__ = [
    "GPUEvent",
    "GPUScheduler",
    "ModelSlot",
    "GenerationRequest",
    "GenerationResponse",
    "InferenceBackend",
    "CloudOpenAIBackend",
    "VLLMBackend",
    "LlamaCppBackend",
    "TransformersPEFTBackend",
    "DeterministicDemoBackend",
    "ModelSpec",
    "ModelRegistry",
]

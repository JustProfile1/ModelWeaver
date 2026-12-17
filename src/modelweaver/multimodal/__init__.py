"""Low-VRAM multimodal adapters (Qwen2-VL-2B, Whisper-small, GPT-SoVITS) managed by GPUScheduler."""

from modelweaver.multimodal.asr import ASRResult, WhisperASRAdapter
from modelweaver.multimodal.pipeline import MultimodalPipeline, MultimodalWorkflowResult
from modelweaver.multimodal.tts import GPTSoVITSAdapter, TTSResult
from modelweaver.multimodal.vision import Qwen2VLAdapter, VisionResult

__all__ = [
    "VisionResult",
    "Qwen2VLAdapter",
    "ASRResult",
    "WhisperASRAdapter",
    "TTSResult",
    "GPTSoVITSAdapter",
    "MultimodalWorkflowResult",
    "MultimodalPipeline",
]

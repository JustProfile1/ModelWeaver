"""LoRA adapter merger and llama.cpp GGUF (Q4_K_M / Q5_K_M / Q8_0) quantization exporter."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

GGUFQuantType = Literal["Q4_0", "Q4_K_M", "Q5_K_M", "Q8_0"]

# Empirical average bits-per-weight for llama.cpp GGUF quantization schemes
BITS_PER_WEIGHT: dict[GGUFQuantType, float] = {
    "Q4_0": 4.50,
    "Q4_K_M": 4.85,
    "Q5_K_M": 5.65,
    "Q8_0": 8.50,
}


@dataclass
class GGUFExportPlan:
    """Execution plan and size/VRAM projections for LoRA merge + GGUF quantization."""

    base_model: str
    adapter_path: str
    merged_dir: str
    f16_gguf_path: str
    quantized_gguf_path: str
    quant_type: GGUFQuantType
    estimated_file_size_mb: float
    estimated_inference_vram_mb: float
    fits_8gb_gpu: bool
    convert_cmd: list[str]
    quantize_cmd: list[str]
    llama_quantize_available: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model": self.base_model,
            "adapter_path": self.adapter_path,
            "merged_dir": self.merged_dir,
            "f16_gguf_path": self.f16_gguf_path,
            "quantized_gguf_path": self.quantized_gguf_path,
            "quant_type": self.quant_type,
            "estimated_file_size_mb": round(self.estimated_file_size_mb, 1),
            "estimated_inference_vram_mb": round(self.estimated_inference_vram_mb, 1),
            "fits_8gb_gpu": self.fits_8gb_gpu,
            "convert_cmd": self.convert_cmd,
            "quantize_cmd": self.quantize_cmd,
            "llama_quantize_available": self.llama_quantize_available,
        }


class GGUFExporter:
    """Merges PEFT LoRA weights and converts HuggingFace checkpoints to quantized GGUF."""

    def __init__(self, llama_cpp_dir: Path | None = None) -> None:
        self.llama_cpp_dir = llama_cpp_dir

    @staticmethod
    def estimate_gguf_footprint(
        params_billion: float = 7.62,
        quant_type: GGUFQuantType = "Q4_K_M",
        ctx_len: int = 4096,
    ) -> tuple[float, float]:
        """Return (estimated_file_size_mb, estimated_inference_vram_mb)."""
        bpw = BITS_PER_WEIGHT[quant_type]
        file_bytes = params_billion * 1e9 * (bpw / 8.0)
        file_mb = file_bytes / (1024.0 * 1024.0)
        # KV cache (GQA 4 KV heads for Qwen2.5-7B at FP16) + CUDA runtime compute buffer
        kv_cache_mb = (ctx_len / 4096.0) * 260.0 * (params_billion / 7.62)
        runtime_mb = 320.0
        return file_mb, file_mb + kv_cache_mb + runtime_mb

    def build_export_plan(
        self,
        base_model: str,
        adapter_path: Path,
        output_dir: Path,
        quant_type: GGUFQuantType = "Q4_K_M",
        params_billion: float = 7.62,
    ) -> GGUFExportPlan:
        """Create a deterministic merge -> convert -> quantize plan."""
        slug = base_model.split("/")[-1].lower().replace(" ", "-")
        merged_dir = output_dir / f"{slug}-merged"
        f16_path = output_dir / f"{slug}-f16.gguf"
        quant_path = output_dir / f"{slug}-{quant_type.lower()}.gguf"

        convert_script = (
            str(self.llama_cpp_dir / "convert_hf_to_gguf.py")
            if self.llama_cpp_dir
            else "convert_hf_to_gguf.py"
        )
        quantize_bin = (
            str(self.llama_cpp_dir / "build" / "bin" / "llama-quantize")
            if self.llama_cpp_dir
            else "llama-quantize"
        )
        quantize_available = shutil.which("llama-quantize") is not None or (
            Path(quantize_bin).exists()
        )

        file_mb, vram_mb = self.estimate_gguf_footprint(
            params_billion=params_billion, quant_type=quant_type
        )
        return GGUFExportPlan(
            base_model=base_model,
            adapter_path=str(adapter_path),
            merged_dir=str(merged_dir),
            f16_gguf_path=str(f16_path),
            quantized_gguf_path=str(quant_path),
            quant_type=quant_type,
            estimated_file_size_mb=file_mb,
            estimated_inference_vram_mb=vram_mb,
            fits_8gb_gpu=(vram_mb <= 8192.0),
            convert_cmd=["python", convert_script, str(merged_dir), "--outfile", str(f16_path), "--outtype", "f16"],
            quantize_cmd=[quantize_bin, str(f16_path), str(quant_path), quant_type],
            llama_quantize_available=quantize_available,
        )

    @staticmethod
    def merge_lora_adapter(base_model: str, adapter_path: Path, merged_output_dir: Path) -> Path:
        """Merge PEFT LoRA adapter into base HuggingFace weights and save standalone checkpoint."""
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        merged_output_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map="cpu",
            trust_remote_code=True,
        )
        peft_model = PeftModel.from_pretrained(model, str(adapter_path))
        merged_model = peft_model.merge_and_unload()
        merged_model.save_pretrained(str(merged_output_dir), safe_serialization=True)
        tokenizer.save_pretrained(str(merged_output_dir))
        return merged_output_dir

    def export(
        self,
        base_model: str,
        adapter_path: Path,
        output_dir: Path,
        quant_type: GGUFQuantType = "Q4_K_M",
        params_billion: float = 7.62,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Run or dry-run the full LoRA merge + GGUF quantization pipeline."""
        plan = self.build_export_plan(
            base_model=base_model,
            adapter_path=adapter_path,
            output_dir=output_dir,
            quant_type=quant_type,
            params_billion=params_billion,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = output_dir / "gguf_export_manifest.json"

        if dry_run:
            payload = {"status": "dry_run_ready", "plan": plan.to_dict()}
            manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            return payload

        if not adapter_path.exists():
            raise FileNotFoundError(f"Adapter path not found: {adapter_path}")
        if not plan.llama_quantize_available:
            raise RuntimeError("llama-quantize binary not found. Build llama.cpp or pass llama_cpp_dir.")

        self.merge_lora_adapter(base_model, adapter_path, Path(plan.merged_dir))
        subprocess.run(plan.convert_cmd, check=True)
        subprocess.run(plan.quantize_cmd, check=True)

        quant_file = Path(plan.quantized_gguf_path)
        sha256 = hashlib.sha256(quant_file.read_bytes()).hexdigest()
        payload = {
            "status": "exported",
            "plan": plan.to_dict(),
            "sha256": sha256,
            "actual_size_mb": round(quant_file.stat().st_size / (1024 * 1024), 2),
        }
        manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

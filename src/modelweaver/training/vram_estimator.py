"""Accurate GPU VRAM budget estimator for FP16, LoRA, and 4-bit NF4 QLoRA training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

TrainingMethod = Literal["full_fp16", "lora_bf16", "qlora_nf4"]
TrainingStage = Literal["sft", "dpo"]
OptimizerType = Literal["adamw_torch", "paged_adamw_8bit"]


@dataclass(frozen=True)
class ModelArchSpec:
    """Transformer architecture parameters needed for memory modeling."""

    name: str
    params_billion: float
    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    vocab_size: int


MODEL_ARCH_PRESETS: dict[str, ModelArchSpec] = {
    "Qwen2.5-7B-Instruct": ModelArchSpec(
        name="Qwen2.5-7B-Instruct",
        params_billion=7.62,
        num_layers=28,
        hidden_size=3584,
        num_heads=28,
        num_kv_heads=4,
        intermediate_size=18944,
        vocab_size=152064,
    ),
    "Qwen2.5-1.5B-Instruct": ModelArchSpec(
        name="Qwen2.5-1.5B-Instruct",
        params_billion=1.54,
        num_layers=28,
        hidden_size=1536,
        num_heads=12,
        num_kv_heads=2,
        intermediate_size=8960,
        vocab_size=151936,
    ),
    "Qwen2.5-3B-Instruct": ModelArchSpec(
        name="Qwen2.5-3B-Instruct",
        params_billion=3.09,
        num_layers=36,
        hidden_size=2048,
        num_heads=16,
        num_kv_heads=2,
        intermediate_size=11008,
        vocab_size=151936,
    ),
}


@dataclass
class VRAMBreakdown:
    """Detailed GPU VRAM footprint breakdown in MiB."""

    model_name: str
    method: TrainingMethod
    stage: TrainingStage
    vram_budget_mb: int
    total_params_m: float
    trainable_params_m: float
    trainable_ratio_pct: float
    base_weights_mb: float
    lora_weights_mb: float
    gradients_mb: float
    optimizer_states_mb: float
    activations_mb: float
    cuda_overhead_mb: float
    total_estimated_mb: float
    fits_budget: bool
    headroom_mb: float
    recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "method": self.method,
            "stage": self.stage,
            "vram_budget_mb": self.vram_budget_mb,
            "total_params_m": round(self.total_params_m, 2),
            "trainable_params_m": round(self.trainable_params_m, 2),
            "trainable_ratio_pct": round(self.trainable_ratio_pct, 3),
            "base_weights_mb": round(self.base_weights_mb, 1),
            "lora_weights_mb": round(self.lora_weights_mb, 1),
            "gradients_mb": round(self.gradients_mb, 1),
            "optimizer_states_mb": round(self.optimizer_states_mb, 1),
            "activations_mb": round(self.activations_mb, 1),
            "cuda_overhead_mb": round(self.cuda_overhead_mb, 1),
            "total_estimated_mb": round(self.total_estimated_mb, 1),
            "total_estimated_gb": round(self.total_estimated_mb / 1024.0, 2),
            "fits_budget": self.fits_budget,
            "headroom_mb": round(self.headroom_mb, 1),
            "recommendations": list(self.recommendations),
        }


def _compute_lora_params(spec: ModelArchSpec, lora_rank: int, target_all: bool = True) -> int:
    """Compute exact LoRA adapter parameter count across Attention (+ MLP) projections."""
    head_dim = spec.hidden_size // spec.num_heads
    kv_dim = spec.num_kv_heads * head_dim

    # Attention projections: q_proj (H->H), k_proj (H->KV), v_proj (H->KV), o_proj (H->H)
    attn_per_layer = (
        lora_rank * (spec.hidden_size + spec.hidden_size)
        + lora_rank * (spec.hidden_size + kv_dim)
        + lora_rank * (spec.hidden_size + kv_dim)
        + lora_rank * (spec.hidden_size + spec.hidden_size)
    )
    mlp_per_layer = 0
    if target_all:
        # SwiGLU MLP projections: gate_proj (H->I), up_proj (H->I), down_proj (I->H)
        mlp_per_layer = 3 * lora_rank * (spec.hidden_size + spec.intermediate_size)

    return spec.num_layers * (attn_per_layer + mlp_per_layer)


def estimate_training_vram(
    model_name: str = "Qwen2.5-7B-Instruct",
    method: TrainingMethod = "qlora_nf4",
    stage: TrainingStage = "sft",
    batch_size: int = 1,
    seq_len: int = 1024,
    lora_rank: int = 16,
    lora_target_all: bool = True,
    gradient_checkpointing: bool = True,
    optimizer: OptimizerType = "paged_adamw_8bit",
    vram_budget_mb: int = 8192,
) -> VRAMBreakdown:
    """Estimate peak GPU VRAM usage for SFT or DPO training."""
    if model_name not in MODEL_ARCH_PRESETS:
        raise ValueError(
            f"Unknown model preset '{model_name}'. Available: {sorted(MODEL_ARCH_PRESETS)}"
        )

    spec = MODEL_ARCH_PRESETS[model_name]
    total_params = int(spec.params_billion * 1_000_000_000)
    mb_div = 1024.0 * 1024.0

    # 1. Base weights memory
    if method == "qlora_nf4":
        # Embedding & lm_head remain BF16 (~2 * vocab * hidden), transformer linear blocks are 4-bit NF4 (~0.55 B/param incl. double quant)
        embed_params = spec.vocab_size * spec.hidden_size
        quant_params = max(0, total_params - embed_params)
        base_weights_mb = (quant_params * 0.55 + embed_params * 2.0) / mb_div
    else:
        # BF16/FP16 base weights (2 bytes/param)
        base_weights_mb = (total_params * 2.0) / mb_div

    # 2. Trainable parameters & LoRA adapters
    if method == "full_fp16":
        trainable_params = total_params
        lora_weights_mb = 0.0
    else:
        trainable_params = _compute_lora_params(spec, lora_rank=lora_rank, target_all=lora_target_all)
        # LoRA weights kept in BF16/FP32 (~2 bytes active + small overhead)
        lora_weights_mb = (trainable_params * 2.0) / mb_div

    # 3. Gradients memory (BF16/FP16 = 2 bytes per trainable parameter)
    gradients_mb = (trainable_params * 2.0) / mb_div

    # 4. Optimizer states memory
    if optimizer == "paged_adamw_8bit":
        # 8-bit AdamW stores 1B first moment + 1B second moment + quantization scales
        opt_bytes_per_param = 2.2
    else:
        # Standard FP32 AdamW stores 4B m + 4B v (+ 4B FP32 master copy in full FT mixed precision)
        opt_bytes_per_param = 12.0 if method == "full_fp16" else 8.0
    optimizer_states_mb = (trainable_params * opt_bytes_per_param) / mb_div

    # 5. Activations memory (batch_size * seq_len * hidden * layers)
    # Without gradient checkpointing: ~10 * bs * seq * hidden * layers bytes (BF16)
    # With gradient checkpointing: only layer boundaries + current layer working set (~1.6 * layers factor)
    # DPO processes chosen & rejected pairs together (approx 1.75x activation window; implicit PEFT ref avoids 2nd model copy)
    raw_act_bytes = batch_size * seq_len * spec.hidden_size * spec.num_layers * 10.0
    if gradient_checkpointing:
        raw_act_bytes *= 0.16
    # Logit tensor for cross-entropy loss: bs * seq_len * vocab_size * 2 bytes (chunked in modern trainers ~0.5x)
    logit_bytes = batch_size * seq_len * spec.vocab_size * 2.0 * 0.5
    stage_multiplier = 1.75 if stage == "dpo" else 1.0
    activations_mb = ((raw_act_bytes + logit_bytes) * stage_multiplier) / mb_div

    # Full FT DPO requires an explicit frozen reference model copy!
    if stage == "dpo" and method == "full_fp16":
        base_weights_mb *= 2.0

    # 6. CUDA runtime context, cuBLAS workspace, & allocator fragmentation overhead
    cuda_overhead_mb = 520.0

    total_estimated_mb = (
        base_weights_mb
        + lora_weights_mb
        + gradients_mb
        + optimizer_states_mb
        + activations_mb
        + cuda_overhead_mb
    )
    headroom_mb = vram_budget_mb - total_estimated_mb
    fits = total_estimated_mb <= vram_budget_mb

    recommendations: list[str] = []
    if not fits:
        if method != "qlora_nf4":
            recommendations.append(
                "Switch to 4-bit NF4 QLoRA (method='qlora_nf4') to cut base weight VRAM by ~70%."
            )
        if not gradient_checkpointing:
            recommendations.append("Enable gradient_checkpointing=True to reduce activation memory ~6x.")
        if optimizer != "paged_adamw_8bit":
            recommendations.append("Use optimizer='paged_adamw_8bit' to offload optimizer spikes.")
        if batch_size > 1:
            recommendations.append(
                "Reduce per_device_train_batch_size to 1 and increase gradient_accumulation_steps."
            )
        if seq_len > 1024:
            recommendations.append("Lower cutoff_len / seq_len to 1024 tokens for 8GB GPUs.")
    else:
        recommendations.append(
            f"Configuration fits within {vram_budget_mb} MiB budget with {headroom_mb:.0f} MiB safety headroom."
        )
        if stage == "dpo" and method != "full_fp16":
            recommendations.append(
                "Uses implicit PEFT reference (disable_adapter) so no second base model copy is allocated."
            )

    return VRAMBreakdown(
        model_name=model_name,
        method=method,
        stage=stage,
        vram_budget_mb=vram_budget_mb,
        total_params_m=total_params / 1e6,
        trainable_params_m=trainable_params / 1e6,
        trainable_ratio_pct=(trainable_params / total_params) * 100.0,
        base_weights_mb=base_weights_mb,
        lora_weights_mb=lora_weights_mb,
        gradients_mb=gradients_mb,
        optimizer_states_mb=optimizer_states_mb,
        activations_mb=activations_mb,
        cuda_overhead_mb=cuda_overhead_mb,
        total_estimated_mb=total_estimated_mb,
        fits_budget=fits,
        headroom_mb=headroom_mb,
        recommendations=recommendations,
    )


def compare_training_methods(
    model_name: str = "Qwen2.5-7B-Instruct",
    stage: TrainingStage = "sft",
    batch_size: int = 1,
    seq_len: int = 1024,
    vram_budget_mb: int = 8192,
) -> list[VRAMBreakdown]:
    """Compare Full FP16 vs LoRA BF16 vs 4-bit NF4 QLoRA on the same GPU VRAM budget."""
    return [
        estimate_training_vram(
            model_name=model_name,
            method="full_fp16",
            stage=stage,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=True,
            optimizer="adamw_torch",
            vram_budget_mb=vram_budget_mb,
        ),
        estimate_training_vram(
            model_name=model_name,
            method="lora_bf16",
            stage=stage,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=True,
            optimizer="adamw_torch",
            vram_budget_mb=vram_budget_mb,
        ),
        estimate_training_vram(
            model_name=model_name,
            method="qlora_nf4",
            stage=stage,
            batch_size=batch_size,
            seq_len=seq_len,
            gradient_checkpointing=True,
            optimizer="paged_adamw_8bit",
            vram_budget_mb=vram_budget_mb,
        ),
    ]

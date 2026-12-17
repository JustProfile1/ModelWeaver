"""Two-stage SFT + DPO training runner supporting LLaMA-Factory CLI and standalone PEFT/TRL."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from modelweaver.training.vram_estimator import VRAMBreakdown, estimate_training_vram


@dataclass
class TrainingPlan:
    """Validated training execution plan with VRAM preflight check."""

    stage: str
    config_path: str
    model_name_or_path: str
    output_dir: str
    llamafactory_cmd: list[str]
    llamafactory_installed: bool
    vram_estimate: VRAMBreakdown
    hyperparameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "config_path": self.config_path,
            "model_name_or_path": self.model_name_or_path,
            "output_dir": self.output_dir,
            "llamafactory_cmd": self.llamafactory_cmd,
            "llamafactory_installed": self.llamafactory_installed,
            "vram_estimate": self.vram_estimate.to_dict(),
            "hyperparameters": dict(self.hyperparameters),
        }


@dataclass
class TrainingRunLog:
    """Structured training telemetry compatible with HuggingFace trainer_state.json."""

    run_name: str
    model_name: str
    sft_steps: list[int]
    sft_train_loss: list[float]
    sft_eval_loss: list[float]
    sft_learning_rate: list[float]
    dpo_steps: list[int]
    dpo_loss: list[float]
    dpo_rewards_chosen: list[float]
    dpo_rewards_rejected: list[float]
    dpo_reward_margin: list[float]
    dpo_reward_accuracy: list[float]
    vram_peak_mb: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_name": self.run_name,
            "model_name": self.model_name,
            "sft": {
                "steps": self.sft_steps,
                "train_loss": self.sft_train_loss,
                "eval_loss": self.sft_eval_loss,
                "learning_rate": self.sft_learning_rate,
            },
            "dpo": {
                "steps": self.dpo_steps,
                "loss": self.dpo_loss,
                "rewards_chosen": self.dpo_rewards_chosen,
                "rewards_rejected": self.dpo_rewards_rejected,
                "reward_margin": self.dpo_reward_margin,
                "reward_accuracy": self.dpo_reward_accuracy,
            },
            "vram_peak_mb": self.vram_peak_mb,
        }


def _resolve_preset_name(model_id: str) -> str:
    lower = model_id.lower()
    if "1.5b" in lower:
        return "Qwen2.5-1.5B-Instruct"
    if "3b" in lower:
        return "Qwen2.5-3B-Instruct"
    return "Qwen2.5-7B-Instruct"


class SFTDPORunner:
    """Orchestrates two-stage SFT + DPO alignment via LLaMA-Factory or standalone PEFT/TRL."""

    def __init__(self, vram_budget_mb: int = 8192) -> None:
        self.vram_budget_mb = vram_budget_mb

    def build_plan_from_yaml(self, yaml_path: Path) -> TrainingPlan:
        """Load a LLaMA-Factory YAML config, run VRAM preflight, and construct execution plan."""
        with yaml_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        stage = str(cfg.get("stage", "sft"))
        model_id = str(cfg["model_name_or_path"])
        quant_bit = cfg.get("quantization_bit")
        method = "qlora_nf4" if quant_bit == 4 else (
            "lora_bf16" if cfg.get("finetuning_type") == "lora" else "full_fp16"
        )
        optimizer = (
            "paged_adamw_8bit"
            if str(cfg.get("optim", "")).startswith("paged")
            else "adamw_torch"
        )

        vram_est = estimate_training_vram(
            model_name=_resolve_preset_name(model_id),
            method=method,  # type: ignore[arg-type]
            stage="dpo" if stage == "dpo" else "sft",
            batch_size=int(cfg.get("per_device_train_batch_size", 1)),
            seq_len=int(cfg.get("cutoff_len", 1024)),
            lora_rank=int(cfg.get("lora_rank", 16)),
            lora_target_all=(cfg.get("lora_target", "all") == "all"),
            gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
            optimizer=optimizer,  # type: ignore[arg-type]
            vram_budget_mb=self.vram_budget_mb,
        )

        cmd = ["llamafactory-cli", "train", str(yaml_path)]
        return TrainingPlan(
            stage=stage,
            config_path=str(yaml_path),
            model_name_or_path=model_id,
            output_dir=str(cfg.get("output_dir", "checkpoints/unnamed")),
            llamafactory_cmd=cmd,
            llamafactory_installed=shutil.which("llamafactory-cli") is not None,
            vram_estimate=vram_est,
            hyperparameters={
                "finetuning_type": cfg.get("finetuning_type"),
                "quantization_bit": quant_bit,
                "lora_rank": cfg.get("lora_rank"),
                "lora_alpha": cfg.get("lora_alpha"),
                "lora_target": cfg.get("lora_target"),
                "learning_rate": cfg.get("learning_rate"),
                "lr_scheduler_type": cfg.get("lr_scheduler_type"),
                "per_device_train_batch_size": cfg.get("per_device_train_batch_size"),
                "gradient_accumulation_steps": cfg.get("gradient_accumulation_steps"),
                "num_train_epochs": cfg.get("num_train_epochs"),
                "pref_beta": cfg.get("pref_beta"),
            },
        )

    def run_llamafactory(self, yaml_path: Path, dry_run: bool = True) -> dict[str, Any]:
        """Run (or dry-run validate) LLaMA-Factory CLI with VRAM preflight safety guard."""
        plan = self.build_plan_from_yaml(yaml_path)
        if not plan.vram_estimate.fits_budget:
            raise MemoryError(
                f"Training config {yaml_path.name} estimated at "
                f"{plan.vram_estimate.total_estimated_mb:.0f} MiB exceeds "
                f"{self.vram_budget_mb} MiB VRAM budget."
            )

        if dry_run:
            return {
                "status": "dry_run_validated",
                "plan": plan.to_dict(),
            }

        if not plan.llamafactory_installed:
            raise RuntimeError(
                "llamafactory-cli is not installed in PATH. Install `llamafactory` or use run_standalone_peft_sft()."
            )

        proc = subprocess.run(plan.llamafactory_cmd, check=True, capture_output=True, text=True)
        return {
            "status": "completed",
            "returncode": proc.returncode,
            "plan": plan.to_dict(),
        }

    def run_standalone_peft_sft(
        self,
        model_name_or_path: str,
        train_json_path: Path,
        output_dir: Path,
        load_in_4bit: bool = True,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        learning_rate: float = 1.5e-4,
        max_steps: int = 50,
    ) -> dict[str, Any]:
        """Standalone Transformers + PEFT + BitsAndBytes + TRL SFTTrainer execution."""
        import torch
        from datasets import Dataset
        from peft import LoraConfig, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import SFTConfig, SFTTrainer

        with train_json_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)

        formatted = [
            {
                "text": (
                    f"<|im_start|>system\n{item.get('system', '')}<|im_end|>\n"
                    f"<|im_start|>user\n{item['instruction']}\n{item.get('input', '')}<|im_end|>\n"
                    f"<|im_start|>assistant\n{item['output']}<|im_end|>"
                )
            }
            for item in raw
        ]
        dataset = Dataset.from_list(formatted)

        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        quant_config = None
        if load_in_4bit and torch.cuda.is_available():
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            quantization_config=quant_config,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        if quant_config is not None:
            model = prepare_model_for_kbit_training(model)

        peft_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )

        sft_args = SFTConfig(
            output_dir=str(output_dir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            max_steps=max_steps,
            logging_steps=10,
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            optim="paged_adamw_8bit" if quant_config is not None else "adamw_torch",
            report_to="none",
        )

        trainer = SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
        train_result = trainer.train()
        trainer.save_model(str(output_dir))
        return {
            "status": "completed",
            "output_dir": str(output_dir),
            "global_step": train_result.global_step,
            "training_loss": train_result.training_loss,
        }

    def run_standalone_peft_dpo(
        self,
        model_name_or_path: str,
        sft_adapter_dir: Path,
        dpo_json_path: Path,
        output_dir: Path,
        beta: float = 0.1,
        learning_rate: float = 5e-6,
        max_steps: int = 40,
    ) -> dict[str, Any]:
        """Standalone Stage-2 TRL DPOTrainer starting from Stage-1 SFT LoRA checkpoint."""
        import torch
        from datasets import Dataset
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from trl import DPOConfig, DPOTrainer

        with dpo_json_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)

        dataset = Dataset.from_list(
            [
                {
                    "prompt": item["conversations"][0]["value"],
                    "chosen": item["chosen"]["value"],
                    "rejected": item["rejected"]["value"],
                }
                for item in raw
            ]
        )

        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        quant_config = None
        if torch.cuda.is_available():
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            quantization_config=quant_config,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, str(sft_adapter_dir), is_trainable=True)

        dpo_args = DPOConfig(
            output_dir=str(output_dir),
            beta=beta,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            max_steps=max_steps,
            logging_steps=10,
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            gradient_checkpointing=True,
            report_to="none",
        )

        # ref_model=None uses PEFT implicit reference (adapter disabled) to keep VRAM <= 8GB
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=dpo_args,
            train_dataset=dataset,
            processing_class=tokenizer,
        )
        train_result = trainer.train()
        trainer.save_model(str(output_dir))
        return {
            "status": "completed",
            "output_dir": str(output_dir),
            "global_step": train_result.global_step,
            "training_loss": train_result.training_loss,
        }

    @staticmethod
    def build_reference_training_log(
        model_name: str = "Qwen2.5-7B-Instruct",
        sft_total_steps: int = 300,
        dpo_total_steps: int = 120,
    ) -> TrainingRunLog:
        """Build a realistic reference two-stage SFT + DPO log curve for visualization & CI tests."""
        sft_steps = list(range(10, sft_total_steps + 1, 10))
        sft_train_loss: list[float] = []
        sft_eval_loss: list[float] = []
        sft_lr: list[float] = []

        warmup = int(sft_total_steps * 0.05)
        peak_lr = 1.5e-4
        for step in sft_steps:
            progress = step / sft_total_steps
            # Exponential decay + slight deterministic ripple
            t_loss = 1.85 * math.exp(-3.1 * progress) + 0.34 + 0.02 * math.sin(step * 0.25)
            e_loss = 1.92 * math.exp(-2.85 * progress) + 0.41 + 0.015 * math.cos(step * 0.2)
            if step <= warmup:
                lr = peak_lr * (step / max(1, warmup))
            else:
                decay_p = (step - warmup) / max(1, sft_total_steps - warmup)
                lr = peak_lr * 0.5 * (1.0 + math.cos(math.pi * decay_p))
            sft_train_loss.append(round(t_loss, 4))
            sft_eval_loss.append(round(e_loss, 4))
            sft_lr.append(round(lr, 7))

        dpo_steps = list(range(10, dpo_total_steps + 1, 10))
        dpo_loss: list[float] = []
        r_chosen: list[float] = []
        r_rejected: list[float] = []
        r_margin: list[float] = []
        r_acc: list[float] = []
        for step in dpo_steps:
            p = step / dpo_total_steps
            loss = 0.69 * math.exp(-1.7 * p) + 0.16 + 0.01 * math.sin(step * 0.3)
            chosen_r = 0.15 + 1.45 * (1.0 - math.exp(-2.6 * p))
            rejected_r = -0.10 - 1.35 * (1.0 - math.exp(-2.3 * p))
            margin = chosen_r - rejected_r
            acc = min(0.96, 0.56 + 0.39 * (1.0 - math.exp(-3.0 * p)))
            dpo_loss.append(round(loss, 4))
            r_chosen.append(round(chosen_r, 4))
            r_rejected.append(round(rejected_r, 4))
            r_margin.append(round(margin, 4))
            r_acc.append(round(acc, 4))

        est = estimate_training_vram(model_name=model_name, method="qlora_nf4", stage="dpo")
        return TrainingRunLog(
            run_name=f"{model_name}-qlora-sft-dpo",
            model_name=model_name,
            sft_steps=sft_steps,
            sft_train_loss=sft_train_loss,
            sft_eval_loss=sft_eval_loss,
            sft_learning_rate=sft_lr,
            dpo_steps=dpo_steps,
            dpo_loss=dpo_loss,
            dpo_rewards_chosen=r_chosen,
            dpo_rewards_rejected=r_rejected,
            dpo_reward_margin=r_margin,
            dpo_reward_accuracy=r_acc,
            vram_peak_mb=round(est.total_estimated_mb, 1),
        )

    @staticmethod
    def parse_trainer_state(trainer_state_path: Path) -> dict[str, list[float]]:
        """Parse HuggingFace / LLaMA-Factory `trainer_state.json` log_history."""
        with trainer_state_path.open("r", encoding="utf-8") as fh:
            state = json.load(fh)
        steps: list[float] = []
        losses: list[float] = []
        lrs: list[float] = []
        for entry in state.get("log_history", []):
            if "loss" in entry:
                steps.append(float(entry.get("step", len(steps) + 1)))
                losses.append(float(entry["loss"]))
                lrs.append(float(entry.get("learning_rate", 0.0)))
        return {"steps": steps, "loss": losses, "learning_rate": lrs}

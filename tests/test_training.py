"""Tests for Subsystem 2: 8GB VRAM estimation, LLaMA-Factory SFT+DPO plans, GGUF export, and curve plots."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modelweaver.config import detect_project_root
from modelweaver.training.export_gguf import GGUFExporter
from modelweaver.training.sft_dpo_runner import SFTDPORunner
from modelweaver.training.visualizer import render_training_curves_html
from modelweaver.training.vram_estimator import compare_training_methods, estimate_training_vram


def test_vram_estimator_7b_qlora_fits_8gb_while_fp16_ooms() -> None:
    results = {
        r.method: r
        for r in compare_training_methods(
            model_name="Qwen2.5-7B-Instruct", stage="sft", batch_size=1, seq_len=1024, vram_budget_mb=8192
        )
    }
    assert not results["full_fp16"].fits_budget
    assert not results["lora_bf16"].fits_budget
    assert results["qlora_nf4"].fits_budget
    assert results["qlora_nf4"].total_estimated_mb < 8192
    assert results["qlora_nf4"].trainable_ratio_pct < 1.0


def test_vram_estimator_7b_dpo_and_1_5b_lora_fit_8gb() -> None:
    dpo_7b = estimate_training_vram(
        model_name="Qwen2.5-7B-Instruct",
        method="qlora_nf4",
        stage="dpo",
        batch_size=1,
        seq_len=1024,
        gradient_checkpointing=True,
        optimizer="paged_adamw_8bit",
        vram_budget_mb=8192,
    )
    assert dpo_7b.fits_budget
    assert dpo_7b.total_estimated_mb < 8192

    lora_1_5b = estimate_training_vram(
        model_name="Qwen2.5-1.5B-Instruct",
        method="lora_bf16",
        stage="sft",
        batch_size=2,
        seq_len=1536,
        gradient_checkpointing=True,
        optimizer="adamw_torch",
        vram_budget_mb=8192,
    )
    assert lora_1_5b.fits_budget


def test_all_llamafactory_yaml_configs_pass_8gb_preflight() -> None:
    root = detect_project_root()
    cfg_dir = root / "configs" / "llamafactory"
    runner = SFTDPORunner(vram_budget_mb=8192)

    yaml_files = [
        "qwen2_5_7b_qlora_sft.yaml",
        "qwen2_5_7b_qlora_dpo.yaml",
        "qwen2_5_1_5b_lora_sft.yaml",
        "qwen2_5_1_5b_lora_dpo.yaml",
    ]
    for name in yaml_files:
        res = runner.run_llamafactory(cfg_dir / name, dry_run=True)
        assert res["status"] == "dry_run_validated"
        assert res["plan"]["vram_estimate"]["fits_budget"] is True
        assert res["plan"]["llamafactory_cmd"][0] == "llamafactory-cli"


def test_llamafactory_preflight_blocks_impossible_vram_budget() -> None:
    root = detect_project_root()
    runner = SFTDPORunner(vram_budget_mb=2048)
    with pytest.raises(MemoryError):
        runner.run_llamafactory(
            root / "configs" / "llamafactory" / "qwen2_5_7b_qlora_sft.yaml", dry_run=True
        )


def test_gguf_exporter_plan_and_footprint(tmp_path: Path) -> None:
    exporter = GGUFExporter()
    f_q4, v_q4 = exporter.estimate_gguf_footprint(params_billion=7.62, quant_type="Q4_K_M")
    f_q8, v_q8 = exporter.estimate_gguf_footprint(params_billion=7.62, quant_type="Q8_0")
    assert f_q4 < f_q8
    assert v_q4 < 6000.0

    res = exporter.export(
        base_model="Qwen/Qwen2.5-7B-Instruct",
        adapter_path=tmp_path / "adapter",
        output_dir=tmp_path / "gguf_out",
        quant_type="Q4_K_M",
        dry_run=True,
    )
    assert res["status"] == "dry_run_ready"
    assert res["plan"]["fits_8gb_gpu"] is True
    assert (tmp_path / "gguf_out" / "gguf_export_manifest.json").exists()


def test_training_curve_visualizer_html(tmp_path: Path) -> None:
    log = SFTDPORunner.build_reference_training_log("Qwen2.5-7B-Instruct")
    assert log.sft_train_loss[-1] < log.sft_train_loss[0]
    assert log.dpo_reward_margin[-1] > log.dpo_reward_margin[0]

    html_path = tmp_path / "curves.html"
    html_text = render_training_curves_html(log, output_path=html_path)
    assert html_path.exists()
    assert "<svg" in html_text
    assert "Stage-1 SFT Loss Curve" in html_text
    assert "Stage-2 DPO Reward Margin" in html_text


def test_parse_hf_trainer_state(tmp_path: Path) -> None:
    state_file = tmp_path / "trainer_state.json"
    state_file.write_text(
        json.dumps(
            {
                "log_history": [
                    {"step": 10, "loss": 1.82, "learning_rate": 1.4e-4},
                    {"step": 20, "loss": 1.25, "learning_rate": 1.2e-4},
                ]
            }
        ),
        encoding="utf-8",
    )
    parsed = SFTDPORunner.parse_trainer_state(state_file)
    assert parsed["steps"] == [10.0, 20.0]
    assert parsed["loss"] == [1.82, 1.25]


def test_gguf_quantization_levels_monotonic_size() -> None:
    exporter = GGUFExporter()
    sizes = [
        exporter.estimate_gguf_footprint(7.62, qt)[0]
        for qt in ("Q4_0", "Q4_K_M", "Q5_K_M", "Q8_0")
    ]
    assert sizes[0] < sizes[1] < sizes[2] < sizes[3]


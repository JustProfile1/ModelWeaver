"""Tests for Subsystem 5 (LangGraph Send Cloud-Edge Orchestrator), CostTracker, FastAPI Server & CLI."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from modelweaver.api.server import create_app
from modelweaver.cli import main as cli_main
from modelweaver.config import ModelWeaverSettings, detect_project_root
from modelweaver.orchestrator.cost_tracker import CostTracker
from modelweaver.orchestrator.graph import CloudEdgeOrchestrator
from modelweaver.serving.registry import ModelRegistry


def test_cost_tracker_savings_calculation() -> None:
    tracker = CostTracker(cloud_input_cost_per_1m=2.0, cloud_output_cost_per_1m=10.0)
    tracker.record("cloud", "planner", "cloud", prompt_tokens=200, completion_tokens=100)
    tracker.record("edge", "edge_worker", "sft_dpo", prompt_tokens=900, completion_tokens=450)
    tracker.record("cloud", "verifier", "cloud", prompt_tokens=150, completion_tokens=80)

    summary = tracker.summarize()
    assert summary.total_tokens == 1880
    assert summary.edge_offload_ratio_pct > 70.0
    assert summary.cost_savings_pct > 65.0
    assert summary.actual_hybrid_cost_usd < summary.all_cloud_baseline_cost_usd


def test_langgraph_send_orchestrator_sft_dpo_zero_escalations() -> None:
    root = detect_project_root()
    settings = ModelWeaverSettings(mode="demo", project_root=root, active_local_variant="sft_dpo")
    registry = ModelRegistry(settings=settings)
    orchestrator = CloudEdgeOrchestrator(registry=registry)

    res = asyncio.run(
        orchestrator.run(
            user_query="华东集群 checkout-api 502 异常，请分派工单、生成扩容演练参数并给出合规建议。"
        )
    )
    assert res.active_local_variant == "sft_dpo"
    assert len(res.subtasks) == 3
    assert len(res.verified_results) == 3
    assert res.escalation_count == 0
    assert all(r["validation_passed"] for r in res.verified_results)
    assert res.cost_report["edge_offload_ratio_pct"] > 50.0
    assert res.cost_report["cost_savings_pct"] > 45.0
    nodes = [e["node"] for e in res.trace_events]
    assert "cloud_planner" in nodes
    assert nodes.count("edge_worker") == 3
    assert "cloud_verifier" in nodes


def test_langgraph_selective_escalation_with_unaligned_base_variant() -> None:
    root = detect_project_root()
    settings = ModelWeaverSettings(mode="demo", project_root=root, active_local_variant="base")
    registry = ModelRegistry(settings=settings)
    orchestrator = CloudEdgeOrchestrator(registry=registry)

    res = asyncio.run(
        orchestrator.run(
            user_query="华东集群 checkout-api 502 异常，请分派工单、生成扩容演练参数并给出合规建议。",
            enable_escalation=True,
        )
    )
    assert res.active_local_variant == "base"
    assert res.escalation_count >= 1
    assert any(r["escalated_to_cloud"] for r in res.verified_results)
    assert all(r["validation_passed"] for r in res.verified_results)


def test_orchestrator_picks_up_runtime_hot_switch() -> None:
    root = detect_project_root()
    settings = ModelWeaverSettings(mode="demo", project_root=root, active_local_variant="sft_dpo")
    registry = ModelRegistry(settings=settings)
    orchestrator = CloudEdgeOrchestrator(registry=registry)

    asyncio.run(registry.switch_active_local("gguf_q4"))
    res = asyncio.run(orchestrator.run("查询 auth-gateway 延迟指标并输出安全合规建议。"))
    assert res.active_local_variant == "gguf_q4"
    assert all(r["variant_used"] == "gguf_q4" for r in res.verified_results)


def test_fastapi_server_endpoints_end_to_end() -> None:
    root = detect_project_root()
    settings = ModelWeaverSettings(mode="demo", project_root=root)
    app = create_app(settings=settings)
    client = TestClient(app)

    # Workbench HTML & Health
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "ModelWeaver" in r_home.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # Models & Zero-Downtime Hot-Switch
    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    assert len(r_models.json()["models"]) >= 5

    r_switch = client.post("/api/models/switch", json={"variant": "gguf_q4"})
    assert r_switch.status_code == 200
    assert r_switch.json()["active_local_variant"] == "gguf_q4"

    # LangGraph Cloud-Edge Orchestrator API
    r_orch = client.post(
        "/api/orchestrate",
        json={"query": "checkout-api 出现 502 异常，请分派工单并给出扩容演练参数与合规建议"},
    )
    assert r_orch.status_code == 200
    orch_data = r_orch.json()
    assert orch_data["active_local_variant"] == "gguf_q4"
    assert orch_data["cost_report"]["cost_savings_pct"] > 40.0

    # Multimodal GPU Mutex API
    r_mm = client.post("/api/multimodal/run", json={"enable_asr": True, "enable_vision": True, "enable_tts": True})
    assert r_mm.status_code == 200
    mm_data = r_mm.json()
    assert mm_data["gpu_telemetry"]["scheduled_peak_vram_mb"] <= 8192
    assert mm_data["gpu_telemetry"]["oom_prevented"] is True

    # GPU Status & Evict
    r_evict = client.post("/api/gpu/evict", json={})
    assert r_evict.status_code == 200
    assert r_evict.json()["gpu_telemetry"]["current_vram_mb"] == 0

    # Evaluation API
    r_eval = client.get("/api/eval/latest")
    assert r_eval.status_code == 200
    assert "sft_dpo" in r_eval.json()["summaries"]

    # Training 8GB VRAM Estimator API
    r_vram = client.post(
        "/api/training/vram-estimate",
        json={"model_name": "Qwen2.5-7B-Instruct", "method": "qlora_nf4", "stage": "sft"},
    )
    assert r_vram.status_code == 200
    assert r_vram.json()["selected"]["fits_budget"] is True
    assert len(r_vram.json()["comparison"]) == 3


def test_cli_smoke_vram_estimate(capsys) -> None:
    rc = cli_main(["train", "estimate-vram", "--model", "Qwen2.5-7B-Instruct", "--stage", "sft"])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "qlora_nf4" in captured
    assert "full_fp16" in captured


def test_fastapi_error_handling_for_invalid_variants() -> None:
    root = detect_project_root()
    app = create_app(settings=ModelWeaverSettings(mode="demo", project_root=root))
    client = TestClient(app)

    assert client.post("/api/models/switch", json={"variant": "does_not_exist"}).status_code == 404
    assert client.post("/api/models/switch", json={"variant": "cloud"}).status_code == 400
    assert client.post("/api/orchestrate", json={"query": "checkout-api 502", "local_variant": "unknown"}).status_code == 404


def test_cli_data_build_and_eval_run(tmp_path) -> None:
    data_out = tmp_path / "data_out"
    eval_out = tmp_path / "eval_out"
    assert cli_main(["data", "build", "--output-dir", str(data_out)]) == 0
    assert (data_out / "dataset_info.json").exists()
    assert cli_main(["eval", "run", "--variants", "base,sft_dpo", "--output-dir", str(eval_out)]) == 0
    assert (eval_out / "eval_report.html").exists()


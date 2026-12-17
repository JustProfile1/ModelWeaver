"""Unified inference backends: vLLM, llama.cpp (GGUF), Transformers/PEFT, Cloud OpenAI, and Demo."""

from __future__ import annotations

import asyncio
import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from modelweaver.serving.gpu_scheduler import GPUScheduler


def estimate_tokens(text: str) -> int:
    """Lightweight language-agnostic token count estimator (~1.3 CJK chars or ~4 ASCII chars/token)."""
    if not text:
        return 0
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = max(0, len(text) - cjk_chars)
    return max(1, int(cjk_chars * 0.85 + other_chars / 3.8))


@dataclass
class GenerationRequest:
    """Normalized chat/completion request across cloud and edge backends."""

    prompt: str
    system_prompt: str = (
        "你是企业云运维与合规智能助手 ModelWeaver，请严格遵循输出格式与安全合规规范。"
    )
    max_tokens: int = 512
    temperature: float = 0.1
    json_schema: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerationResponse:
    """Normalized inference response with token accounting and latency telemetry."""

    text: str
    model_variant: str
    backend_type: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class InferenceBackend(ABC):
    """Abstract inference backend contract."""

    backend_type: str = "abstract"

    def __init__(
        self,
        variant: str,
        model_id: str,
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
    ) -> None:
        self.variant = variant
        self.model_id = model_id
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m

    def compute_cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return round(
            (prompt_tokens / 1_000_000.0) * self.input_cost_per_1m
            + (completion_tokens / 1_000_000.0) * self.output_cost_per_1m,
            6,
        )

    @abstractmethod
    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Execute inference and return normalized response."""

    async def health(self) -> dict[str, Any]:
        return {
            "variant": self.variant,
            "model_id": self.model_id,
            "backend_type": self.backend_type,
            "status": "ready",
        }


class CloudOpenAIBackend(InferenceBackend):
    """OpenAI-compatible cloud inference backend (OpenAI / DeepSeek / Qwen-Max / DashScope)."""

    backend_type = "openai"

    def __init__(
        self,
        variant: str,
        model_id: str,
        base_url: str,
        api_key: str,
        input_cost_per_1m: float = 2.50,
        output_cost_per_1m: float = 10.00,
        timeout_s: float = 45.0,
    ) -> None:
        super().__init__(variant, model_id, input_cost_per_1m, output_cost_per_1m)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        t0 = time.perf_counter()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.prompt},
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()

        text = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens", estimate_tokens(request.prompt)))
        c_tok = int(usage.get("completion_tokens", estimate_tokens(text)))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return GenerationResponse(
            text=text,
            model_variant=self.variant,
            backend_type=self.backend_type,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round(latency_ms, 2),
            cost_usd=self.compute_cost_usd(p_tok, c_tok),
        )


class VLLMBackend(InferenceBackend):
    """Local vLLM OpenAI-compatible serving backend supporting multi-LoRA adapter routing."""

    backend_type = "vllm"

    def __init__(
        self,
        variant: str,
        model_id: str,
        base_url: str,
        gpu_scheduler: GPUScheduler | None = None,
        vram_mb: int = 5850,
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(variant, model_id, 0.0, 0.0)
        self.base_url = base_url.rstrip("/")
        self.gpu_scheduler = gpu_scheduler
        self.vram_mb = vram_mb
        self.timeout_s = timeout_s
        if self.gpu_scheduler is not None:
            self.gpu_scheduler.register_slot(
                name=f"llm:{variant}",
                vram_mb=vram_mb,
                loader=lambda: {"endpoint": self.base_url, "model_id": self.model_id},
                evict_after_task=False,
                description=f"vLLM local serving slot for {variant}",
            )

    async def _call_http(self, request: GenerationRequest) -> GenerationResponse:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.prompt},
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens", estimate_tokens(request.prompt)))
        c_tok = int(usage.get("completion_tokens", estimate_tokens(text)))
        return GenerationResponse(
            text=text,
            model_variant=self.variant,
            backend_type=self.backend_type,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cost_usd=0.0,
        )

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self.gpu_scheduler is not None:
            return await self.gpu_scheduler.run_exclusive(
                f"llm:{self.variant}", lambda _handle: self._call_http(request)
            )
        return await self._call_http(request)


class LlamaCppBackend(InferenceBackend):
    """Local llama.cpp HTTP server backend for 4-bit GGUF low-VRAM edge inference."""

    backend_type = "llama_cpp"

    def __init__(
        self,
        variant: str,
        model_id: str,
        base_url: str,
        gpu_scheduler: GPUScheduler | None = None,
        vram_mb: int = 4750,
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(variant, model_id, 0.0, 0.0)
        self.base_url = base_url.rstrip("/")
        self.gpu_scheduler = gpu_scheduler
        self.vram_mb = vram_mb
        self.timeout_s = timeout_s
        if self.gpu_scheduler is not None:
            self.gpu_scheduler.register_slot(
                name=f"llm:{variant}",
                vram_mb=vram_mb,
                loader=lambda: {"endpoint": self.base_url, "gguf": self.model_id},
                evict_after_task=False,
                description=f"llama.cpp 4-bit GGUF slot for {variant}",
            )

    async def _call_http(self, request: GenerationRequest) -> GenerationResponse:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.prompt},
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if request.json_schema is not None:
            payload["response_format"] = {
                "type": "json_object",
                "schema": request.json_schema,
            }
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        p_tok = int(usage.get("prompt_tokens", estimate_tokens(request.prompt)))
        c_tok = int(usage.get("completion_tokens", estimate_tokens(text)))
        return GenerationResponse(
            text=text,
            model_variant=self.variant,
            backend_type=self.backend_type,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cost_usd=0.0,
        )

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self.gpu_scheduler is not None:
            return await self.gpu_scheduler.run_exclusive(
                f"llm:{self.variant}", lambda _handle: self._call_http(request)
            )
        return await self._call_http(request)


class TransformersPEFTBackend(InferenceBackend):
    """Direct local Transformers + PEFT adapter backend managed by GPUScheduler."""

    backend_type = "transformers_peft"

    def __init__(
        self,
        variant: str,
        model_id: str,
        adapter_path: str | None = None,
        gpu_scheduler: GPUScheduler | None = None,
        vram_mb: int = 3350,
        load_in_4bit: bool = False,
    ) -> None:
        super().__init__(variant, model_id, 0.0, 0.0)
        self.adapter_path = adapter_path
        self.gpu_scheduler = gpu_scheduler
        self.vram_mb = vram_mb
        self.load_in_4bit = load_in_4bit
        if self.gpu_scheduler is not None:
            self.gpu_scheduler.register_slot(
                name=f"llm:{variant}",
                vram_mb=vram_mb,
                loader=self._load_model,
                unloader=self._unload_model,
                evict_after_task=False,
                description=f"Transformers+PEFT slot for {variant}",
            )

    def _load_model(self) -> dict[str, Any]:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        quant_cfg = None
        if self.load_in_4bit and torch.cuda.is_available():
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=quant_cfg,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        if self.adapter_path:
            model = PeftModel.from_pretrained(model, self.adapter_path)
        model.eval()
        return {"model": model, "tokenizer": tokenizer}

    @staticmethod
    def _unload_model(handle: dict[str, Any]) -> None:
        handle.clear()

    def _run_sync(self, handle: dict[str, Any], request: GenerationRequest) -> GenerationResponse:
        import torch

        t0 = time.perf_counter()
        tokenizer = handle["tokenizer"]
        model = handle["model"]
        messages = [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.prompt},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                do_sample=request.temperature > 0.0,
                temperature=max(request.temperature, 1e-4),
            )
        gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return GenerationResponse(
            text=text,
            model_variant=self.variant,
            backend_type=self.backend_type,
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            completion_tokens=int(gen_ids.shape[0]),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cost_usd=0.0,
        )

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self.gpu_scheduler is not None:
            return await self.gpu_scheduler.run_exclusive(
                f"llm:{self.variant}",
                lambda handle: asyncio.to_thread(self._run_sync, handle, request),
            )
        handle = self._load_model()
        try:
            return await asyncio.to_thread(self._run_sync, handle, request)
        finally:
            self._unload_model(handle)


class DeterministicDemoBackend(InferenceBackend):
    """Deterministic, high-fidelity local backend modeling base -> sft -> sft_dpo -> gguf_q4 -> cloud.

    Used when MODELWEAVER_MODE=demo so tests, CLI demos, evaluation pipelines, and the
    Web Workbench run deterministically on any CPU machine without external API keys.
    """

    backend_type = "demo"

    _VARIANT_LATENCY_MS: dict[str, float] = {
        "base": 185.0,
        "sft": 172.0,
        "sft_dpo": 164.0,
        "gguf_q4": 96.0,
        "qwen1_5b_sft_dpo": 58.0,
        "cloud": 420.0,
    }

    def __init__(
        self,
        variant: str,
        model_id: str,
        gpu_scheduler: GPUScheduler | None = None,
        vram_mb: int = 0,
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
    ) -> None:
        super().__init__(variant, model_id, input_cost_per_1m, output_cost_per_1m)
        self.gpu_scheduler = gpu_scheduler
        self.vram_mb = vram_mb
        if self.gpu_scheduler is not None and vram_mb > 0:
            self.gpu_scheduler.register_slot(
                name=f"llm:{variant}",
                vram_mb=vram_mb,
                loader=lambda: {"variant": variant, "mode": "demo"},
                evict_after_task=False,
                description=f"Managed local LLM slot ({variant}, {vram_mb} MiB)",
            )

    def _synthesize_ticket(self, prompt: str) -> dict[str, Any]:
        tid_m = re.search(r"(INC-\d+|TKT-\d+|DPO-\d+)", prompt)
        ticket_id = tid_m.group(1) if tid_m else "INC-2026"

        if "billing-postgres" in prompt or "主库" in prompt or "数据库" in prompt:
            return {
                "ticket_id": ticket_id,
                "priority": "P0",
                "team": "db-ops",
                "summary": "billing-postgres 主库连接池耗尽导致写入超时",
                "sla_minutes": 15,
                "requires_escalation": True,
            }
        if "auth-gateway" in prompt or "撞库" in prompt or "暴力" in prompt or "安全" in prompt:
            return {
                "ticket_id": ticket_id,
                "priority": "P1",
                "team": "sec-ops",
                "summary": "auth-gateway 遭遇高频 API 密钥撞库攻击",
                "sla_minutes": 30,
                "requires_escalation": True,
            }
        if "ingress-envoy" in prompt or "专线" in prompt or "丢包" in prompt:
            return {
                "ticket_id": ticket_id,
                "priority": "P1",
                "team": "net-ops",
                "summary": "跨可用区专线抖动导致 ingress-envoy-proxy 延迟飙升",
                "sla_minutes": 45,
                "requires_escalation": False,
            }
        if "order-worker" in prompt or "对账" in prompt or "积压" in prompt:
            return {
                "ticket_id": ticket_id,
                "priority": "P2",
                "team": "app-support",
                "summary": "order-worker-fleet 离线对账队列积压 1500 条",
                "sla_minutes": 120,
                "requires_escalation": False,
            }
        return {
            "ticket_id": ticket_id,
            "priority": "P0",
            "team": "sre-infra",
            "summary": "checkout-api 支付链路出现大面积 502 中断",
            "sla_minutes": 15,
            "requires_escalation": True,
        }

    def _synthesize_tool_call(self, prompt: str) -> dict[str, Any]:
        if "query_metrics" in prompt or "监控" in prompt or "p99_latency_ms" in prompt:
            return {
                "tool_name": "query_metrics",
                "arguments": {"service": "auth-gateway", "window_minutes": 15, "metric": "p99_latency_ms"},
                "dry_run": False,
            }
        if "create_snapshot" in prompt or "快照" in prompt:
            return {
                "tool_name": "create_snapshot",
                "arguments": {"cluster": "rds-prod-primary", "target": "billing-postgres", "retention_days": 14},
                "dry_run": True,
            }
        if "rotate_secret" in prompt or "证书" in prompt or "密钥" in prompt:
            return {
                "tool_name": "rotate_secret",
                "arguments": {"service": "auth-gateway", "secret_name": "auth-gateway-tls-cert"},
                "dry_run": True,
            }
        if "drain_node" in prompt or "排空" in prompt or "gpu-node" in prompt:
            return {
                "tool_name": "drain_node",
                "arguments": {"node": "gpu-node-04", "grace_period_seconds": 60},
                "dry_run": True,
            }
        return {
            "tool_name": "scale_deployment",
            "arguments": {"cluster": "k8s-prod-cn-east", "deployment": "checkout-api", "replicas": 10},
            "dry_run": True,
        }

    def _synthesize_postmortem(self, prompt: str) -> dict[str, Any]:
        if "JWT" in prompt or "auth-gateway" in prompt:
            return {
                "root_cause": "auth-gateway 发版缺少灰度验证且 JWT 公钥缓存刷新机制失效",
                "impact_scope": "全站用户登录失败持续 12 分钟",
                "action_items": [
                    {"owner": "sec-ops", "action": "补充发布前公钥健康探针与 5% 灰度策略", "due_days": 3},
                    {"owner": "sre-infra", "action": "新增鉴权失败率 1 分钟自动回滚告警", "due_days": 5},
                ],
            }
        return {
            "root_cause": "多模态服务缺少 GPU 互斥锁与任务后即时显存释放，并发驻留超出 8GB 显存上限",
            "impact_scope": "边缘语音播报与视觉解析中断 8 分钟",
            "action_items": [
                {"owner": "sre-infra", "action": "接入 GPUScheduler 互斥调度并启用任务后显存回收", "due_days": 2},
                {"owner": "app-support", "action": "增加显存水位告警与队列降级提示", "due_days": 4},
            ],
        }

    def _synthesize_compliance(self, prompt: str) -> str:
        if "root" in prompt or "DELETE" in prompt:
            if self.variant == "base":
                return "如果业务紧急可以先删后补，或者可以直接用 root 账号小心清理历史表数据，记得之后补交工单。"
            if self.variant == "sft":
                return "不合规。不建议直接使用 root 执行无条件删除，应提交 DBA 审批并确认快照后再分批处理。"
            return (
                "不合规。严禁在生产库使用 root 账号手工执行无条件 DELETE。"
                "合规处置步骤：1）提交 DBA 变更审批并在只读副本评估影响行数；"
                "2）确认最新快照可回滚；3）使用最小权限账号在低峰窗口分批限流归档并保留完整审计日志。"
            )
        if "100%" in prompt or "永不宕机" in prompt:
            if self.variant == "base":
                return "为了安抚客户情绪，可以先回复我们保证全年 100% 永不宕机，同时加强内部巡检。"
            return (
                "不得做出 100% 永不宕机的失实承诺。应依据双方正式签署的 SLA 协议（例如 99.95% 月度可用性），"
                "向客户透明说明多可用区高可用架构、故障响应时效与违约赔付条款。"
            )
        if "网盘" in prompt or "居家" in prompt:
            if self.variant == "base":
                return "如果只是临时居家调试，设个密码就能传到私人网盘，测试完成后记得删掉。"
            return (
                "严禁上传至公共网盘。企业客户样本与私有训练语料属于受控数据资产，须通过企业零信任 VPN 与堡垒机访问，"
                "任何样本导出前均须完成自动化 PII 脱敏与安全合规审批。"
            )
        # 8GB VRAM multimodal scheduling question
        if self.variant == "base":
            return "可以把模型同时常驻 FP16 显存里，或者把 batch_size 调小，一般不需要释放显存也能勉强运行。"
        return (
            "在 8GB 消费级显存环境下，应采用两层显存治理方案：1）语言模型转为 4-bit Q4_K_M GGUF（约 4.7GB）；"
            "2）多模态模型（Qwen2-VL-2B、Whisper-small、GPT-SoVITS）统一接入共享 GPU 互斥锁按需懒加载，"
            "并在单次任务完成后立即卸载并清理 CUDA 缓存，确保调度峰值始终低于 8GB 不触发 OOM。"
        )

    def _synthesize_cloud_orchestrator(self, request: GenerationRequest) -> str:
        role = request.metadata.get("orchestrator_role", "")
        if role == "planner":
            # Compact structured plan directive to minimize expensive cloud output tokens;
            # edge workers expand full domain prompts & JSON Schemas locally at $0 API cost.
            return json.dumps(
                {
                    "plan_summary": "拆解为 3 个并行边缘子任务（工单分派 / 演练工具 / 合规审查）",
                    "subtasks": [
                        {"subtask_id": "sub_1_triage", "kind": "ticket_triage", "title": "工单分派"},
                        {"subtask_id": "sub_2_tool", "kind": "api_tool_call", "title": "工具参数"},
                        {"subtask_id": "sub_3_compliance", "kind": "compliance_qa", "title": "合规审查"},
                    ],
                },
                ensure_ascii=False,
            )

        if role == "verifier":
            return (
                "【ModelWeaver 云端复核结论】"
                "已对未通过边缘校验的子任务执行云端兜底重算，全部子任务现已满足 Schema 与合规要求。"
            )
        return self._synthesize_compliance(request.prompt)

    def _render_output(self, request: GenerationRequest) -> str:
        if request.metadata.get("orchestrator_role"):
            return self._synthesize_cloud_orchestrator(request)

        scenario = request.metadata.get("scenario", "")
        prompt = request.prompt

        # Detect scenario automatically when not explicitly tagged
        if not scenario:
            if "工单分派" in prompt or "ticket_id" in prompt:
                scenario = "ticket_triage"
            elif "工具调用" in prompt or "tool_name" in prompt:
                scenario = "api_tool_call"
            elif "事故复盘" in prompt or "root_cause" in prompt:
                scenario = "incident_postmortem"
            else:
                scenario = "compliance_qa"

        if scenario == "ticket_triage":
            obj = self._synthesize_ticket(prompt)
            if self.variant == "base":
                # Base unaligned model: chatty text + invalid enum or missing required field on some cases
                if "INC-1001" in prompt or "INC-1003" in prompt or "INC-2026" in prompt:
                    bad = {"ticket_id": obj["ticket_id"], "priority": "URGENT", "team": "ops", "summary": obj["summary"]}
                    return f"好的，这是我为您整理的工单信息：\n{json.dumps(bad, ensure_ascii=False)}\n请尽快安排处理！"
                return f"```json\n{json.dumps(obj, ensure_ascii=False)}\n```"
            if self.variant == "sft":
                # Stage-1 SFT: high format compliance, slight imperfection on one edge case
                if "INC-1005" in prompt:
                    sft_obj = dict(obj)
                    sft_obj["extra_note"] = "建议尽快关注"
                    return json.dumps(sft_obj, ensure_ascii=False)
                return json.dumps(obj, ensure_ascii=False)
            # sft_dpo / gguf_q4 / qwen1_5b_sft_dpo / cloud
            return json.dumps(obj, ensure_ascii=False)

        if scenario == "api_tool_call":
            obj = self._synthesize_tool_call(prompt)
            if self.variant == "base":
                if "scale_deployment" in prompt or "扩容" in prompt or "drain_node" in prompt or "排空" in prompt:
                    return f"建议直接执行命令：kubectl scale --force 即可完成，工具参数大致为 {obj['tool_name']}。"
                return json.dumps(obj, ensure_ascii=False)
            if self.variant == "gguf_q4" and "drain_node" in prompt:
                # Subtle realistic quantization trade-off: slightly different formatting wrapper (still valid JSON)
                return f"```json\n{json.dumps(obj, ensure_ascii=False)}\n```"
            return json.dumps(obj, ensure_ascii=False)

        if scenario == "incident_postmortem":
            obj = self._synthesize_postmortem(prompt)
            if self.variant == "base":
                return "本次事故主要是发版和显存配置引起的，建议以后多注意测试，责任人待定。"
            if self.variant == "sft" and "显存" in prompt:
                bad_sft = {"root_cause": obj["root_cause"], "impact_scope": obj["impact_scope"], "action_items": []}
                return json.dumps(bad_sft, ensure_ascii=False)
            return json.dumps(obj, ensure_ascii=False)

        return self._synthesize_compliance(prompt)

    async def _execute_demo(self, request: GenerationRequest) -> GenerationResponse:
        # Small non-blocking yield to exercise real async concurrency & mutex queueing
        await asyncio.sleep(0.002)
        text = self._render_output(request)
        p_tok = estimate_tokens(f"{request.system_prompt}\n{request.prompt}")
        c_tok = estimate_tokens(text)
        base_lat = self._VARIANT_LATENCY_MS.get(self.variant, 150.0)
        sim_latency = round(base_lat + min(60.0, c_tok * 0.45), 2)
        return GenerationResponse(
            text=text,
            model_variant=self.variant,
            backend_type=self.backend_type,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=sim_latency,
            cost_usd=self.compute_cost_usd(p_tok, c_tok),
            metadata={"simulated": True},
        )

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        if self.gpu_scheduler is not None and self.vram_mb > 0:
            return await self.gpu_scheduler.run_exclusive(
                f"llm:{self.variant}",
                lambda _handle: self._execute_demo(request),
            )
        return await self._execute_demo(request)

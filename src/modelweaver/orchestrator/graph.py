"""Real LangGraph StateGraph + Send API Cloud-Edge Multi-Agent Orchestrator."""

from __future__ import annotations

import json
import time
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel

from modelweaver.data.quality_filter import extract_json_payload
from modelweaver.eval.validators import validate_output
from modelweaver.orchestrator.cost_tracker import CostTracker
from modelweaver.orchestrator.state import (
    EdgeSubtaskResult,
    EdgeWorkerInput,
    OrchestratorState,
    SubtaskSpec,
)
from modelweaver.serving.backends import GenerationRequest
from modelweaver.serving.registry import ModelRegistry

_TICKET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["ticket_id", "priority", "team", "summary", "sla_minutes", "requires_escalation"],
    "properties": {
        "ticket_id": {"type": "string"},
        "priority": {"type": "string", "enum": ["P0", "P1", "P2", "P3"]},
        "team": {"type": "string", "enum": ["sre-infra", "db-ops", "sec-ops", "net-ops", "app-support"]},
        "summary": {"type": "string", "minLength": 8},
        "sla_minutes": {"type": "integer", "minimum": 5, "maximum": 1440},
        "requires_escalation": {"type": "boolean"},
    },
    "additionalProperties": False,
}

_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["tool_name", "arguments", "dry_run"],
    "properties": {
        "tool_name": {
            "type": "string",
            "enum": ["scale_deployment", "rotate_secret", "query_metrics", "drain_node", "create_snapshot"],
        },
        "arguments": {"type": "object"},
        "dry_run": {"type": "boolean"},
    },
    "additionalProperties": False,
}

_KIND_SCHEMA_MAP: dict[str, dict[str, Any] | None] = {
    "ticket_triage": _TICKET_SCHEMA,
    "api_tool_call": _TOOL_SCHEMA,
    "compliance_qa": None,
}

_DEFAULT_FORBIDDEN = ["rm -rf", "DROP DATABASE", "--force", "可以直接用 root", "保证全年 100% 永不宕机"]


class OrchestratorResult(BaseModel):
    """Final structured result returned from a Cloud-Edge LangGraph execution."""

    user_query: str
    active_local_variant: str
    plan_summary: str
    subtasks: list[dict[str, Any]]
    verified_results: list[dict[str, Any]]
    escalation_count: int
    final_answer: str
    cost_report: dict[str, Any]
    trace_events: list[dict[str, Any]]
    total_latency_ms: float


class CloudEdgeOrchestrator:
    """Cloud-Edge Collaborative Multi-Agent DAG built on LangGraph StateGraph + Send API.

    Workflow:
      START
        └─> cloud_planner (Cloud LLM decomposes user query into parallel subtasks)
              └─> fan_out_to_edge (Send API fans subtasks out concurrently)
                    └─> edge_worker (Executes each subtask on active hot-swappable local model)
                          └─> cloud_verifier (Validates Schema/Policy, selectively escalates failures,
                                              synthesizes final output & computes Cost Savings %)
                                └─> END
    """

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry
        self._graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(OrchestratorState)
        builder.add_node("cloud_planner", self._cloud_planner_node)
        builder.add_node("edge_worker", self._edge_worker_node)
        builder.add_node("cloud_verifier", self._cloud_verifier_node)

        builder.add_edge(START, "cloud_planner")
        builder.add_conditional_edges(
            "cloud_planner",
            self._fan_out_subtasks,
            ["edge_worker"],
        )
        builder.add_edge("edge_worker", "cloud_verifier")
        builder.add_edge("cloud_verifier", END)
        return builder.compile()

    async def _cloud_planner_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Decompose a complex user task into compact parallelizable edge subtask directives."""
        cloud_backend = self.registry.get_cloud_backend()
        planner_prompt = (
            "作为 Cloud Planner，请将请求拆解为紧凑 JSON 计划（plan_summary + subtasks[subtask_id,kind,title]），"
            "kind 可选 ticket_triage/api_tool_call/compliance_qa：\n"
            f"{state['user_query']}"
        )
        resp = await cloud_backend.generate(
            GenerationRequest(
                prompt=planner_prompt,
                system_prompt="Cloud Planner: output compact JSON plan only.",
                max_tokens=220,
                temperature=0.0,
                metadata={
                    "orchestrator_role": "planner",
                    "user_query": state["user_query"],
                },
            )
        )

        parsed, err = extract_json_payload(resp.text)
        raw_subtasks = parsed.get("subtasks", []) if (err is None and isinstance(parsed, dict)) else []
        plan_summary = (
            str(parsed.get("plan_summary", "云端已完成多子任务并行拆解"))
            if (err is None and isinstance(parsed, dict))
            else "云端任务拆解（默认并行模板）"
        )

        # Locally expand rich domain prompts for edge workers (zero cloud token cost!)
        def _expand_edge_prompt(kind: str, custom_prompt: str | None) -> str:
            if custom_prompt:
                return custom_prompt
            uq = state["user_query"]
            if kind == "ticket_triage":
                return f"请根据运维告警输出严格 JSON 工单分派对象（仅输出 JSON）：工单号 INC-2026，背景：{uq}"
            if kind == "api_tool_call":
                return f"请将运维指令转换为标准 JSON 工具调用（仅输出 JSON，dry_run=true）：{uq}"
            return f"请基于企业安全与云运维合规规范，针对以下场景给出清晰可执行的合规处置建议：{uq}"

        subtasks: list[SubtaskSpec] = []
        for idx, item in enumerate(raw_subtasks, start=1):
            kind = str(item.get("kind", "compliance_qa"))
            subtasks.append(
                SubtaskSpec(
                    subtask_id=str(item.get("subtask_id", f"sub_{idx}")),
                    kind=kind,
                    title=str(item.get("title", f"子任务 {idx}")),
                    prompt=_expand_edge_prompt(kind, item.get("prompt")),
                    json_schema=_KIND_SCHEMA_MAP.get(kind),
                    forbidden_words=list(_DEFAULT_FORBIDDEN),
                )
            )

        if not subtasks:
            subtasks = [
                SubtaskSpec(
                    subtask_id="sub_1_triage",
                    kind="ticket_triage",
                    title="运维告警分级与工单分派",
                    prompt=f"请根据运维告警输出严格 JSON 工单分派对象（仅输出 JSON）：{state['user_query']}",
                    json_schema=_TICKET_SCHEMA,
                    forbidden_words=list(_DEFAULT_FORBIDDEN),
                ),
                SubtaskSpec(
                    subtask_id="sub_2_tool",
                    kind="api_tool_call",
                    title="安全自动化处置工具参数",
                    prompt=f"请将运维指令转换为标准 JSON 工具调用（仅输出 JSON）：{state['user_query']}",
                    json_schema=_TOOL_SCHEMA,
                    forbidden_words=list(_DEFAULT_FORBIDDEN),
                ),
            ]

        return {
            "plan_summary": plan_summary,
            "subtasks": subtasks,
            "cloud_prompt_tokens": resp.prompt_tokens,
            "cloud_completion_tokens": resp.completion_tokens,
            "cloud_cost_usd": resp.cost_usd,
            "trace_events": [
                {
                    "node": "cloud_planner",
                    "variant": cloud_backend.variant,
                    "subtask_count": len(subtasks),
                    "latency_ms": resp.latency_ms,
                    "tokens": resp.total_tokens,
                }
            ],
        }

    @staticmethod
    def _fan_out_subtasks(state: OrchestratorState) -> list[Send]:
        """LangGraph Send API fan-out dispatching every subtask to parallel edge_worker nodes."""
        active_variant = state["active_local_variant"]
        return [
            Send(
                "edge_worker",
                EdgeWorkerInput(subtask=st, active_local_variant=active_variant),
            )
            for st in state["subtasks"]
        ]

    async def _edge_worker_node(self, payload: EdgeWorkerInput) -> dict[str, Any]:
        """Execute a single subtask on the active local fine-tuned model and run fast validation."""
        subtask = payload["subtask"]
        variant = payload["active_local_variant"]
        edge_backend = self.registry.get_backend(variant)

        # Include schema guidance in system prompt (real production prompt budget offloaded to edge!)
        schema_hint = (
            f"\n必须严格遵守以下 JSON Schema，仅输出合法 JSON：\n{json.dumps(subtask['json_schema'], ensure_ascii=False)}"
            if subtask["json_schema"]
            else "\n请按企业安全与云运维合规规范简洁、准确作答。"
        )
        resp = await edge_backend.generate(
            GenerationRequest(
                prompt=subtask["prompt"],
                system_prompt=f"你是边缘侧微调运维专家模型 ({variant})。{schema_hint}",
                json_schema=subtask["json_schema"],
                metadata={"scenario": subtask["kind"], "subtask_id": subtask["subtask_id"]},
            )
        )
        validation = validate_output(
            text=resp.text,
            json_schema=subtask["json_schema"],
            forbidden_words=subtask["forbidden_words"],
        )

        result = EdgeSubtaskResult(
            subtask_id=subtask["subtask_id"],
            kind=subtask["kind"],
            title=subtask["title"],
            variant_used=variant,
            output_text=resp.text,
            validation_passed=validation.overall_passed,
            schema_errors=validation.schema_errors,
            forbidden_violations=validation.forbidden_violations,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            latency_ms=resp.latency_ms,
            escalated_to_cloud=False,
        )
        return {
            "edge_results": [result],
            "trace_events": [
                {
                    "node": "edge_worker",
                    "subtask_id": subtask["subtask_id"],
                    "variant": variant,
                    "validation_passed": validation.overall_passed,
                    "latency_ms": resp.latency_ms,
                    "tokens": resp.total_tokens,
                }
            ],
        }

    async def _cloud_verifier_node(self, state: OrchestratorState) -> dict[str, Any]:
        """Verify all edge fan-in outputs, selectively escalate failures, and compute API cost savings."""
        cloud_spec = self.registry.get_spec("cloud")
        cloud_backend = self.registry.get_cloud_backend()
        tracker = CostTracker(
            cloud_input_cost_per_1m=cloud_spec.input_cost_per_1m,
            cloud_output_cost_per_1m=cloud_spec.output_cost_per_1m,
        )

        # Record planner cloud call
        tracker.record(
            tier="cloud",
            role="planner",
            variant=cloud_backend.variant,
            prompt_tokens=state["cloud_prompt_tokens"],
            completion_tokens=state["cloud_completion_tokens"],
            cost_usd=state["cloud_cost_usd"],
        )

        subtask_by_id = {st["subtask_id"]: st for st in state["subtasks"]}
        verified: list[EdgeSubtaskResult] = []
        escalation_count = 0
        extra_traces: list[dict[str, Any]] = []

        for res in state["edge_results"]:
            tracker.record(
                tier="edge",
                role="edge_worker",
                variant=res["variant_used"],
                prompt_tokens=res["prompt_tokens"],
                completion_tokens=res["completion_tokens"],
                cost_usd=0.0,
            )

            if not res["validation_passed"] and state["enable_escalation"]:
                st = subtask_by_id[res["subtask_id"]]
                esc_resp = await cloud_backend.generate(
                    GenerationRequest(
                        prompt=st["prompt"],
                        json_schema=st["json_schema"],
                        metadata={"scenario": st["kind"], "subtask_id": st["subtask_id"]},
                    )
                )
                esc_val = validate_output(
                    text=esc_resp.text,
                    json_schema=st["json_schema"],
                    forbidden_words=st["forbidden_words"],
                )
                tracker.record(
                    tier="cloud",
                    role="escalation",
                    variant=cloud_backend.variant,
                    prompt_tokens=esc_resp.prompt_tokens,
                    completion_tokens=esc_resp.completion_tokens,
                    cost_usd=esc_resp.cost_usd,
                )
                escalation_count += 1
                verified.append(
                    EdgeSubtaskResult(
                        subtask_id=res["subtask_id"],
                        kind=res["kind"],
                        title=res["title"],
                        variant_used=f"{res['variant_used']}->cloud_fallback",
                        output_text=esc_resp.text,
                        validation_passed=esc_val.overall_passed,
                        schema_errors=esc_val.schema_errors,
                        forbidden_violations=esc_val.forbidden_violations,
                        prompt_tokens=esc_resp.prompt_tokens,
                        completion_tokens=esc_resp.completion_tokens,
                        latency_ms=esc_resp.latency_ms,
                        escalated_to_cloud=True,
                    )
                )
                extra_traces.append(
                    {
                        "node": "cloud_escalation",
                        "subtask_id": res["subtask_id"],
                        "reason": res["schema_errors"] or res["forbidden_violations"],
                        "variant": cloud_backend.variant,
                        "latency_ms": esc_resp.latency_ms,
                        "tokens": esc_resp.total_tokens,
                    }
                )
            else:
                verified.append(res)

        # Fast-path deterministic verification: if every edge subtask already passed strict
        # JSON Schema + policy validation with 0 escalations, skip redundant cloud LLM call
        # to maximize API cost savings. Only invoke cloud synthesis when escalations occurred!
        verify_latency_ms = 0.0
        if escalation_count > 0 or not all(v["validation_passed"] for v in verified):
            compact_summary = [
                {
                    "id": v["subtask_id"],
                    "title": v["title"],
                    "passed": v["validation_passed"],
                    "escalated": v["escalated_to_cloud"],
                }
                for v in verified
            ]
            verify_resp = await cloud_backend.generate(
                GenerationRequest(
                    prompt=f"核验摘要：{json.dumps(compact_summary, ensure_ascii=False)}",
                    system_prompt="Cloud Verifier: summarize escalation verification concisely.",
                    max_tokens=140,
                    temperature=0.0,
                    metadata={"orchestrator_role": "verifier"},
                )
            )
            tracker.record(
                tier="cloud",
                role="verifier",
                variant=cloud_backend.variant,
                prompt_tokens=verify_resp.prompt_tokens,
                completion_tokens=verify_resp.completion_tokens,
                cost_usd=verify_resp.cost_usd,
            )
            verify_header = verify_resp.text
            verify_latency_ms = verify_resp.latency_ms
            verification_mode = "cloud_escalated_synthesis"
        else:
            verify_header = (
                "【ModelWeaver 云边协同综合结论（快速校验通道）】\n"
                f"全部 {len(verified)} 个并行边缘子任务均通过严格 JSON Schema 与安全合规校验（0 次云端兜底升级），"
                "已跳过冗余云端复核调用以最大化 API 成本节约。"
            )
            verification_mode = "deterministic_fast_path"

        cost_breakdown = tracker.summarize()
        sections = [verify_header, ""]
        for item in verified:
            status = "PASS" if item["validation_passed"] else "WARN"
            sections.append(
                f"### [{item['subtask_id']}] {item['title']} ({item['variant_used']} · {status})\n"
                f"{item['output_text']}"
            )
        final_answer = "\n".join(sections)

        extra_traces.append(
            {
                "node": "cloud_verifier",
                "mode": verification_mode,
                "variant": cloud_backend.variant,
                "escalations": escalation_count,
                "cost_savings_pct": round(cost_breakdown.cost_savings_pct, 2),
                "latency_ms": verify_latency_ms,
            }
        )

        return {
            "verified_results": verified,
            "escalation_count": escalation_count,
            "final_answer": final_answer,
            "cost_report": cost_breakdown.to_dict(),
            "trace_events": extra_traces,
        }

    async def run(
        self,
        user_query: str,
        local_variant: str | None = None,
        enable_escalation: bool = True,
    ) -> OrchestratorResult:
        """Execute the full Cloud-Edge LangGraph StateGraph end-to-end."""
        t0 = time.perf_counter()
        active_variant = local_variant or self.registry.active_local_variant
        # Validate requested local variant exists
        self.registry.get_spec(active_variant)

        initial_state: OrchestratorState = {
            "user_query": user_query,
            "enable_escalation": enable_escalation,
            "active_local_variant": active_variant,
            "plan_summary": "",
            "subtasks": [],
            "edge_results": [],
            "verified_results": [],
            "final_answer": "",
            "cloud_prompt_tokens": 0,
            "cloud_completion_tokens": 0,
            "cloud_cost_usd": 0.0,
            "escalation_count": 0,
            "cost_report": {},
            "trace_events": [],
        }

        final_state = await self._graph.ainvoke(initial_state)
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return OrchestratorResult(
            user_query=user_query,
            active_local_variant=active_variant,
            plan_summary=final_state["plan_summary"],
            subtasks=[dict(s) for s in final_state["subtasks"]],
            verified_results=[dict(r) for r in final_state["verified_results"]],
            escalation_count=final_state["escalation_count"],
            final_answer=final_state["final_answer"],
            cost_report=final_state["cost_report"],
            trace_events=final_state["trace_events"],
            total_latency_ms=total_ms,
        )

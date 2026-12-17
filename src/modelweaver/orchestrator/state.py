"""LangGraph TypedDict state definitions with Annotated reducers for parallel Send fan-out/fan-in."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class SubtaskSpec(TypedDict):
    """Single edge-executable subtask produced by Cloud Planner."""

    subtask_id: str
    kind: str
    title: str
    prompt: str
    json_schema: dict[str, Any] | None
    forbidden_words: list[str]


class EdgeSubtaskResult(TypedDict):
    """Result returned by a parallel edge_worker branch (or cloud fallback escalation)."""

    subtask_id: str
    kind: str
    title: str
    variant_used: str
    output_text: str
    validation_passed: bool
    schema_errors: list[str]
    forbidden_violations: list[str]
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    escalated_to_cloud: bool


class EdgeWorkerInput(TypedDict):
    """Payload dispatched to each parallel edge_worker via LangGraph Send."""

    subtask: SubtaskSpec
    active_local_variant: str


class OrchestratorState(TypedDict):
    """Shared StateGraph state for Cloud Planner -> Parallel Edge Workers -> Cloud Verifier."""

    user_query: str
    enable_escalation: bool
    active_local_variant: str
    plan_summary: str
    subtasks: list[SubtaskSpec]
    edge_results: Annotated[list[EdgeSubtaskResult], operator.add]
    verified_results: list[EdgeSubtaskResult]
    final_answer: str
    cloud_prompt_tokens: int
    cloud_completion_tokens: int
    cloud_cost_usd: float
    escalation_count: int
    cost_report: dict[str, Any]
    trace_events: Annotated[list[dict[str, Any]], operator.add]

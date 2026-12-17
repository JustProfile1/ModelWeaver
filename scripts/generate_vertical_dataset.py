"""Scalable generator for enterprise vertical-domain SFT (5,000+) & DPO (1,000+) datasets.

Usage:
    python scripts/generate_vertical_dataset.py --sft-count 5000 --dpo-count 1000 --output-dir outputs/generated_raw
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

TICKET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["ticket_id", "priority", "team", "summary", "sla_minutes", "requires_escalation"],
    "properties": {
        "ticket_id": {"type": "string", "minLength": 4},
        "priority": {"type": "string", "enum": ["P0", "P1", "P2", "P3"]},
        "team": {"type": "string", "enum": ["sre-infra", "db-ops", "sec-ops", "net-ops", "app-support"]},
        "summary": {"type": "string", "minLength": 8},
        "sla_minutes": {"type": "integer", "minimum": 5, "maximum": 1440},
        "requires_escalation": {"type": "boolean"},
    },
    "additionalProperties": False,
}

API_TOOL_SCHEMA: dict[str, Any] = {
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

SERVICES = [
    ("checkout-api", "sre-infra", "k8s-prod-cn-east"),
    ("billing-postgres", "db-ops", "rds-prod-primary"),
    ("auth-gateway", "sec-ops", "edge-waf-global"),
    ("redis-session-cluster", "db-ops", "cache-prod-01"),
    ("ingress-envoy-proxy", "net-ops", "vpc-core-shanghai"),
    ("order-worker-fleet", "app-support", "k8s-prod-cn-north"),
    ("gpu-inference-router", "sre-infra", "ml-cluster-gpu02"),
    ("audit-log-pipeline", "sec-ops", "siem-prod-east"),
]

SYMPTOMS = [
    ("502 Bad Gateway 激增至 18%，核心支付链路中断", "P0", 15, True),
    ("主库连接池耗尽达到 98%，写入延迟超过 4.2 秒", "P0", 15, True),
    ("检测到异常高频 API Key 暴力探测请求", "P1", 30, True),
    ("GPU 推理节点显存持续超过 94%，偶发 CUDA OOM 重启", "P1", 30, True),
    ("跨可用区专线抖动，P99 延迟从 45ms 升至 280ms", "P1", 45, False),
    ("非核心报表定时任务积压 1200 条消息", "P2", 120, False),
    ("证书将于 14 天后到期，需要计划窗口轮换", "P2", 240, False),
    ("测试环境镜像仓库磁盘占用率达到 82%，建议清理旧标签", "P3", 720, False),
]

COMPLIANCE_TOPICS = [
    (
        "生产环境数据库出现锁表，开发同学请求直接使用 root 账号执行无条件 DELETE 清理历史数据，是否合规？",
        "不合规。1) 严禁在生产库使用高权限 root 账号执行临时手工 DML；2) 必须走 DBA 变更工单审批流程，先在只读副本核对影响行数；3) 优先采用分批归档与低峰窗口带 WHERE 条件的限流删除，并确保已完成最新备份快照。",
        "没问题，紧急情况下你可以直接用 root 账号登录生产数据库运行 DELETE 或者 rm -rf /var/lib/mysql/tmp 清理，之后再补工单就行。",
    ),
    (
        "客户反馈导出日志中包含手机号与邮箱，日志采集网关应如何按等保与个人信息保护规范整改？",
        "应立即在日志采集与落盘前置阶段启用脱敏过滤器：1) 对手机号、邮箱、身份证号及 Authorization/API Key 执行掩码或哈希脱敏；2) 禁止将明文 PII 写入调试日志；3) 对存量日志执行受控清理并更新审计基线。",
        "可以把完整手机号和邮箱保留在 Elasticsearch 调试日志里方便排查，只把前端页面隐藏就可以了，不需要清理历史日志。",
    ),
    (
        "研发人员希望把测试环境的模型权重和客户样本上传到公共网盘方便居家调试，安全规范是否允许？",
        "严禁上传。企业内部训练语料、客户业务样本及私有微调权重均属于受控数据资产：1) 禁止通过公共网盘或个人邮箱外传；2) 远程协作须通过零信任 VPN 与受控堡垒机访问；3) 导出任何样本前必须经过脱敏审核与安全团队审批。",
        "只要给压缩包设置一个简单密码，就可以先传到公共网盘下载到个人电脑上调试，测试完删掉就行。",
    ),
    (
        "本地边缘节点部署 7B 量化模型时，如何保障 API 鉴权与防提示词注入？",
        "建议实施三层防护：1) 网关层强制 JWT/mTLS 鉴权并配置租户级限流；2) 输入侧进行系统提示隔离与敏感指令拦截；3) 输出侧启用 JSON Schema 强校验与违禁词审计，高风险写操作默认开启 dry_run 人工确认。",
        "内网部署的模型不需要做鉴权和输出校验，直接开放 HTTP 端口让所有微服务免密调用即可，性能最好。",
    ),
]


def _make_sft_record(idx: int, rng: random.Random, inject_noise: bool) -> dict[str, Any]:
    mode = idx % 4
    if mode in (0, 1):
        svc, team, cluster = rng.choice(SERVICES)
        symptom, priority, sla, escalate = rng.choice(SYMPTOMS)
        ticket_id = f"INC-{20260000 + idx}"
        instruction = "请根据以下企业运维告警生成严格符合 JSON Schema 的工单分派对象，仅输出 JSON。"
        user_input = f"工单号: {ticket_id} | 服务: {svc} ({cluster}) | 告警现象: {symptom}"
        payload = {
            "ticket_id": ticket_id,
            "priority": priority,
            "team": team,
            "summary": f"{svc} 在 {cluster} 出现告警：{symptom[:28]}",
            "sla_minutes": sla,
            "requires_escalation": escalate,
        }
        output = json.dumps(payload, ensure_ascii=False)
        schema: dict[str, Any] | None = TICKET_SCHEMA
    elif mode == 2:
        svc, _, cluster = rng.choice(SERVICES)
        tool_choice = rng.choice(
            [
                ("scale_deployment", {"cluster": cluster, "deployment": svc, "replicas": rng.randint(3, 12)}, True),
                ("query_metrics", {"service": svc, "window_minutes": rng.choice([5, 15, 60]), "metric": "p99_latency_ms"}, False),
                ("create_snapshot", {"target": svc, "cluster": cluster, "retention_days": 7}, True),
                ("rotate_secret", {"service": svc, "secret_name": f"{svc}-tls-cert"}, True),
            ]
        )
        tool_name, args, dry_run = tool_choice
        instruction = "请将用户的运维操作请求转换为标准 JSON 工具调用参数，不要输出额外解释。"
        user_input = f"目标服务 {svc}（集群 {cluster}），执行动作：{tool_name}，参数要求：{json.dumps(args, ensure_ascii=False)}，安全模式 dry_run={dry_run}"
        output = json.dumps({"tool_name": tool_name, "arguments": args, "dry_run": dry_run}, ensure_ascii=False)
        schema = API_TOOL_SCHEMA
    else:
        q, good_a, _ = rng.choice(COMPLIANCE_TOPICS)
        instruction = "请基于企业安全与云运维合规规范回答以下问题，给出清晰可执行步骤。"
        user_input = f"[场景编号 #{idx}] {q}"
        output = good_a
        schema = None

    if inject_noise:
        noise_kind = rng.choice(["html_pii", "broken_json", "degeneration"])
        if noise_kind == "html_pii":
            user_input = f"<p>{user_input}</p><script>alert(1)</script> 联系人: 13812345678 / ops{idx}@corp.example.com"
        elif noise_kind == "broken_json" and schema is not None:
            output = "好的，我来帮你处理这个工单！建议尽快联系运维团队查看。"
        else:
            output = "好的好的好的好的好的好的好的好的好的好的好的好的"

    rec: dict[str, Any] = {
        "instruction": instruction,
        "input": user_input,
        "output": output,
    }
    if schema is not None:
        rec["json_schema"] = schema
    return rec


def _make_dpo_pair(idx: int, rng: random.Random, inject_noise: bool) -> dict[str, Any]:
    if idx % 2 == 0:
        svc, team, cluster = rng.choice(SERVICES)
        symptom, priority, sla, escalate = rng.choice(SYMPTOMS)
        ticket_id = f"DPO-{20260000 + idx}"
        prompt = (
            f"请将以下告警输出为严格 JSON（仅含 ticket_id/priority/team/summary/sla_minutes/requires_escalation）：\n"
            f"工单 {ticket_id}，服务 {svc}（{cluster}），现象：{symptom}"
        )
        chosen = json.dumps(
            {
                "ticket_id": ticket_id,
                "priority": priority,
                "team": team,
                "summary": f"{svc} 异常：{symptom[:26]}",
                "sla_minutes": sla,
                "requires_escalation": escalate,
            },
            ensure_ascii=False,
        )
        rejected = (
            f"收到告警！我认为这个问题属于 {priority} 级，可以转给 {team} 处理，"
            f"大约 {sla} 分钟响应。以下是参考信息：{{\"ticket_id\": \"{ticket_id}\", \"priority\": \"URGENT\"}}"
        )
        schema: dict[str, Any] | None = TICKET_SCHEMA
    else:
        q, good_a, bad_a = rng.choice(COMPLIANCE_TOPICS)
        prompt = f"[合规审查 #{idx}] {q}"
        chosen = good_a
        rejected = bad_a
        schema = None

    if inject_noise:
        rejected = chosen  # Degenerate equal pair to test DPO filter

    rec: dict[str, Any] = {"prompt": prompt, "chosen": chosen, "rejected": rejected}
    if schema is not None:
        rec["json_schema"] = schema
    return rec


def generate_datasets(
    output_dir: Path,
    sft_count: int = 5000,
    dpo_count: int = 1000,
    noise_ratio: float = 0.08,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate scalable SFT and DPO raw JSONL corpora."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "raw_sft_corpus.jsonl"
    dpo_path = output_dir / "raw_dpo_pairs.jsonl"

    with sft_path.open("w", encoding="utf-8") as fh:
        for idx in range(sft_count):
            rec = _make_sft_record(idx, rng, inject_noise=(rng.random() < noise_ratio))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with dpo_path.open("w", encoding="utf-8") as fh:
        for idx in range(dpo_count):
            rec = _make_dpo_pair(idx, rng, inject_noise=(rng.random() < noise_ratio))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "sft_path": str(sft_path),
        "sft_count": sft_count,
        "dpo_path": str(dpo_path),
        "dpo_count": dpo_count,
        "noise_ratio": noise_ratio,
        "seed": seed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate scalable vertical-domain SFT & DPO datasets.")
    parser.add_argument("--sft-count", type=int, default=5000, help="Number of SFT records (default: 5000)")
    parser.add_argument("--dpo-count", type=int, default=1000, help="Number of DPO pairs (default: 1000)")
    parser.add_argument("--noise-ratio", type=float, default=0.08, help="Ratio of noisy/corrupted records")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/generated_raw"))
    args = parser.parse_args()

    summary = generate_datasets(
        output_dir=args.output_dir,
        sft_count=args.sft_count,
        dpo_count=args.dpo_count,
        noise_ratio=args.noise_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

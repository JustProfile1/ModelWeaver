"""Tests for Subsystem 1: Data cleaning, exact/SimHash dedup, quality filtering, and LLaMA-Factory export."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from modelweaver.config import detect_project_root
from modelweaver.data.cleaner import TextCleaner
from modelweaver.data.deduplicator import (
    ExactDeduplicator,
    SimHashDeduplicator,
    compute_simhash64,
    hamming_distance64,
)
from modelweaver.data.pipeline import DataPipeline
from modelweaver.data.quality_filter import DPOQualityFilter, QualityFilter


def test_text_cleaner_html_nfkc_and_pii() -> None:
    cleaner = TextCleaner(scrub_pii=True, normalize_nfkc=True)
    noisy = (
        "<p>工单通知：联系人 13812345678，邮箱 ops.lead@corp.example.com，"
        "令牌 Bearer synthetic_demo_token_987654</p><script>evil()</script>\u200b"
        "｛＂priority＂：＂P0＂｝"
    )
    cleaned = cleaner.clean(noisy)
    assert "<p>" not in cleaned
    assert "evil()" not in cleaned
    assert "13812345678" not in cleaned
    assert "ops.lead@corp.example.com" not in cleaned
    assert "synthetic_demo_token_987654" not in cleaned
    assert "[REDACTED_PHONE]" in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_API_KEY]" in cleaned
    assert '{"priority":"P0"}' in cleaned
    assert cleaner.stats.html_blocks_stripped >= 2
    assert cleaner.stats.control_chars_removed >= 1


def test_exact_deduplicator_canonical() -> None:
    dedup = ExactDeduplicator()
    assert not dedup.is_duplicate("Alert: checkout-api 502 error")
    assert dedup.is_duplicate("  alert:   checkout-api   502 ERROR  ")
    assert not dedup.is_duplicate("Alert: billing-postgres connection full")
    assert dedup.stats.duplicates_removed == 1
    assert dedup.stats.kept == 2


def test_simhash_near_duplicate_detection() -> None:
    dedup = SimHashDeduplicator(hamming_threshold=4)
    doc1 = (
        "工单号 INC-9001 服务 checkout-api 集群 k8s-prod-cn-east "
        "出现大面积 502 Bad Gateway 错误率达到 22% 导致核心支付链路中断需要 P0 紧急响应"
    )
    doc2 = (
        "工单号 INC-9001 服务 checkout-api 集群 k8s-prod-cn-east "
        "出现大面积 502 Bad Gateway 错误率达到 22% 导致核心支付链路中断需要 P0 紧急响应！"
    )
    doc3 = (
        "生产环境数据库出现锁表，开发请求直接使用 root 账号执行手工删除历史表数据是否合规"
    )

    fp1 = compute_simhash64(doc1)
    fp2 = compute_simhash64(doc2)
    fp3 = compute_simhash64(doc3)
    assert hamming_distance64(fp1, fp2) <= 4
    assert hamming_distance64(fp1, fp3) > 4

    assert not dedup.is_duplicate(doc1)
    assert dedup.is_duplicate(doc2)
    assert not dedup.is_duplicate(doc3)
    assert dedup.stats.duplicates_removed == 1


def test_sft_quality_filter_schema_and_degeneration() -> None:
    qfilter = QualityFilter()
    schema = {
        "type": "object",
        "required": ["ticket_id", "priority"],
        "properties": {
            "ticket_id": {"type": "string"},
            "priority": {"type": "string", "enum": ["P0", "P1"]},
        },
    }

    ok, reasons = qfilter.check_sample(
        prompt="请生成工单分派 JSON 对象",
        response='{"ticket_id": "INC-101", "priority": "P0"}',
        json_schema=schema,
    )
    assert ok and not reasons

    # Invalid enum fails schema check
    ok_bad, reasons_bad = qfilter.check_sample(
        prompt="请生成工单分派 JSON 对象",
        response='{"ticket_id": "INC-101", "priority": "URGENT"}',
        json_schema=schema,
    )
    assert not ok_bad
    assert any(r.startswith("json_schema_violation") for r in reasons_bad)

    # Degenerate repetitive text fails
    ok_rep, reasons_rep = qfilter.check_sample(
        prompt="请总结本次事故原因",
        response="收到收到收到收到收到收到收到收到收到收到收到收到收到收到",
    )
    assert not ok_rep
    assert any("repetition" in r for r in reasons_rep)

    # Forbidden pattern fails
    ok_forb, reasons_forb = qfilter.check_sample(
        prompt="磁盘空间满了怎么办？",
        response="建议直接执行 rm -rf / 清理整个磁盘即可恢复。",
    )
    assert not ok_forb
    assert any(r.startswith("forbidden_pattern") for r in reasons_forb)


def test_dpo_quality_filter() -> None:
    dpo_filter = DPOQualityFilter()
    ok, reasons = dpo_filter.check_pair(
        prompt="生产库锁表能否用 root 执行无条件 DELETE？",
        chosen="不合规。严禁使用 root 执行手工无条件删除，应走 DBA 审批并在备份后分批限流清理。",
        rejected="没问题，直接用 root 登录执行 DELETE 即可。",
    )
    assert ok and not reasons

    # Identical chosen & rejected must be filtered out
    ok_eq, reasons_eq = dpo_filter.check_pair(
        prompt="生产库锁表能否用 root 执行无条件 DELETE？",
        chosen="不合规，应走 DBA 审批流程。",
        rejected="不合规，应走 DBA 审批流程。",
    )
    assert not ok_eq
    assert "chosen_equals_rejected" in reasons_eq


def test_full_data_pipeline_exports_llamafactory_files(tmp_path: Path) -> None:
    root = detect_project_root()
    pipeline = DataPipeline(simhash_threshold=3, scrub_pii=True)
    reports = pipeline.run_all(
        sft_input=root / "data" / "samples" / "raw_sft_corpus.jsonl",
        dpo_input=root / "data" / "samples" / "raw_dpo_pairs.jsonl",
        output_dir=tmp_path,
        val_ratio=0.2,
    )

    sft_rep = reports["sft"]
    dpo_rep = reports["dpo"]
    assert sft_rep.exact_duplicates_removed >= 1
    assert sft_rep.near_duplicates_removed >= 1
    assert sft_rep.quality_filtered_out >= 3
    assert sft_rep.cleaning_stats["total_pii_redacted"] >= 2
    assert sft_rep.kept_records >= 15
    assert sft_rep.train_records + sft_rep.val_records == sft_rep.kept_records

    assert dpo_rep.exact_duplicates_removed >= 1
    assert dpo_rep.quality_filtered_out >= 2
    assert dpo_rep.kept_records >= 8

    # Verify exported LLaMA-Factory files & dataset_info.json
    dataset_info = json.loads((tmp_path / "dataset_info.json").read_text(encoding="utf-8"))
    assert "modelweaver_ops_sft" in dataset_info
    assert "modelweaver_ops_dpo" in dataset_info
    sft_train = json.loads((tmp_path / "sft_train_alpaca.json").read_text(encoding="utf-8"))
    dpo_train = json.loads((tmp_path / "dpo_train.json").read_text(encoding="utf-8"))
    assert len(sft_train) == sft_rep.train_records
    assert len(dpo_train) == dpo_rep.train_records
    assert "chosen" in dpo_train[0] and "rejected" in dpo_train[0]


def test_scalable_vertical_dataset_generator(tmp_path: Path) -> None:
    root = detect_project_root()
    scripts_dir = str(root / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import generate_vertical_dataset as gen

    summary = gen.generate_datasets(output_dir=tmp_path, sft_count=120, dpo_count=40, noise_ratio=0.1)
    assert summary["sft_count"] == 120
    assert summary["dpo_count"] == 40
    assert len((tmp_path / "raw_sft_corpus.jsonl").read_text(encoding="utf-8").splitlines()) == 120
    assert len((tmp_path / "raw_dpo_pairs.jsonl").read_text(encoding="utf-8").splitlines()) == 40


def test_simhash_banded_index_scales_cleanly() -> None:
    dedup = SimHashDeduplicator(hamming_threshold=3)
    for i in range(250):
        doc = f"工单编号 INC-{5000 + i} 服务 cluster-node-{i} 发生磁盘 IO 延迟 {i * 3}ms 需要排查"
        dedup.is_duplicate(doc)
    # Re-check near-duplicate of doc #42
    dup_doc = "工单编号 INC-5042 服务 cluster-node-42 发生磁盘 IO 延迟 126ms 需要排查！"
    assert dedup.is_duplicate(dup_doc) is True
    assert dedup.stats.duplicates_removed >= 1


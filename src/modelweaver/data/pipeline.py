"""End-to-end vertical-domain data governance pipeline exporting LLaMA-Factory datasets."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from modelweaver.data.cleaner import TextCleaner
from modelweaver.data.deduplicator import ExactDeduplicator, SimHashDeduplicator
from modelweaver.data.quality_filter import DPOQualityFilter, QualityConfig, QualityFilter


@dataclass
class DataPipelineReport:
    """Audit report summarizing cleaning, deduplication, filtering, and exports."""

    stage: str
    input_records: int
    exact_duplicates_removed: int
    near_duplicates_removed: int
    quality_filtered_out: int
    kept_records: int
    train_records: int
    val_records: int
    filter_reason_counts: dict[str, int] = field(default_factory=dict)
    cleaning_stats: dict[str, Any] = field(default_factory=dict)
    output_files: dict[str, str] = field(default_factory=dict)

    @property
    def retention_rate(self) -> float:
        if self.input_records == 0:
            return 0.0
        return round(self.kept_records / self.input_records, 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "input_records": self.input_records,
            "exact_duplicates_removed": self.exact_duplicates_removed,
            "near_duplicates_removed": self.near_duplicates_removed,
            "quality_filtered_out": self.quality_filtered_out,
            "kept_records": self.kept_records,
            "retention_rate": self.retention_rate,
            "train_records": self.train_records,
            "val_records": self.val_records,
            "filter_reason_counts": dict(self.filter_reason_counts),
            "cleaning_stats": dict(self.cleaning_stats),
            "output_files": dict(self.output_files),
        }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)


class DataPipeline:
    """Orchestrates Clean -> Exact Dedup -> SimHash Dedup -> Quality Filter -> LLaMA-Factory Export."""

    DEFAULT_SYSTEM_PROMPT = (
        "你是企业云运维与合规智能助手 ModelWeaver。"
        "请严格遵守指定的输出格式（如 JSON Schema）与安全合规规范，回答简洁准确。"
    )

    def __init__(
        self,
        quality_config: QualityConfig | None = None,
        simhash_threshold: int = 3,
        scrub_pii: bool = True,
    ) -> None:
        self.quality_config = quality_config or QualityConfig()
        self.simhash_threshold = simhash_threshold
        self.scrub_pii = scrub_pii

    def process_sft(
        self,
        input_path: Path,
        output_dir: Path,
        val_ratio: float = 0.15,
        seed: int = 42,
    ) -> DataPipelineReport:
        """Process raw SFT JSONL corpus into LLaMA-Factory Alpaca & ShareGPT files."""
        raw_records = _load_jsonl(input_path)
        cleaner = TextCleaner(scrub_pii=self.scrub_pii)
        exact_dedup = ExactDeduplicator()
        simhash_dedup = SimHashDeduplicator(hamming_threshold=self.simhash_threshold)
        qfilter = QualityFilter(self.quality_config)

        reason_counts: Counter[str] = Counter()
        cleaned_kept: list[dict[str, Any]] = []

        for rec in raw_records:
            system = cleaner.clean(str(rec.get("system") or self.DEFAULT_SYSTEM_PROMPT))
            instruction = cleaner.clean(str(rec.get("instruction", "")))
            user_input = cleaner.clean(str(rec.get("input", "")))
            output = cleaner.clean(str(rec.get("output", "")))
            json_schema = rec.get("json_schema")

            combined_prompt = f"{instruction}\n{user_input}".strip() if user_input else instruction
            dedup_key = f"{combined_prompt}\n---\n{output}"

            if exact_dedup.is_duplicate(dedup_key):
                continue
            if simhash_dedup.is_duplicate(dedup_key):
                continue

            passed, reasons = qfilter.check_sample(
                prompt=combined_prompt,
                response=output,
                json_schema=json_schema,
            )
            if not passed:
                for r in reasons:
                    reason_counts[r.split(":")[0]] += 1
                continue

            cleaned_kept.append(
                {
                    "system": system,
                    "instruction": instruction,
                    "input": user_input,
                    "output": output,
                }
            )

        rng = random.Random(seed)
        rng.shuffle(cleaned_kept)
        val_size = max(1, int(len(cleaned_kept) * val_ratio)) if len(cleaned_kept) >= 4 else 0
        val_records = cleaned_kept[:val_size]
        train_records = cleaned_kept[val_size:]

        sharegpt_train = [
            {
                "system": r["system"],
                "conversations": [
                    {
                        "from": "human",
                        "value": f"{r['instruction']}\n{r['input']}".strip()
                        if r["input"]
                        else r["instruction"],
                    },
                    {"from": "gpt", "value": r["output"]},
                ],
            }
            for r in train_records
        ]

        output_dir.mkdir(parents=True, exist_ok=True)
        train_alpaca_path = output_dir / "sft_train_alpaca.json"
        val_alpaca_path = output_dir / "sft_val_alpaca.json"
        train_sharegpt_path = output_dir / "sft_train_sharegpt.json"

        _write_json(train_alpaca_path, train_records)
        _write_json(val_alpaca_path, val_records)
        _write_json(train_sharegpt_path, sharegpt_train)

        self._write_dataset_info(output_dir)

        filtered_count = (
            len(raw_records)
            - exact_dedup.stats.duplicates_removed
            - simhash_dedup.stats.duplicates_removed
            - len(cleaned_kept)
        )

        return DataPipelineReport(
            stage="sft",
            input_records=len(raw_records),
            exact_duplicates_removed=exact_dedup.stats.duplicates_removed,
            near_duplicates_removed=simhash_dedup.stats.duplicates_removed,
            quality_filtered_out=filtered_count,
            kept_records=len(cleaned_kept),
            train_records=len(train_records),
            val_records=len(val_records),
            filter_reason_counts=dict(reason_counts),
            cleaning_stats=cleaner.stats.to_dict(),
            output_files={
                "sft_train_alpaca": str(train_alpaca_path),
                "sft_val_alpaca": str(val_alpaca_path),
                "sft_train_sharegpt": str(train_sharegpt_path),
                "dataset_info": str(output_dir / "dataset_info.json"),
            },
        )

    def process_dpo(
        self,
        input_path: Path,
        output_dir: Path,
        val_ratio: float = 0.15,
        seed: int = 42,
    ) -> DataPipelineReport:
        """Process raw DPO JSONL preference pairs into LLaMA-Factory ranking format."""
        raw_records = _load_jsonl(input_path)
        cleaner = TextCleaner(scrub_pii=self.scrub_pii)
        exact_dedup = ExactDeduplicator()
        simhash_dedup = SimHashDeduplicator(hamming_threshold=self.simhash_threshold)
        dpo_filter = DPOQualityFilter(self.quality_config)

        reason_counts: Counter[str] = Counter()
        kept_pairs: list[dict[str, Any]] = []

        for rec in raw_records:
            system = cleaner.clean(str(rec.get("system") or self.DEFAULT_SYSTEM_PROMPT))
            prompt = cleaner.clean(str(rec.get("prompt", "")))
            chosen = cleaner.clean(str(rec.get("chosen", "")))
            rejected = cleaner.clean(str(rec.get("rejected", "")))
            json_schema = rec.get("json_schema")

            dedup_key = f"{prompt}\n+++CHOSEN+++\n{chosen}\n+++REJECTED+++\n{rejected}"
            if exact_dedup.is_duplicate(dedup_key):
                continue
            if simhash_dedup.is_duplicate(f"{prompt}\n{chosen}"):
                continue

            passed, reasons = dpo_filter.check_pair(
                prompt=prompt,
                chosen=chosen,
                rejected=rejected,
                json_schema=json_schema,
            )
            if not passed:
                for r in reasons:
                    reason_counts[r.split(":")[0]] += 1
                continue

            kept_pairs.append(
                {
                    "system": system,
                    "conversations": [{"from": "human", "value": prompt}],
                    "chosen": {"from": "gpt", "value": chosen},
                    "rejected": {"from": "gpt", "value": rejected},
                }
            )

        rng = random.Random(seed)
        rng.shuffle(kept_pairs)
        val_size = max(1, int(len(kept_pairs) * val_ratio)) if len(kept_pairs) >= 4 else 0
        val_records = kept_pairs[:val_size]
        train_records = kept_pairs[val_size:]

        output_dir.mkdir(parents=True, exist_ok=True)
        train_path = output_dir / "dpo_train.json"
        val_path = output_dir / "dpo_val.json"
        _write_json(train_path, train_records)
        _write_json(val_path, val_records)
        self._write_dataset_info(output_dir)

        filtered_count = (
            len(raw_records)
            - exact_dedup.stats.duplicates_removed
            - simhash_dedup.stats.duplicates_removed
            - len(kept_pairs)
        )

        return DataPipelineReport(
            stage="dpo",
            input_records=len(raw_records),
            exact_duplicates_removed=exact_dedup.stats.duplicates_removed,
            near_duplicates_removed=simhash_dedup.stats.duplicates_removed,
            quality_filtered_out=filtered_count,
            kept_records=len(kept_pairs),
            train_records=len(train_records),
            val_records=len(val_records),
            filter_reason_counts=dict(reason_counts),
            cleaning_stats=cleaner.stats.to_dict(),
            output_files={
                "dpo_train": str(train_path),
                "dpo_val": str(val_path),
                "dataset_info": str(output_dir / "dataset_info.json"),
            },
        )

    def run_all(
        self,
        sft_input: Path,
        dpo_input: Path,
        output_dir: Path,
        val_ratio: float = 0.15,
        seed: int = 42,
    ) -> dict[str, DataPipelineReport]:
        """Run both SFT and DPO pipelines and persist combined governance audit report."""
        sft_report = self.process_sft(sft_input, output_dir, val_ratio=val_ratio, seed=seed)
        dpo_report = self.process_dpo(dpo_input, output_dir, val_ratio=val_ratio, seed=seed)
        _write_json(
            output_dir / "data_governance_report.json",
            {
                "sft": sft_report.to_dict(),
                "dpo": dpo_report.to_dict(),
            },
        )
        return {"sft": sft_report, "dpo": dpo_report}

    @staticmethod
    def _write_dataset_info(output_dir: Path) -> None:
        dataset_info = {
            "modelweaver_ops_sft": {
                "file_name": "sft_train_alpaca.json",
                "formatting": "alpaca",
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                    "response": "output",
                    "system": "system",
                },
            },
            "modelweaver_ops_sft_val": {
                "file_name": "sft_val_alpaca.json",
                "formatting": "alpaca",
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                    "response": "output",
                    "system": "system",
                },
            },
            "modelweaver_ops_sft_sharegpt": {
                "file_name": "sft_train_sharegpt.json",
                "formatting": "sharegpt",
                "columns": {"messages": "conversations", "system": "system"},
                "tags": {
                    "role_tag": "from",
                    "content_tag": "value",
                    "user_tag": "human",
                    "assistant_tag": "gpt",
                },
            },
            "modelweaver_ops_dpo": {
                "file_name": "dpo_train.json",
                "ranking": True,
                "formatting": "sharegpt",
                "columns": {
                    "messages": "conversations",
                    "chosen": "chosen",
                    "rejected": "rejected",
                    "system": "system",
                },
                "tags": {
                    "role_tag": "from",
                    "content_tag": "value",
                    "user_tag": "human",
                    "assistant_tag": "gpt",
                },
            },
            "modelweaver_ops_dpo_val": {
                "file_name": "dpo_val.json",
                "ranking": True,
                "formatting": "sharegpt",
                "columns": {
                    "messages": "conversations",
                    "chosen": "chosen",
                    "rejected": "rejected",
                    "system": "system",
                },
                "tags": {
                    "role_tag": "from",
                    "content_tag": "value",
                    "user_tag": "human",
                    "assistant_tag": "gpt",
                },
            },
        }
        _write_json(output_dir / "dataset_info.json", dataset_info)
